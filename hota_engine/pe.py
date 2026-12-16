"""Link one 32-bit COFF object (from ``clang -target i686-pc-windows-msvc -c``) into a Windows console program.

The Mac has a compiler for Windows objects but no Windows linker, so this small one lays the object's
sections out at a fixed base, resolves its relocations, and builds the import table for the Win32
functions it calls through ``__declspec(dllimport)``. It handles what a single freestanding C file needs
and refuses anything else.

    python3 -m hota_engine.pe build     # compile and link hota_engine/controller/hotactl.c
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import struct
import subprocess
import sys

IMAGE_BASE = 0x400000
SECTION_ALIGNMENT = 0x1000
FILE_ALIGNMENT = 0x200

CNT_CODE, CNT_DATA, CNT_BSS = 0x20, 0x40, 0x80
LNK_INFO, LNK_REMOVE = 0x200, 0x800
MEM_DISCARDABLE, MEM_EXECUTE, MEM_WRITE = 0x02000000, 0x20000000, 0x80000000
REL_ABSOLUTE, REL_DIR32, REL_DIR32NB, REL_REL32 = 0x0, 0x6, 0x7, 0x14

# Which library each imported function comes from.
LIBRARIES = {
    "kernel32.dll": ("GetStdHandle", "ReadFile", "WriteFile", "CreateFileA", "CloseHandle", "Sleep", "ExitProcess",
                     "GetLastError", "GetTickCount", "GetModuleHandleA"),
    "user32.dll": ("EnumWindows", "GetWindowThreadProcessId", "GetClassNameA", "GetWindowTextA", "GetWindowRect",
                   "GetClientRect", "IsWindowVisible", "PostMessageA", "SendInput", "SetCursorPos",
                   "SetForegroundWindow", "GetForegroundWindow", "GetSystemMetrics", "GetDC", "ReleaseDC",
                   "PrintWindow", "wsprintfA", "RegisterClassA", "CreateWindowExA", "DefWindowProcA",
                   "ShowWindow", "PeekMessageA", "TranslateMessage", "DispatchMessageA", "FillRect"),
    "gdi32.dll": ("CreateCompatibleDC", "CreateDIBSection", "SelectObject", "BitBlt", "DeleteDC", "DeleteObject",
                  "GdiFlush", "CreateSolidBrush"),
}


class LinkError(RuntimeError):
    pass


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


@dataclass
class _Section:
    name: str
    flags: int
    data: bytes
    size: int
    relocations: list[tuple[int, int, int]]
    output: str = ""
    offset: int = 0      # within its output section


@dataclass
class _Symbol:
    name: str
    value: int
    section: int
    storage: int


@dataclass
class _Output:
    name: str
    flags: int
    pieces: list[_Section] = field(default_factory=list)
    data: bytearray = field(default_factory=bytearray)
    virtual_size: int = 0
    rva: int = 0
    file_offset: int = 0


def _read_object(blob: bytes) -> tuple[list[_Section], list[_Symbol | None]]:
    machine, count, _, symbols_at, symbol_count, optional, _ = struct.unpack_from("<HHIIIHH", blob, 0)
    if machine != 0x14C or optional:
        raise LinkError("Expected an i386 COFF object")
    strings_at = symbols_at + 18 * symbol_count

    def text(raw: bytes) -> str:
        if raw[:4] == b"\0\0\0\0":
            start = strings_at + struct.unpack_from("<I", raw, 4)[0]
            return blob[start:blob.index(b"\0", start)].decode()
        return raw.rstrip(b"\0").decode()

    sections = []
    for index in range(count):
        raw_name, _, _, raw_size, raw_at, relocations_at, _, relocation_count, _, flags = \
            struct.unpack_from("<8sIIIIIIHHI", blob, 20 + 40 * index)
        name = raw_name.rstrip(b"\0").decode()
        if name.startswith("/"):
            start = strings_at + int(name[1:])
            name = blob[start:blob.index(b"\0", start)].decode()
        data = b"" if flags & CNT_BSS else blob[raw_at:raw_at + raw_size]
        relocations = [struct.unpack_from("<IIH", blob, relocations_at + 10 * r) for r in range(relocation_count)]
        sections.append(_Section(name, flags, data, raw_size, relocations))
    symbols: list[_Symbol | None] = []
    index = 0
    while index < symbol_count:
        raw, value, section, _, storage, auxiliary = struct.unpack_from("<8sIhHBB", blob, symbols_at + 18 * index)
        symbols.append(_Symbol(text(raw), value, section, storage))
        symbols.extend([None] * auxiliary)
        index += 1 + auxiliary
    return sections, symbols


def _import_name(symbol: str) -> str:
    if not symbol.startswith("__imp__"):
        raise LinkError(f"Undefined symbol {symbol}: only dllimport functions can come from libraries")
    return symbol[len("__imp__"):].split("@")[0]


def link(blob: bytes, entry: str = "_hotactl_main", libraries: dict = LIBRARIES) -> bytes:
    sections, symbols = _read_object(blob)
    outputs = {name: _Output(name, flags) for name, flags in (
        (".text", 0x60000020), (".rdata", 0x40000040), (".data", 0xC0000040))}
    for section in sections:
        if section.flags & (LNK_INFO | LNK_REMOVE | MEM_DISCARDABLE) or section.name.startswith((".debug", ".llvm")):
            continue
        if section.flags & (CNT_CODE | MEM_EXECUTE):
            section.output = ".text"
        elif section.flags & CNT_BSS or section.flags & MEM_WRITE:
            section.output = ".data"
        elif section.flags & CNT_DATA:
            section.output = ".rdata"
        else:
            continue
    # Lay out: initialized pieces first, then (in .data) the import block, then uninitialized pieces.
    for output in outputs.values():
        for section in sections:
            if section.output == output.name and not section.flags & CNT_BSS:
                alignment = 1 << max(((section.flags >> 20) & 0xF) - 1, 0)
                output.data.extend(b"\0" * (_align(len(output.data), alignment) - len(output.data)))
                section.offset = len(output.data)
                output.data.extend(section.data)
                output.pieces.append(section)
    imported: dict[str, list[str]] = {}
    for section in sections:
        for _, index, kind in (section.relocations if section.output else ()):
            symbol = symbols[index]
            if symbol and symbol.section == 0 and kind != REL_ABSOLUTE:
                name = _import_name(symbol.name)
                library = next((dll for dll, names in libraries.items() if name in names), None)
                if library is None:
                    raise LinkError(f"No library named for {name}")
                if name not in imported.setdefault(library, []):
                    imported[library].append(name)
    data = outputs[".data"]
    data.data.extend(b"\0" * (_align(len(data.data), 4) - len(data.data)))
    import_at = len(data.data)
    libraries_in_order = sorted(imported)
    directory_size = 20 * (len(libraries_in_order) + 1)
    cursor = import_at + directory_size
    tables = {}
    for library in libraries_in_order:
        size = 4 * (len(imported[library]) + 1)
        tables[library] = (cursor, cursor + size)      # lookup table, address table
        cursor += 2 * size
    names_at = cursor
    data.data.extend(b"\0" * (names_at - import_at))
    # Uninitialized pieces go after everything with bytes in the file.
    hint_names: dict[str, int] = {}
    library_names: dict[str, int] = {}
    for library in libraries_in_order:
        for name in imported[library]:
            hint_names[name] = len(data.data)
            entry_bytes = b"\0\0" + name.encode() + b"\0"
            data.data.extend(entry_bytes + (b"\0" if len(entry_bytes) % 2 else b""))
        library_names[library] = len(data.data)
        data.data.extend(library.encode() + b"\0")
    initialized = len(data.data)
    bss_end = initialized
    for section in sections:
        if section.output == ".data" and section.flags & CNT_BSS:
            alignment = 1 << max(((section.flags >> 20) & 0xF) - 1, 0)
            section.offset = _align(bss_end, alignment)
            bss_end = section.offset + section.size
            data.pieces.append(section)
    # Addresses.
    rva = SECTION_ALIGNMENT
    present = [output for output in outputs.values() if output.data or output.name == ".data"]
    for output in present:
        output.virtual_size = bss_end if output.name == ".data" else len(output.data)
        output.rva = rva
        rva = _align(rva + max(output.virtual_size, 1), SECTION_ALIGNMENT)
    image_size = rva
    slot = {}
    for library in libraries_in_order:
        lookup, address = tables[library]
        for position, name in enumerate(imported[library]):
            hint = data.rva + hint_names[name]
            struct.pack_into("<I", data.data, lookup + 4 * position, hint)
            struct.pack_into("<I", data.data, address + 4 * position, hint)
            slot[name] = IMAGE_BASE + data.rva + address + 4 * position
    for index, library in enumerate(libraries_in_order):
        lookup, address = tables[library]
        struct.pack_into("<IIIII", data.data, import_at + 20 * index, data.rva + lookup, 0, 0,
                         data.rva + library_names[library], data.rva + address)

    def address_of(symbol: _Symbol) -> int:
        if symbol.section > 0:
            target = sections[symbol.section - 1]
            if not target.output:
                raise LinkError(f"{symbol.name} lives in dropped section {target.name}")
            return IMAGE_BASE + outputs[target.output].rva + target.offset + symbol.value
        if symbol.section == -1:
            return symbol.value
        return slot[_import_name(symbol.name)]

    for section in sections:
        if not section.output or section.flags & CNT_BSS:
            for _, _, kind in section.relocations:
                if section.output and kind != REL_ABSOLUTE:
                    raise LinkError("Relocation in an uninitialized section")
            continue
        output = outputs[section.output]
        for where, index, kind in section.relocations:
            at = section.offset + where
            addend = struct.unpack_from("<i", output.data, at)[0]
            if kind == REL_ABSOLUTE:
                continue
            target = address_of(symbols[index])
            if kind == REL_DIR32:
                value = target + addend
            elif kind == REL_DIR32NB:
                value = target - IMAGE_BASE + addend
            elif kind == REL_REL32:
                value = target + addend - (IMAGE_BASE + output.rva + at + 4)
            else:
                raise LinkError(f"Unsupported relocation type {kind:#x} in {section.name}")
            struct.pack_into("<I", output.data, at, value & 0xFFFFFFFF)
    entry_symbol = next((symbol for symbol in symbols if symbol and symbol.name == entry and symbol.section > 0), None)
    if entry_symbol is None:
        raise LinkError(f"No entry point {entry}")
    entry_rva = address_of(entry_symbol) - IMAGE_BASE
    # Headers and file.
    headers_size = _align(0x40 + 4 + 20 + 224 + 40 * len(present), FILE_ALIGNMENT)
    offset = headers_size
    for output in present:
        output.file_offset = offset
        offset += _align(len(output.data), FILE_ALIGNMENT)
    image = bytearray(offset)
    image[0:2] = b"MZ"
    struct.pack_into("<I", image, 0x3C, 0x40)
    image[0x40:0x44] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", image, 0x44, 0x14C, len(present), 0, 0, 0, 224, 0x0103)
    code = outputs[".text"]
    directories = [(0, 0)] * 16
    directories[1] = (data.rva + import_at, directory_size)
    first_table = min((tables[library][1] for library in libraries_in_order), default=0)
    directories[12] = (data.rva + first_table, names_at - first_table) if libraries_in_order else (0, 0)
    optional = struct.pack(
        "<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII", 0x10B, 1, 0, _align(len(code.data), FILE_ALIGNMENT),
        sum(_align(len(o.data), FILE_ALIGNMENT) for o in present if o is not code), bss_end - initialized,
        entry_rva, code.rva, present[1].rva if len(present) > 1 else 0, IMAGE_BASE, SECTION_ALIGNMENT,
        FILE_ALIGNMENT, 6, 0, 0, 0, 6, 0, 0, image_size, headers_size, 0, 3, 0x8100, 0x100000, 0x1000,
        0x100000, 0x1000, 0, 16)
    optional += b"".join(struct.pack("<II", *directory) for directory in directories)
    image[0x58:0x58 + 224] = optional
    for index, output in enumerate(present):
        raw = _align(len(output.data), FILE_ALIGNMENT)
        struct.pack_into("<8sIIIIIIHHI", image, 0x58 + 224 + 40 * index, output.name.encode(),
                         max(output.virtual_size, 1), output.rva, raw, output.file_offset if raw else 0, 0, 0, 0, 0,
                         output.flags)
        image[output.file_offset:output.file_offset + len(output.data)] = output.data
    return bytes(image)


def compile_object(source: Path, target: Path) -> None:
    subprocess.run(["xcrun", "clang", "-target", "i686-pc-windows-msvc", "-O2", "-ffreestanding", "-fno-builtin",
                    "-fno-stack-protector", "-fno-asynchronous-unwind-tables", "-fno-unwind-tables",
                    "-mno-stack-arg-probe", "-fno-common", "-Wall", "-Werror", "-c", str(source), "-o", str(target)],
                   check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--source", default=str(Path(__file__).with_name("controller") / "hotactl.c"))
    parser.add_argument("--output", default=str(Path.home() / "Projects/Heroes-artifacts/hota/tools/hotactl.exe"))
    arguments = parser.parse_args(argv)
    output = Path(arguments.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    obj = output.with_suffix(".obj")
    compile_object(Path(arguments.source), obj)
    output.write_bytes(link(obj.read_bytes()))
    print(f"Built {output} ({output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
