"""An isolated research instance of the installed game.

    INSTANCE/game     the game folder as the instance sees it: links to the installation's read-only files,
                      and its own settings, saves and generated maps (nothing written ever reaches the
                      installation: those entries are real files and folders of the instance)
    INSTANCE/prefix   its own Wine prefix, seeded so Wine shows no window and plays no sound: the null display
                      driver keeps every window in memory, so an instance never appears on the user's screen
                      and never takes the keyboard
    INSTANCE/sandbox.sb  the macOS sandbox profile it runs under (no writes into the installation or the
                      user's prefix, no IP traffic)
    INSTANCE/launch.sh   the exact command that starts it; building an instance starts nothing
    INSTANCE/instance.json  what it was built from

No file of the installation is copied or changed: the instance's settings files are written from this
module's own values, and every other entry is a link.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import datetime as _dt
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess

from .install import Installation
from . import sandbox

DEFAULT_RESEARCH_DIR = Path.home() / "Projects/Heroes-artifacts/hota"

# Entries of the game folder that become real folders of the instance, each child linked one by one, so
# the game can create files in them without reaching the installation.
OWN_FOLDERS = ("Data", "Maps", "_HD3_Data", "_HD3_Data/Settings")
# Archives the game opens for writing although they hold nothing (seen 2026-12-16: without write access to
# Data/HotA_l_ext.lod the game ends during start-up). The instance gets its own empty archive of the same
# kind, written from the archive format (magic, kind, zero entries, 80 reserved bytes), not copied.
EMPTY_ARCHIVES = ("Data/HotA_ext.lod", "Data/HotA_l_ext.lod")
# The engine opens every archive of Data for reading and writing, as it does in the user's own game, although
# it never writes them (the installed archives keep their install times). The sandbox lets exactly these files
# be opened so; their sizes and modification times are checked after every run (``archives_unchanged``).
ARCHIVE_SUFFIXES = (".lod", ".snd", ".vid")


def opened_for_writing(installation: Installation) -> list[Path]:
    data = installation.game_dir / "Data"
    return sorted(path for path in data.iterdir() if path.suffix.lower() in ARCHIVE_SUFFIXES and path.is_file()
                  and not path.is_symlink() and f"Data/{path.name}" not in EMPTY_ARCHIVES)


def archive_state(installation: Installation) -> dict[str, list[int]]:
    return {path.name: [path.stat().st_size, path.stat().st_mtime_ns] for path in opened_for_writing(installation)}


def archives_unchanged(installation: Installation, instance: "Instance") -> list[str]:
    """The archives whose size or modification time differs from when the instance was built (none: [])."""
    recorded = json.loads(instance.manifest.read_text())["archives"]
    now = archive_state(installation)
    return sorted(name for name in set(recorded) | set(now) if recorded.get(name) != now.get(name))
# Entries the instance starts empty or writes itself (never linked).
EMPTY_FOLDERS = ("Games", "random_maps")
NOT_LINKED = (
    "HotA_Settings.ini", "_HD3_Data/Settings/hota.ini", "_HD3_Data/Settings/nprivatelogs.bin",
    "_HD3_Data/FM_Dir.s", "DDrawCompat-Heroes3.log", *EMPTY_ARCHIVES,
)

# Wine: no Mono or Gecko installers (they would download), no menu entries on the Mac, no crash debugger
# dialog, and neither the macOS display driver nor the sound driver.
DLL_OVERRIDES = "mscoree,mshtml,winemenubuilder.exe,winedbg.exe,winemac.drv,winecoreaudio.drv=d"


def research_dir() -> Path:
    value = os.environ.get("HOTA_RESEARCH_DIR")
    return Path(value).expanduser() if value else DEFAULT_RESEARCH_DIR


@dataclass
class Settings:
    """What the instance's game is told in its own settings files (HD mod keys and the game's own)."""
    hd: dict[str, str] = field(default_factory=lambda: {
        "Language": '"#en.ini"',
        "Graphics.RenderingMode": "5",          # 32-bit GDI: draws through GDI, which the null driver keeps
        "Graphics.Resolution": "800x600",
        "Graphics.AdvMap.Threads": "0",
        "Graphics.Fullscreen.Minimize": "0",
        "Sys.AutoLobbyIn": "0",
        "Sys.WriteToIniInsteadRegistry": "1",
        "Update.CheckAtStart": "0",
        "Misc.TournamentSaver": "1",           # keep a save of every day
        "Misc.BattleSaver": "1",               # save before each battle
    })
    game: dict[str, str] = field(default_factory=lambda: {
        "Show Intro": "0",
        "Music Volume": "0",
        "Sound Volume": "0",
        "Last Music Volume": "0",
        "Last Sound Volume": "0",
        "Autosave": "1",
        "Main Game Full Screen": "0",
    })
    # HotA.dll reads AutoUpdate from this file; its updater (HotA_Update.dll) tried HTTP at start (refused by the
    # sandbox in any case).
    hota: dict[str, str] = field(default_factory=lambda: {"Enable Bckgr Sounds": "false", "AutoUpdate": "false"})
    language: str = "ru_RU.UTF-8"   # what the bundle's own launcher sets


@dataclass(frozen=True)
class Instance:
    root: Path

    @property
    def game(self) -> Path:
        return self.root / "game"

    @property
    def prefix(self) -> Path:
        return self.root / "prefix"

    @property
    def profile(self) -> Path:
        return self.root / "sandbox.sb"

    @property
    def launcher(self) -> Path:
        return self.root / "launch.sh"

    @property
    def manifest(self) -> Path:
        return self.root / "instance.json"

    def windows_path(self, relative: str) -> str:
        return "C:\\Games\\HotA\\" + relative.replace("/", "\\")


class InstanceError(RuntimeError):
    pass


def _link_children(source: Path, target: Path, relative: str) -> list[str]:
    """Make ``target`` a real folder whose entries link to ``source``'s, except the instance's own ones."""
    target.mkdir(parents=True, exist_ok=True)
    made = []
    for child in sorted(source.iterdir()):
        name = f"{relative}/{child.name}" if relative else child.name
        if name in NOT_LINKED or name.endswith(".log"):
            continue
        if name in EMPTY_FOLDERS:
            (target / child.name).mkdir(exist_ok=True)
            continue
        if name in OWN_FOLDERS and child.is_dir() and not child.is_symlink():
            made += _link_children(child, target / child.name, name)
            continue
        (target / child.name).symlink_to(child)
        made.append(name)
    return made


def _empty_archive(installed: Path) -> bytes:
    """An empty archive of the installed one's kind; refuses an installed archive that holds entries."""
    header = installed.read_bytes()[:12] if installed.is_file() else b""
    if len(header) < 12 or header[:4] != b"LOD\0":
        raise InstanceError(f"{installed} is not an archive")
    kind, entries = struct.unpack_from("<II", header, 4)
    if entries:
        raise InstanceError(f"{installed} holds {entries} entries: it cannot be given to an instance without copying")
    return b"LOD\0" + struct.pack("<II", kind, 0) + bytes(80)


def _ini(values: dict[str, str]) -> str:
    return "".join(f"<{key}> = {value}\r\n" for key, value in values.items())


def _user_reg() -> str:
    stamp = int(_dt.datetime.now().timestamp())
    return (
        "WINE REGISTRY Version 2\n"
        ";; All keys relative to \\\\User\\\\S-1-5-21-0-0-0-1000\n\n"
        "#arch=win64\n\n"
        f"[Software\\\\Wine\\\\Drivers] {stamp}\n"
        '"Audio"=""\n'
        '"Graphics"="null"\n\n'
        f"[Software\\\\Wine\\\\WineDbg] {stamp}\n"
        '"ShowCrashDialog"=dword:00000000\n'
    )


def _check_outside(installation: Installation, root: Path) -> None:
    root = root.resolve() if root.exists() else root.absolute()
    for protected in installation.protected:
        if root == protected or protected in root.parents or root in protected.parents:
            raise InstanceError(f"An instance may not live in or around {protected}")


def launch_command(installation: Installation, instance: Instance, settings: Settings,
                   executable: str = "h3hota HD.exe") -> list[str]:
    """The command (run from ``instance.game``) that starts the game in the instance, under its sandbox."""
    environment = {
        "HOME": str(Path.home()),
        "USER": os.environ.get("USER", ""),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "WINEPREFIX": str(instance.prefix),
        "WINEDEBUG": "-all",
        "WINEDLLOVERRIDES": DLL_OVERRIDES,
        "MVK_CONFIG_LOG_LEVEL": "0",
        "LANG": settings.language,
    }
    return ["/usr/bin/sandbox-exec", "-f", str(instance.profile), "/usr/bin/env", "-i",
            *(f"{key}={value}" for key, value in environment.items()),
            str(installation.wine64), instance.windows_path(executable)]


def _launcher(installation: Installation, instance: Instance, settings: Settings) -> str:
    command = " ".join(shlex.quote(part) for part in launch_command(installation, instance, settings))
    games = instance.prefix / "drive_c/Games"
    return (
        "#!/bin/sh\n"
        "# Starts this research instance of HotA (written by hota_engine/instance.py). Run it only when nothing of\n"
        "# the user's runs in this instance's prefix; it never uses the user's prefix or writes the installation.\n"
        "set -eu\n"
        f"mkdir -p {shlex.quote(str(games))}\n"
        f"[ -L {shlex.quote(str(games / 'HotA'))} ] || ln -s {shlex.quote(str(instance.game))} "
        f"{shlex.quote(str(games / 'HotA'))}\n"
        f"cd {shlex.quote(str(instance.game))}\n"
        f"exec {command}\n"
    )


def build(installation: Installation, name: str, settings: Settings | None = None,
          parent: Path | None = None, prefix_from: "Instance | None" = None) -> Instance:
    """Lay out a new instance; starts no process. The folder must not exist yet.

    ``prefix_from``: an instance whose initialized prefix is cloned (APFS copy-on-write; Wine's own files, not
    the game's) so the new instance skips Wine's first-start setup. Its server must not be running.
    """
    settings = settings or Settings()
    if not name or "/" in name or name.startswith("."):
        raise InstanceError(f"Bad instance name: {name!r}")
    root = (parent or research_dir() / "instances") / name
    _check_outside(installation, root)
    if root.exists():
        raise InstanceError(f"{root} exists already")
    instance = Instance(root)
    linked = _link_children(installation.game_dir, instance.game, "")
    for folder in EMPTY_FOLDERS:
        (instance.game / folder).mkdir(exist_ok=True)
    for archive in EMPTY_ARCHIVES:
        if (installation.game_dir / archive).exists():
            (instance.game / archive).write_bytes(_empty_archive(installation.game_dir / archive))
    app_path = "Z:" + str(instance.game).replace("/", "\\") + "\\"
    # The HD mod replaces a settings file without its version line by its defaults.
    hd = {"Version": installation.hd_mod_version() or "0", **settings.hd}
    game = {"AppPath": f'"{app_path}"', **settings.game}
    (instance.game / "_HD3_Data/Settings/hota.ini").write_text(_ini(hd) + "\r\n" + _ini(game), encoding="latin-1")
    (instance.game / "HotA_Settings.ini").write_text(
        "[Game Settings]\r\n\r\n" + "".join(f"{key}={value}\r\n" for key, value in settings.hota.items()),
        encoding="latin-1")
    if prefix_from is not None:
        from .check import server_pid
        if not (prefix_from.prefix / "system.reg").is_file():
            raise InstanceError(f"{prefix_from.prefix} is not an initialized prefix")
        if server_pid(prefix_from.prefix) is not None:
            raise InstanceError(f"{prefix_from.prefix} is in use")
        subprocess.run(["cp", "-c", "-R", str(prefix_from.prefix), str(instance.prefix)], check=True)
        link = instance.prefix / "drive_c/Games/HotA"
        if link.is_symlink():
            link.unlink()
    else:
        instance.prefix.mkdir(parents=True)
        (instance.prefix / "user.reg").write_text(_user_reg())
    instance.profile.write_text(sandbox.profile(installation.protected,
                                                open_for_writing=opened_for_writing(installation)))
    instance.launcher.write_text(_launcher(installation, instance, settings))
    instance.launcher.chmod(0o755)
    instance.manifest.write_text(json.dumps({
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "installation": installation.identity(),
        "protected": [str(path) for path in installation.protected],
        "archives": archive_state(installation),
        "linked_entries": len(linked),
        "settings": {"hd": hd, "game": game, "hota": settings.hota, "language": settings.language},
        "wine_dll_overrides": DLL_OVERRIDES,
        "prefix_from": str(prefix_from.root) if prefix_from is not None else None,
        "launch": launch_command(installation, instance, settings),
    }, indent=2) + "\n")
    verify(installation, instance)
    return instance


def verify(installation: Installation, instance: Instance) -> list[str]:
    """Every path the game writes must be the instance's own; every link must point into the game folder."""
    problems = []
    archives = [archive for archive in EMPTY_ARCHIVES if (installation.game_dir / archive).exists()]
    for relative in ("HotA_Settings.ini", "_HD3_Data/Settings/hota.ini", "_HD3_Data", "_HD3_Data/Settings",
                     "Games", "random_maps", "Maps", "Data", *archives):
        path = instance.game / relative
        if path.is_symlink():
            problems.append(f"{relative} is a link")
        elif not path.exists():
            problems.append(f"{relative} is missing")
    for folder, folders, files in os.walk(instance.game):  # does not descend into linked folders
        for name in folders + files:
            path = Path(folder) / name
            if path.is_symlink():
                target = Path(os.readlink(path))
                if installation.game_dir not in target.parents:
                    problems.append(f"{path.relative_to(instance.game)} links outside the game folder: {target}")
    if problems:
        raise InstanceError("; ".join(problems))
    return problems
