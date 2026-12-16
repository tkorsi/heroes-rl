"""TBB's scalable allocator for the actors, when ``HEROES_ALLOCATOR=tbb`` asks for it (macOS only, opt-in); with
``HEROES_ALLOCATOR=pool``, small C++ blocks from ``new_pool.cpp`` instead and the rest from TBB.

A hosted game spends about a fifth of its processor time allocating memory. TBB's proxy replaces the system's
allocator through a malloc zone; ``new_tbb.cpp`` sends C++ allocation straight to TBB as well, past the zone
dispatch and the zone lookup that every ``malloc`` and ``free`` otherwise pays. Neither changes a game: an
allocator decides where memory is, not what a game does. Both are inserted by the loader when a process starts,
so ``inserted()`` gives the value of ``DYLD_INSERT_LIBRARIES`` for the actors that a pool starts; the trainer
itself keeps the allocator it started with. ``new_pool.cpp`` keeps C++ blocks of up to 1,024 bytes in lists of
24 sizes per thread, from addresses it never returns (a game copy exits when it ends); TBB's proxy still serves
``malloc``, and TBB every larger or over-aligned C++ block.

``HEROES_TBB_PROXY`` names TBB's proxy (default: Homebrew's). Without it, or on another system, a pool refuses to
start rather than run without what was asked for.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

_SOURCE = Path(__file__).with_name("new_tbb.cpp")
_POOL_SOURCE = Path(__file__).with_name("new_pool.cpp")
DEFAULT_PROXY = "/opt/homebrew/lib/libtbbmalloc_proxy.dylib"


def requested():
    """Which allocator ``HEROES_ALLOCATOR`` asks for: None for the system's, "tbb" for TBB's, "pool" for the pool's
    small C++ blocks over TBB."""
    value = os.environ.get("HEROES_ALLOCATOR", "").strip().lower()
    if value in ("", "system"):
        return None
    if value not in ("tbb", "pool"):
        raise SystemExit(f"HEROES_ALLOCATOR={value!r}: the choices are 'system', 'tbb' and 'pool'")
    return value


def _interposer(folder, proxy, source=_SOURCE):
    """``source`` (``new_tbb.cpp`` or ``new_pool.cpp``) built against the TBB beside ``proxy``, once for each source
    and TBB."""
    library = proxy.parent
    stamp = hashlib.sha256(source.read_bytes() + f"|{library}".encode()).hexdigest()[:16]
    target = folder / f"heroes_{source.stem}-{stamp}.dylib"
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=f"heroes_{source.stem}-", suffix=".dylib", dir=folder)
        os.close(handle)
        subprocess.run(["c++", "-O2", "-std=c++17", "-dynamiclib", str(source), f"-L{library}", "-ltbbmalloc",
                        f"-Wl,-rpath,{library}", "-o", name], check=True, capture_output=True)
        os.replace(name, target)
    return target


def inserted(current=None):
    """``DYLD_INSERT_LIBRARIES`` for the actors: TBB's proxy, then the C++ interposer, then what was there."""
    if sys.platform != "darwin":
        raise SystemExit("HEROES_ALLOCATOR=tbb is implemented for macOS only")
    proxy = Path(os.environ.get("HEROES_TBB_PROXY", DEFAULT_PROXY))
    if not proxy.is_file():
        raise SystemExit(f"HEROES_ALLOCATOR=tbb: TBB's proxy is not at {proxy} (HEROES_TBB_PROXY names it)")
    from . import fast
    interposer = _interposer(fast._build_folder(), proxy, _POOL_SOURCE if requested() == "pool" else _SOURCE)
    ours = [str(proxy), str(interposer)]
    rest = [item for item in (current or "").split(":") if item and item not in ours]
    return ":".join(ours + rest)
