"""Read-only checks before anything starts: is the user's own game running, and which Wine prefixes are busy.

A Wine prefix is busy while its server runs. The server keeps a lock on ``lock`` in
``/tmp/.wine-UID/server-DEV-INODE`` (device and inode of the prefix folder); asking the kernel who holds
that lock (``F_GETLK``) neither takes nor disturbs it.
"""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import struct
import subprocess

from .install import Installation

# macOS ``struct flock``: l_start, l_len (off_t), l_pid (pid_t), l_type, l_whence (short).
_FLOCK = "qqihh"


def server_dir(prefix: Path) -> Path | None:
    if not prefix.is_dir():
        return None
    status = prefix.stat()
    return Path(f"/tmp/.wine-{os.getuid()}/server-{status.st_dev:x}-{status.st_ino:x}")


def server_pid(prefix: Path) -> int | None:
    """The process that holds the prefix's server lock, or None when no server runs for it."""
    folder = server_dir(prefix)
    lock = folder / "lock" if folder else None
    if lock is None or not lock.is_file():
        return None
    descriptor = os.open(lock, os.O_RDONLY)
    try:
        request = struct.pack(_FLOCK, 0, 0, 0, fcntl.F_RDLCK, os.SEEK_SET)
        answer = fcntl.fcntl(descriptor, fcntl.F_GETLK, request)
    finally:
        os.close(descriptor)
    _, _, pid, kind, _ = struct.unpack(_FLOCK, answer)
    return pid if kind != fcntl.F_UNLCK else None


def _current_directory(pid: int) -> str | None:
    result = subprocess.run(["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"], capture_output=True, text=True)
    for line in result.stdout.splitlines():
        if line.startswith("n"):
            return line[1:]
    return None


def game_processes(installation: Installation) -> list[dict]:
    """Processes of the installation's Wine that run a game executable, with their working folders."""
    listing = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, check=True).stdout
    wine = str(installation.wine_dir)
    rows = []
    for line in listing.splitlines():
        pid_text, _, command = line.strip().partition(" ")
        if wine in command and "h3hota" in command.lower():
            pid = int(pid_text)
            rows.append({"pid": pid, "command": command.strip(), "cwd": _current_directory(pid)})
    return rows


def report(installation: Installation, research_prefixes: list[Path]) -> dict:
    user_game = str(installation.game_dir)
    games = game_processes(installation)
    return {
        "user_prefix": str(installation.user_prefix),
        "user_prefix_server_pid": server_pid(installation.user_prefix),
        "user_games": [game for game in games if game["cwd"] == user_game],
        "other_games": [game for game in games if game["cwd"] != user_game],
        "research_prefixes": {str(prefix): server_pid(prefix) for prefix in research_prefixes},
    }
