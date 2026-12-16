"""The installed game, read-only: where it is, what version it is, and which of its files it writes itself.

Nothing here starts a process or writes a file. Paths are configurable: ``HOTA_GAME_DIR`` names the game
folder (default ``~/Desktop/HotA.app/Contents/Resources/Game``), ``HOTA_WINE_DIR`` the Wine build that runs
it (default: the one in the same application bundle), and ``HOTA_USER_SUPPORT`` the folder of the user's
own launcher and Wine prefix, which research must never write.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re

DEFAULT_GAME_DIR = Path.home() / "Desktop/HotA.app/Contents/Resources/Game"
DEFAULT_USER_SUPPORT = Path.home() / "Library/Application Support/Heroes III HotA"

# Paths (relative to the game folder) the game writes while it runs, seen on 2026-12-16 or named by its
# settings. A research instance owns its own copy of each; none is ever a link into the installation.
WRITTEN_BY_GAME = (
    "HotA_Settings.ini",
    "_HD3_Data/Settings/hota.ini",
    "_HD3_Data/Settings/nprivatelogs.bin",
    "_HD3_Data/FM_Dir.s",
    "Games",
    "random_maps",
    "DDrawCompat-Heroes3.log",
)
# The executables and libraries whose bytes identify the game a record was made with.
KEY_FILES = (
    "h3hota HD.exe", "h3hota.exe", "HotA.dll", "HotA.dat", "HotA_Update.dll", "_HD3_.dll", "HD_HOTA.dll",
    "HW_HOTA.dll", "patcher_x86.dll", "patcher_x86.ini", "xdd.dll",
)


class InstallationError(RuntimeError):
    pass


def _environment_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _written(relative: str) -> bool:
    return any(relative == entry or relative.startswith(entry + "/") for entry in WRITTEN_BY_GAME) \
        or relative.endswith(".log")


@dataclass(frozen=True)
class Installation:
    game_dir: Path
    wine_dir: Path
    user_support: Path

    @classmethod
    def locate(cls, game_dir: str | Path | None = None, wine_dir: str | Path | None = None,
               user_support: str | Path | None = None) -> "Installation":
        game = Path(game_dir).expanduser() if game_dir else _environment_path("HOTA_GAME_DIR", DEFAULT_GAME_DIR)
        game = game.resolve()
        if wine_dir:
            wine = Path(wine_dir).expanduser()
        else:
            wine = _environment_path("HOTA_WINE_DIR", game.parent / "Wine Crossover.app/Contents/Resources/wine")
        support = Path(user_support).expanduser() if user_support else \
            _environment_path("HOTA_USER_SUPPORT", DEFAULT_USER_SUPPORT)
        installation = cls(game, wine.resolve(), support)
        installation.verify()
        return installation

    # --- where things are ---------------------------------------------------------------------------
    @property
    def bundle_root(self) -> Path:
        """The application bundle that holds the game, or the game folder when it is not in one."""
        for parent in [self.game_dir, *self.game_dir.parents]:
            if parent.suffix == ".app":
                return parent
        return self.game_dir

    @property
    def user_prefix(self) -> Path:
        return self.user_support / "wine-prefix"

    @property
    def wine64(self) -> Path:
        return self.wine_dir / "bin/wine64"

    @property
    def wineserver(self) -> Path:
        return self.wine_dir / "bin/wineserver"

    @property
    def protected(self) -> tuple[Path, ...]:
        """Everything research must never write: the installation (with its Wine) and the user's own state."""
        kept: list[Path] = []
        for root in (self.bundle_root, self.game_dir, self.wine_dir, self.user_support):
            root = root.resolve() if root.exists() else root
            if any(root == other or other in root.parents for other in kept):
                continue  # already inside a kept root
            kept = [other for other in kept if root not in other.parents] + [root]
        return tuple(kept)

    def verify(self) -> None:
        missing = [name for name in ("h3hota HD.exe", "HotA.dll", "_HD3_.dll", "Data") if
                   not (self.game_dir / name).exists()]
        if missing:
            raise InstallationError(f"{self.game_dir} is not a HotA game folder: missing {', '.join(missing)}")
        if not self.wine64.is_file():
            raise InstallationError(f"No wine64 under {self.wine_dir}")

    # --- what it is ---------------------------------------------------------------------------------
    def hota_version(self) -> str | None:
        """The version in the build path that HotA.dll carries (e.g. ``...\\repo\\1.8.1\\HotA.dll_1.8.1\\``)."""
        match = re.search(rb"\\repo\\(\d+\.\d+(?:\.\d+)?)\\HotA\.dll_", (self.game_dir / "HotA.dll").read_bytes())
        return match.group(1).decode() if match else None

    def hd_mod_version(self) -> str | None:
        """The ``<Version>`` the HD mod's own default settings for HotA carry."""
        path = self.game_dir / "_HD3_Data/Settings/#default#hota.ini"
        if not path.is_file():
            return None
        match = re.search(r"<Version>\s*=\s*(\d+)", path.read_text(encoding="latin-1"))
        return match.group(1) if match else None

    def wine_version(self) -> str | None:
        """Read from the Wine build's ``ntdll.so`` without running it."""
        for candidate in ("lib/wine/x86_64-unix/ntdll.so", "lib/wine/i386-unix/ntdll.so"):
            path = self.wine_dir / candidate
            if path.is_file():
                match = re.search(rb"wine-\d+\.\d+(?:\.\d+)?(?: \(CrossOverFOSS [\d.]+\))?", path.read_bytes())
                if match:
                    return match.group(0).decode()
        return None

    def graphics_drivers(self) -> list[str]:
        """Which display drivers the Wine build has (``winemac``, ``winex11``); ``null`` is always built in."""
        unix = self.wine_dir / "lib/wine/x86_64-unix"
        return sorted(path.stem for path in unix.glob("wine*.so") if path.stem in ("winemac", "winex11")) \
            if unix.is_dir() else []

    def files(self) -> list[tuple[str, int, int]]:
        """Every file of the game folder the game does not write itself: (relative path, size, mtime in ns)."""
        rows = []
        for path in sorted(self.game_dir.rglob("*")):
            relative = path.relative_to(self.game_dir).as_posix()
            if path.is_file() and not path.is_symlink() and not _written(relative):
                status = path.stat()
                rows.append((relative, status.st_size, status.st_mtime_ns))
        return rows

    def identity(self, hash_key_files: bool = True) -> dict:
        """What a record names as the game it was made with. The listing digest changes with any game file."""
        files = self.files()
        listing = hashlib.sha256("\n".join(f"{name}\t{size}\t{mtime}" for name, size, mtime in files).encode())
        key = {name: _sha256(self.game_dir / name) for name in KEY_FILES
               if hash_key_files and (self.game_dir / name).is_file()}
        return {
            "game_dir": str(self.game_dir),
            "wine_dir": str(self.wine_dir),
            "hota_version": self.hota_version(),
            "hd_mod_version": self.hd_mod_version(),
            "wine_version": self.wine_version(),
            "graphics_drivers": self.graphics_drivers(),
            "files": len(files),
            "bytes": sum(size for _, size, _ in files),
            "listing_sha256": listing.hexdigest(),
            "key_sha256": key,
        }
