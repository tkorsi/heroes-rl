"""Start a research instance's game and drive it through ``hotactl``: what any player can do and see.

Every process runs in the instance's own Wine prefix, under its sandbox, with the macOS display and
sound drivers disabled. Stopping an instance stops its own Wine server (``wineserver -k`` with the
instance's prefix), which ends exactly the processes of that prefix and nothing else.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
import subprocess
import time

from .install import Installation
from .instance import DLL_OVERRIDES, Instance, Settings

CONTROLLER = Path.home() / "Projects/Heroes-artifacts/hota/tools/hotactl.exe"


def windows_path(path: Path) -> str:
    return "Z:" + str(path.resolve()).replace("/", "\\")


def environment(installation: Installation, instance: Instance, settings: Settings | None = None) -> dict:
    settings = settings or Settings()
    return {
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


def _sandboxed(installation: Installation, instance: Instance, *command: str) -> list[str]:
    return ["/usr/bin/sandbox-exec", "-f", str(instance.profile), str(installation.wine64), *command]


@dataclass
class Window:
    handle: int
    pid: int
    visible: bool
    x: int
    y: int
    width: int
    height: int
    kind: str
    title: str


def read_bmp(path: Path) -> tuple[int, int, bytes]:
    """Width, height and top-down BGRA rows of a BMP that ``hotactl`` wrote."""
    blob = path.read_bytes()
    offset, = struct.unpack_from("<I", blob, 10)
    width, height = struct.unpack_from("<ii", blob, 18)
    return width, abs(height), blob[offset:offset + width * abs(height) * 4]


class Controller:
    """A running ``hotactl`` in the instance's prefix."""

    def __init__(self, installation: Installation, instance: Instance, controller: Path = CONTROLLER):
        self.instance = instance
        self.process = subprocess.Popen(
            _sandboxed(installation, instance, windows_path(controller)), cwd=instance.game,
            env=environment(installation, instance), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        greeting = self.process.stdout.readline()
        if not greeting.startswith("ok hotactl"):
            raise RuntimeError(f"hotactl did not start: {greeting!r}")

    def ask(self, command: str) -> list[str]:
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()
        lines = []
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"hotactl ended during {command!r}")
            line = line.rstrip("\n")
            if line.startswith(("ok", "err")):
                if line.startswith("err"):
                    raise RuntimeError(f"{command}: {line}")
                return lines + [line]
            lines.append(line)

    def windows(self) -> list[Window]:
        rows = []
        for line in self.ask("windows")[:-1]:
            _, handle, pid, visible, x, y, width, height, rest = line.split(" ", 8)
            kind, _, title = rest.partition("|")
            rows.append(Window(int(handle, 16), int(pid), visible == "1", int(x), int(y), int(width), int(height),
                               kind, title))
        return rows

    def capture(self, window: Window | int, path: Path, through_print: bool = False) -> tuple[int, int, bytes]:
        handle = window.handle if isinstance(window, Window) else window
        self.ask(f"{'print' if through_print else 'capture'} {handle:#x} {windows_path(path)}")
        return read_bmp(path)

    def click(self, x: int, y: int, right: bool = False) -> None:
        self.ask(f"{'rclick' if right else 'click'} {x} {y}")

    def key(self, vk: int) -> None:
        self.ask(f"key {vk}")

    def type(self, text: str) -> None:
        self.ask(f"type {text}")

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                self.ask("quit")
            except RuntimeError:
                pass
            self.process.wait(timeout=10)


def start_game(installation: Installation, instance: Instance, log: Path, executable: str = "h3hota HD.exe",
               debug: str | None = None):
    """Start the game in the instance (detached from this process's terminal); returns the Popen.

    ``debug`` is a ``WINEDEBUG`` value for the game's own messages (default: none)."""
    games = instance.prefix / "drive_c/Games"
    games.mkdir(parents=True, exist_ok=True)
    link = games / "HotA"
    if not link.is_symlink():
        link.symlink_to(instance.game)
    stream = open(log, "ab")
    return subprocess.Popen(_sandboxed(installation, instance, instance.windows_path(executable)),
                            cwd=instance.game, env={**environment(installation, instance),
                                                    **({"WINEDEBUG": debug} if debug else {})},
                            stdin=subprocess.DEVNULL,
                            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)


def stop(installation: Installation, instance: Instance, timeout: float = 30) -> None:
    """End every process of the instance's own prefix (its Wine server) and wait until it is gone."""
    env = environment(installation, instance)
    subprocess.run([str(installation.wineserver), "-k"], env=env, timeout=timeout)
    subprocess.run([str(installation.wineserver), "-w"], env=env, timeout=timeout)


def wait_for_window(controller: Controller, predicate, timeout: float = 60, interval: float = 0.5) -> Window:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for window in controller.windows():
            if predicate(window):
                return window
        time.sleep(interval)
    raise TimeoutError("No matching window")
