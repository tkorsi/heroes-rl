"""A macOS sandbox profile under which a research instance runs.

Everything is allowed except writing into the protected folders (the installation with its Wine build,
and the user's own launcher state and Wine prefix) and any IP network traffic. The kernel checks the
real path after following links, so a write through a link into the installation is refused too.
Unix sockets stay allowed: Wine's processes talk to their server through one.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable


def _string(path: Path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def profile(protected: Iterable[Path], allow_network: bool = False, open_for_writing: Iterable[Path] = ()) -> str:
    """``open_for_writing``: existing files inside a protected folder the game opens with write access.

    Only their contents may be written (``file-write-data``, which an open for writing needs); creating,
    deleting, renaming, or changing their mode, owner, flags or extended attributes stays refused. The
    later rule wins, so the exceptions follow the refusals.
    """
    lines = [
        "(version 1)",
        ";; Research instance of HotA: written by hota_engine/sandbox.py.",
        "(allow default)",
    ]
    for root in protected:
        lines.append(f"(deny file-write* (subpath {_string(Path(root))}))")
    for path in open_for_writing:
        lines.append(f"(allow file-write-data (literal {_string(Path(path))}))")
    if not allow_network:
        lines += [
            '(deny network-outbound (remote ip "*:*"))',
            '(deny network-inbound (local ip "*:*"))',
            '(deny network-bind (local ip "*:*"))',
        ]
    return "\n".join(lines) + "\n"
