"""Command line of the HotA research software; see ``hota/__init__.py``."""
from __future__ import annotations

import argparse
import json
import sys

from . import check, instance
from .install import Installation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m hota_engine", description=__doc__)
    parser.add_argument("--game", help="the HotA game folder (default: $HOTA_GAME_DIR or the Desktop bundle)")
    parser.add_argument("--wine", help="the Wine build's folder (default: the one in the game's bundle)")
    commands = parser.add_subparsers(dest="command", required=True)
    inventory = commands.add_parser("inventory", help="what is installed (read-only)")
    inventory.add_argument("--no-hash", action="store_true", help="skip the key files' SHA-256")
    commands.add_parser("check", help="is the user's game running; which prefixes are busy (read-only)")
    build = commands.add_parser("instance", help="build an isolated research instance (starts nothing)")
    build.add_argument("name")
    build.add_argument("--prefix-from", help="clone the initialized Wine prefix of this instance (not running)")
    show = commands.add_parser("command", help="print the command that starts an instance")
    show.add_argument("name")
    arguments = parser.parse_args(argv)

    installation = Installation.locate(arguments.game, arguments.wine)
    if arguments.command == "inventory":
        print(json.dumps(installation.identity(hash_key_files=not arguments.no_hash), indent=2))
    elif arguments.command == "check":
        prefixes = sorted((instance.research_dir() / "instances").glob("*/prefix"))
        print(json.dumps(check.report(installation, prefixes), indent=2))
    elif arguments.command == "instance":
        source = instance.Instance(instance.research_dir() / "instances" / arguments.prefix_from) \
            if arguments.prefix_from else None
        built = instance.build(installation, arguments.name, prefix_from=source)
        print(f"Built {built.root}\nStart it with: {built.launcher}")
    elif arguments.command == "command":
        print((instance.research_dir() / "instances" / arguments.name / "launch.sh").read_text(), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
