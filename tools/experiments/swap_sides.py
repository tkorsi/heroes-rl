"""A copy of a two-player map with the two sides' starting towns and heroes exchanged.

    python tools/experiments/swap_sides.py MAP.vmap OUT.vmap

Red's town and hero take blue's places and blue's take red's; every other object (mines, guards, resources), the
terrain, and each color's hero, army and buildings stay as they are. The header's main towns follow. On the
mirror-symmetric training map this separates a policy's color (and turn order) from the side of the map it starts
on: a policy that learned a route in map coordinates takes it from the wrong side.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile


def swapped(header, objects):
    """The header and objects of the map with red's and blue's starting town and hero exchanged."""
    places = {}
    for item in objects:
        owner = item.get("options", {}).get("owner")
        if item.get("type") in ("town", "hero") and owner in ("red", "blue"):
            if (item["type"], owner) in places:
                raise ValueError(f"More than one {owner} {item['type']}: only one of each can be exchanged")
            places[item["type"], owner] = item
    for kind in ("town", "hero"):
        if (kind, "red") not in places or (kind, "blue") not in places:
            raise ValueError(f"The map needs one red and one blue {kind}")
        red, blue = places[kind, "red"], places[kind, "blue"]
        for key in ("x", "y", "l"):
            red[key], blue[key] = blue[key], red[key]
    players = header["players"]
    red, blue = players["red"]["mainTown"], players["blue"]["mainTown"]
    for key in ("x", "y", "l"):
        red[key], blue[key] = blue[key], red[key]
    header["description"] = header.get("description", "") + " Red and blue start on each other's side."
    return header, objects


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    arguments = parser.parse_args(argv)
    with zipfile.ZipFile(arguments.source) as source:
        members = {name: source.read(name) for name in source.namelist()}
    header, objects = swapped(json.loads(members["header.json"]), json.loads(members["objects.json"]))
    members["header.json"] = json.dumps(header, separators=(",", ":")).encode()
    members["objects.json"] = json.dumps(objects, separators=(",", ":")).encode()
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(arguments.out, "x", compression=zipfile.ZIP_DEFLATED) as out:
        for name, data in members.items():
            out.writestr(name, data)
    print(f"{arguments.out}: red's and blue's starting towns and heroes exchanged")


if __name__ == "__main__":
    main()
