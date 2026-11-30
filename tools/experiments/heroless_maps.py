"""Copies of generated maps in which one player starts without a hero, and a start mix that uses them.

    python tools/experiments/heroless_maps.py OUT_DIR MAP.vmap [MAP.vmap ...]
        [--mix PARENT_MIX.json --share S --prefix nk- --out-mix OUT_MIX.json]

Why (journal, 2026-11-30, "Recovery after losing the last hero"): on the generated maps a player's town starts with
a fort alone, no tavern and no dwelling. A seat whose only hero dies early almost never hires another one. It ends
its turn for the rest of the game in self-play, and against Nullkiller it is overrun. Practice games that begin in
that state show the policy the situation, and the other seat an undefended town.

A VCMI JSON map (.vmap, a zip of header.json, objects.json and surface_terrain.json) names each player's main town
in its header, with ``"generateHero": true`` when the game places a starting hero there
(``CGameState::placeStartingHeroes``). For every map and every player named in ``--players`` (default red and
blue) this writes one copy, ``<map>-<player>-heroless.vmap``, in which that player's flag is false. Everything else
is the same file: the same members in the same order with the same dates, every other member's bytes unchanged, and
the header's JSON the same but for that one field. The player then begins with its town and no hero, and must build
a tavern before it can hire one.

With ``--mix`` it also writes a start mix (``heroes.starts``). It keeps every entry of the parent mix, and gives each
heroless copy of a map whose parent entry's name starts with ``--prefix`` a share of that entry's weight. The copies
take ``S`` of all games together and their originals the rest of those entries' weight, so nothing else in the mix
changes. ``manifest.json`` in OUT_DIR lists each copy with both files' SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

PLAYERS = ("red", "blue")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def heroless_header(text, player):
    """The header.json text with ``player``'s main town generating no hero; refused unless it generated one."""
    header = json.loads(text)
    town = (header.get("players") or {}).get(player, {}).get("mainTown")
    if not isinstance(town, dict) or town.get("generateHero") is not True:
        raise ValueError(f"{player} has no main town that generates a starting hero")
    town["generateHero"] = False
    return json.dumps(header, ensure_ascii=False, indent="\t")


def copy(source, target, player):
    """Write ``target``: the map ``source`` with ``player`` starting heroless."""
    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(f"{target} exists")
    with zipfile.ZipFile(source) as reading:
        members = reading.infolist()
        names = [member.filename for member in members]
        if "header.json" not in names or len(set(names)) != len(names):
            raise ValueError(f"{source} is not a JSON map with one header")
        contents = {member.filename: reading.read(member) for member in members}
    contents["header.json"] = heroless_header(contents["header.json"].decode("utf-8"), player).encode("utf-8")
    temporary = target.with_name(target.name + ".part")
    with zipfile.ZipFile(temporary, "w") as writing:
        for member in members:
            info = zipfile.ZipInfo(member.filename, date_time=member.date_time)
            info.compress_type, info.external_attr = member.compress_type, member.external_attr
            writing.writestr(info, contents[member.filename])
    temporary.rename(target)
    return target


def mix(parent, copies, share, prefix):
    """The start mix: ``parent``'s entries, with the heroless ``copies`` ({original file: [(player, file)]}) taking
    ``share`` of all games out of the weight of the entries whose name starts with ``prefix``. A copy is named
    ``heroless/<its original's name>-<player>``."""
    entries = parent["starts"]
    total = sum(float(entry.get("weight", 1.0)) for entry in entries)
    chosen = [entry for entry in entries if entry["name"].startswith(prefix)]
    if not chosen or any(entry["file"] is None or str(Path(entry["file"]).resolve()) not in copies for entry in chosen):
        raise ValueError(f"every entry named {prefix}… needs its map among the copies")
    pool = sum(float(entry.get("weight", 1.0)) for entry in chosen)
    if not 0 < share * total < pool:
        raise ValueError(f"a share of {share} does not fit in the {pool / total:.3f} the {prefix}… entries hold")
    fraction = share * total / pool  # of each chosen entry's weight, to its copies
    out = []
    for entry in entries:
        if not entry["name"].startswith(prefix):
            out.append(dict(entry))
            continue
        weight = float(entry.get("weight", 1.0))
        out.append({**entry, "weight": round(weight * (1 - fraction), 8)})
        found = copies[str(Path(entry["file"]).resolve())]
        out.extend({**{k: v for k, v in entry.items() if k not in ("name", "file", "weight")},
                    "name": f"heroless/{entry['name']}-{player}", "file": file,
                    "weight": round(weight * fraction / len(found), 8)}
                   for player, file in found)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("maps", type=Path, nargs="+")
    parser.add_argument("--players", default=",".join(PLAYERS), help="comma-separated players to make heroless")
    parser.add_argument("--mix", type=Path, help="the parent start mix")
    parser.add_argument("--share", type=float, help="the share of all games that begin from a heroless copy")
    parser.add_argument("--prefix", default="nk-", help="the parent entries whose maps were copied")
    parser.add_argument("--out-mix", type=Path)
    arguments = parser.parse_args(argv)
    players = tuple(arguments.players.split(","))
    if not players or any(player not in PLAYERS for player in players):
        parser.error(f"--players takes some of {', '.join(PLAYERS)}")
    if (arguments.mix is None) != (arguments.share is None) or (arguments.mix is None) != (arguments.out_mix is None):
        parser.error("--mix, --share and --out-mix go together")
    if arguments.out_mix is not None and arguments.out_mix.exists():
        parser.error(f"{arguments.out_mix} exists")
    arguments.out.mkdir(parents=True, exist_ok=True)
    manifest, copies = [], {}
    for source in arguments.maps:
        source = source.resolve()
        for player in players:
            target = copy(source, arguments.out / f"{source.stem}-{player}-heroless.vmap", player)
            manifest.append({"source": str(source), "source_sha256": sha256(source), "player": player,
                             "file": str(target.resolve()), "sha256": sha256(target)})
            copies.setdefault(str(source), []).append((player, str(target.resolve())))
    (arguments.out / "manifest.json").write_text(json.dumps({"tool": "tools/experiments/heroless_maps.py",
                                                             "players": list(players), "copies": manifest},
                                                            indent=1) + "\n")
    if arguments.mix is not None:
        parent = json.loads(arguments.mix.read_text())
        starts = mix(parent, copies, arguments.share, arguments.prefix)
        arguments.out_mix.write_text(json.dumps({
            "schema": parent["schema"],
            "note": (f"{arguments.mix}'s mix with {arguments.share:.0%} of all games from heroless copies of its "
                     f"{arguments.prefix}… maps (players {', '.join(players)}; tools/experiments/heroless_maps.py; "
                     "journal, 2026-11-30, \"Recovery after losing the last hero\")"),
            "parent": str(arguments.mix.resolve()), "parent_sha256": sha256(arguments.mix),
            "starts": starts}, indent=1) + "\n")
    print(f"{len(manifest)} heroless maps in {arguments.out}" + (f"; mix {arguments.out_mix}" if arguments.out_mix else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
