"""Maps made by VCMI's own random map generator, kept with the seed and options that made them and what they hold.

    python tools/experiments/rmg.py --seed 2026112801 --out DIR [--template 2SM2c] [--monsters normal]
        [--water none] [--size 36] [--runtime RUNTIME] [--data GAME_DATA]
    python tools/experiments/rmg.py --analyse MAP.vmap
    python tools/experiments/rmg.py --derive MAP.vmap --stack-scale SCALE [--obstacle-keep SHARE] [--no-monthly-spawns]
        [--starting-buildings] [--no-neutral-towns] --out DIR

``RUNTIME`` is a frozen engine with ``bin/vcmimapgen`` (engine/ExperimentReplay/MapGenMain.cpp). The generator runs
with the same seed and options, each time in a new throwaway profile, until two runs agree (apart from the header's
creation time), at most five times. The seed alone does not always give the same map: VCMI's zone placer orders
zones by memory address, so a run now and then lays them out differently. The kept file, not the seed, is the map. Both players get a Castle main town. DIR receives ``<name>.vmap``,
``<name>.json`` (the generator's report, the options, the file's SHA-256 and the analysis below) and ``<name>.txt``
(a text picture of the map). Nothing is played.

``--supported`` keeps the map to what the engine's policy interface handles today. Every town, neutral ones too, is
a Castle (the template format's zone ``townTypes``, ``vcmimapgen --town-factions castle``): other factions' towns
greet a visiting hero with building notices the engine refuses (the Tower's Wall of Knowledge). The generator is told, through
the template format's own zone bans (``vcmimapgen --ban-categories``), to leave bonus objects, dwellings, creature
banks, Pandora's boxes, seer huts and other objects out of its treasure pool; afterwards every visitable object whose type is not in ``SUPPORTED`` is removed from the
generated map (the monolith pairs the generator lays for connections it cannot make passages of, and resource-giving
objects whose notices the engine refuses). The record lists every removed object; nothing else is changed.

The analysis lists the objects by type and the players' main towns; how far the map is from mirror-symmetric
(terrain, blocked tiles and visitable objects compared with their images under x -> width - 1 - x, which is what
the blue mirror assumes); and the way between the two towns: the fewest neutral stacks a hero must beat to get from
one town's gate to the other's (a stack attacks a hero on its own tile and the eight around it, and is gone once
beaten), which stacks those are, and the length of the shortest walk when every stack is beaten.

``--derive`` makes a curriculum step from a kept map without running the generator again: every neutral stack's
amount is multiplied by ``SCALE`` (rounded half up, at least one creature), and ``SCALE`` 0 removes every stack.
Towns, mines, resources, treasure and terrain stay as generated. ``--obstacle-keep SHARE`` keeps that share of the
obstacles (the blocking objects with no visitable tile: mountains, trees, lakes and the like), chosen by a generator
seeded with the map's seed, so a smaller share removes a superset of what a larger one removed; 0 leaves an open map
with the generated terrain, towns and objects. ``--starting-buildings`` gives each player's town the buildings the
training scenario starts with (fort, first creature dwelling and tavern; ``docs/temporary-restrictions.md``,
prebuilt starting taverns). ``--no-neutral-towns`` removes the towns no player owns. ``--no-monthly-spawns`` sets the map header's
``allowMonthlyMonsters`` to false (engine patch 0032), so no new wandering armies appear at month boundaries; stacks
on the map still grow weekly by the engine's rules. DIR receives the derived map, its record (the source map's name,
SHA-256 and seed, the scale, every changed stack and the analysis) and its picture.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import heapq
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPOSITORY = Path(__file__).resolve().parents[2]
RUNTIME = Path("~/Projects/Heroes-artifacts/runtime/claude-rmg-v3").expanduser()
GAME_DATA = Path("~/Projects/Heroes-artifacts/game-data").expanduser()
COLORS = ("red", "blue", "tan", "green", "orange", "purple", "teal", "pink")
# Objects a hero takes or uses up by visiting: their tile is free afterwards.
TAKEN = {"resource", "randomResource", "treasureChest", "campfire", "spellScroll", "artifact", "randomArtifact",
         "randomArtifactTreasure", "randomArtifactMinor", "randomArtifactMajor", "randomArtifactRelic", "pandoraBox",
         "seaChest", "flotsam", "shipwreckSurvivor", "oceanBottle"}
STACKS = {"monster", "randomMonster", "randomMonsterLevel1", "randomMonsterLevel2", "randomMonsterLevel3",
          "randomMonsterLevel4", "randomMonsterLevel5", "randomMonsterLevel6", "randomMonsterLevel7"}
IMPASSABLE_TERRAIN = {"wt", "rc"}  # water and rock
ATTEMPTS = 5  # generator runs at most, until two agree
# Visitable object types whose interactions the engine's policy interface handles: towns, neutral stacks, mines,
# resource piles, treasure chests, and artifacts and spell scrolls, which the no-artifacts-v1 policy turns into a
# message on visit. Others stop the game as unsupported (2026-11-28 compatibility check: seer huts, swan ponds,
# mystical gardens, witch huts and magic wells; by the plugin's code also monoliths, dwellings, markets and
# taverns). The grail has no tile to visit.
SUPPORTED = {"town", "monster", "mine", "abandonedMine", "resource", "randomResource", "treasureChest", "grail",
             "artifact", "spellScroll", "randomArtifact", "randomArtifactTreasure", "randomArtifactMinor",
             "randomArtifactMajor", "randomArtifactRelic"}
# Treasure categories left out of the generator's pool. Resources and artifacts stay: without them the generator
# has nothing for its high-value treasure tiers and fails.
SUPPORTED_BANS = "bonus,dwelling,creatureBank,pandorasBox,seerHut,other"


def members(path):
    """The map file's members, JSON parsed; VCMI's writer puts a mod's name on comment lines of their own."""
    with zipfile.ZipFile(path) as archive:
        result = {}
        for name in archive.namelist():
            text = archive.read(name).decode("utf-8")
            result[name] = json.loads("\n".join(line for line in text.splitlines()
                                                if not line.lstrip().startswith("//")))
    return result


def visitable(item):
    return "template" not in item or any(char in "AT" for line in item["template"]["mask"] for char in line)


def keep_supported(parts):
    """The map without the visitable objects whose type is not in SUPPORTED, and the removed objects."""
    kept, removed = [], []
    for item in parts["objects.json"]:
        if visitable(item) and item["type"] not in SUPPORTED:
            removed.append({"type": item["type"], "subtype": item.get("subtype"), "x": item["x"], "y": item["y"],
                            "instance": item.get("instanceName")})
        else:
            kept.append(item)
    return {**parts, "objects.json": kept}, removed


def obstacle(item):
    """A blocking object with no visitable tile."""
    return ("template" in item and not visitable(item)
            and any(char == "B" for line in item["template"]["mask"] for char in line))


SCENARIO_BUILDINGS = ["core:fort", "core:dwellingLvl1", "core:tavern"]  # the training scenario's starting towns


def derive(parts, stack_scale, monthly_spawns=True, obstacle_keep=1.0, obstacle_seed=0, starting_buildings=False,
           neutral_towns=True):
    """The map with every neutral stack's amount scaled (0 removes the stacks), ``obstacle_keep`` of its obstacles
    kept, its players' towns with the scenario's starting buildings if ``starting_buildings``, its neutral towns
    unless not ``neutral_towns``, and, unless ``monthly_spawns``, no new wandering armies at month boundaries; the
    changed stacks, the removed obstacles and the removed towns. The obstacles removed are the first ones of a shuffle seeded with ``obstacle_seed``, so a smaller
    share removes a superset of what a larger one removed."""
    if not stack_scale >= 0:
        raise ValueError("a stack scale is 0 or more")
    if not 0 <= obstacle_keep <= 1:
        raise ValueError("the share of obstacles kept is between 0 and 1")
    obstacles = [index for index, item in enumerate(parts["objects.json"]) if obstacle(item)]
    order = list(obstacles)
    random.Random(obstacle_seed).shuffle(order)
    dropped = set(order[:len(order) - math.floor(len(order) * obstacle_keep + 0.5)])
    objects, changes, removed, towns_removed = [], [], [], []
    for index, item in enumerate(parts["objects.json"]):
        if index in dropped:
            removed.append({"type": item["type"], "subtype": item.get("subtype"), "x": item["x"], "y": item["y"]})
            continue
        if item["type"] == "town":
            owner = (item.get("options") or {}).get("owner")
            if owner is None and not neutral_towns:
                towns_removed.append({"subtype": item.get("subtype"), "x": item["x"], "y": item["y"]})
                continue
            if owner is not None and starting_buildings:
                item = {**item, "options": {**item["options"],
                                            "buildings": {"allOf": list(SCENARIO_BUILDINGS), "noneOf": []}}}
        if item["type"] not in STACKS:
            objects.append(item)
            continue
        amount = (item.get("options") or {}).get("amount")
        change = {"type": item["type"], "creature": item.get("subtype"), "x": item["x"], "y": item["y"],
                  "amount": amount}
        if stack_scale == 0:
            changes.append({**change, "now": None})
            continue
        if not amount:
            raise ValueError(f"the stack at ({item['x']}, {item['y']}) has no amount to scale")
        now = max(1, math.floor(amount * stack_scale + 0.5))
        objects.append({**item, "options": {**item["options"], "amount": now}})
        changes.append({**change, "now": now})
    header = dict(parts["header.json"])
    if not monthly_spawns:
        header["allowMonthlyMonsters"] = False
    return {**parts, "header.json": header, "objects.json": objects}, changes, removed, towns_removed


def write(path, parts):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in parts.items():
            archive.writestr(name, json.dumps(value, indent=1))


def comparable(parts):
    header = {key: value for key, value in parts["header.json"].items() if key != "creationDateTime"}
    return {**parts, "header.json": header}


class Map:
    def __init__(self, parts):
        header = parts["header.json"]
        surface = header["mapLevels"]["surface"]
        self.width, self.height = surface["width"], surface["height"]
        self.header, self.objects = header, parts["objects.json"]
        self.terrain = [[cell[:2] for cell in row] for row in parts["surface_terrain.json"]]  # [y][x]
        self.blocked, self.visit = set(), {}  # tile -> object of the visitable tile
        for item in self.objects:
            if item.get("l", 0) != 0 or "template" not in item:  # the grail has no template: it is dug up
                continue
            mask = item["template"]["mask"]
            height, width = len(mask), len(mask[0])
            for row, line in enumerate(mask):
                for col, char in enumerate(line):
                    tile = (item["x"] - (width - 1 - col), item["y"] - (height - 1 - row))
                    if char in "BA":
                        self.blocked.add(tile)
                    if char in "AT":
                        self.visit[tile] = item
        self.stacks = {tile: item for tile, item in self.visit.items() if item["type"] in STACKS}

    def inside(self, tile):
        return 0 <= tile[0] < self.width and 0 <= tile[1] < self.height

    def towns(self):
        """{color: visitable tile} of the players' towns."""
        return {item["options"]["owner"]: tile for tile, item in self.visit.items()
                if item["type"] == "town" and (item.get("options") or {}).get("owner") in COLORS}

    @staticmethod
    def around(tile):
        x, y = tile
        return [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]

    def free(self, tile):
        """A tile a hero can stand on once what can be taken there is taken (stacks are handled apart)."""
        if not self.inside(tile) or self.terrain[tile[1]][tile[0]] in IMPASSABLE_TERRAIN:
            return False
        item = self.visit.get(tile)
        if item is not None:
            return item["type"] in TAKEN or item["type"] in STACKS
        return tile not in self.blocked

    def zone(self, stack):
        return {stack, *self.around(stack)}

    def route(self, start, goal):
        """(fewest stacks to beat, the stacks, steps when all are beaten) from beside ``start`` to beside ``goal``.

        Searched over (tile, stacks beaten) with the stacks as a set, by the number beaten first and steps second;
        entering a tile in an unbeaten stack's zone beats that stack."""
        zones = {stack: self.zone(stack) for stack in self.stacks}
        guarding = {}
        for stack, tiles in zones.items():
            for tile in tiles:
                guarding.setdefault(tile, set()).add(stack)
        targets = {tile for tile in self.around(goal) if self.free(tile)}
        starts = [tile for tile in self.around(start) if self.free(tile) and tile not in self.stacks]
        queue, best = [], {}
        for tile in starts:
            beaten = frozenset(guarding.get(tile, ()))
            heapq.heappush(queue, (len(beaten), 0, tile, beaten))
        while queue:
            fights, steps, tile, beaten = heapq.heappop(queue)
            if tile in targets:
                return fights, sorted(beaten), self.walk(starts, targets)
            key = (tile, beaten)
            if best.get(key, (1 << 30)) <= steps:
                continue
            best[key] = steps
            for near in self.around(tile):
                if not self.free(near):
                    continue
                now = beaten | (guarding.get(near, set()) - beaten)
                if len(now) > fights + 3:  # a route needing many more fights than the best so far is not wanted
                    continue
                heapq.heappush(queue, (len(now), steps + 1, near, frozenset(now)))
        return None, [], None

    def walk(self, starts, targets):
        """Steps of the shortest walk from ``starts`` to ``targets`` with every stack beaten."""
        seen, queue = set(starts), deque((tile, 0) for tile in starts)
        while queue:
            tile, steps = queue.popleft()
            if tile in targets:
                return steps
            for near in self.around(tile):
                if near not in seen and self.free(near):
                    seen.add(near)
                    queue.append((near, steps + 1))
        return None

    def symmetry(self):
        """Shares of tiles (and visitable objects) that agree with their mirror image x -> width - 1 - x."""
        mirror = lambda tile: (self.width - 1 - tile[0], tile[1])  # noqa: E731
        tiles = [(x, y) for y in range(self.height) for x in range(self.width)]
        terrain = sum(self.terrain[y][x] == self.terrain[y][self.width - 1 - x] for x, y in tiles) / len(tiles)
        blocked = sum((tile in self.blocked) == (mirror(tile) in self.blocked) for tile in tiles) / len(tiles)
        kinds = {tile: item["type"] for tile, item in self.visit.items()}
        objects = sum(kinds.get(mirror(tile)) == kind for tile, kind in kinds.items()) / max(1, len(kinds))
        towns = self.towns()
        return {"terrain": round(terrain, 3), "blocked": round(blocked, 3), "visitable_objects": round(objects, 3),
                "towns_mirror": ("red" in towns and "blue" in towns and mirror(towns["red"]) == towns["blue"])}

    def picture(self):
        marks = {"town": "T", "mine": "m", "monolithTwoWay": "@", "monolithOneWayEntrance": "@",
                 "monolithOneWayExit": "@", "subterraneanGate": "@"}
        lines = []
        towns = {tile: color for color, tile in self.towns().items()}
        for y in range(self.height):
            line = ""
            for x in range(self.width):
                tile, item = (x, y), self.visit.get((x, y))
                if tile in towns:
                    line += "R" if towns[tile] == "red" else "B"
                elif item is not None:
                    kind = item["type"]
                    line += "M" if kind in STACKS else "$" if kind in TAKEN else marks.get(kind, "o")
                elif self.terrain[y][x] in IMPASSABLE_TERRAIN:
                    line += "~" if self.terrain[y][x] == "wt" else "^"
                else:
                    line += "#" if tile in self.blocked else "."
            lines.append(line)
        legend = ("R/B red/blue town gate, T other town gate, M neutral stack, m mine, @ teleport, $ taken on visit, "
                  "o other visitable, # blocked, ~ water, ^ rock, . free")
        return "\n".join(lines) + "\n" + legend + "\n"


def analyse(parts):
    world = Map(parts)
    towns = world.towns()
    players = {}
    for color, info in (world.header.get("players") or {}).items():
        players[color] = {"main_town": info.get("mainTown"), "can_play": info.get("canPlay"),
                          "town_gate": list(towns[color]) if color in towns else None,
                          "factions": (info.get("allowedFactions") or {}).get("anyOf")}
    report = {"width": world.width, "height": world.height, "objects": len(world.objects),
              "objects_by_type": dict(sorted(Counter(item["type"] for item in world.objects).items())),
              "players": players, "symmetry": world.symmetry(),
              "own_start_on_right": [color for color, info in players.items()
                                     if info["main_town"] and 2 * info["main_town"]["x"] > world.width - 1]}
    stacks = [{"tile": list(tile), "creature": item["subtype"], "amount": (item.get("options") or {}).get("amount")}
              for tile, item in sorted(world.stacks.items())]
    report["neutral_stacks"] = stacks
    if "red" in towns and "blue" in towns:
        fights, beaten, steps = world.route(towns["red"], towns["blue"])
        report["route_between_towns"] = {
            "fewest_stacks": fights, "steps_with_all_beaten": steps,
            "stacks": [{"tile": list(tile), "creature": world.stacks[tile]["subtype"],
                        "amount": (world.stacks[tile].get("options") or {}).get("amount")} for tile in beaten]}
    return report, world.picture()


def generate(seed, options, runtime, data, work):
    """The map file and report of one generator run in a new profile under ``work``."""
    profile = Path(tempfile.mkdtemp(dir=work))
    (profile / "config").mkdir()
    (profile / "Data").symlink_to(Path(data).resolve() / "Data", target_is_directory=True)
    out, report = profile / "map.vmap", profile / "report.json"
    command = [str(Path(runtime) / "bin" / "vcmimapgen"), "--seed", str(seed), "--out", str(out), "--report",
               str(report), *(item for key, value in options.items() for item in (f"--{key}", str(value)))]
    result = subprocess.run(command, cwd=Path(runtime) / "bin", env={"VCMI_USER_DATA_DIR": str(profile),
                            "PATH": "/usr/bin:/bin", "HOME": str(Path.home())}, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"vcmimapgen failed ({result.returncode}): {result.stderr[-2000:]}")
    return out, json.loads(report.read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analyse", type=Path, help="only analyse this map file and print the report")
    parser.add_argument("--derive", type=Path, help="make a curriculum step from this kept map (see --stack-scale)")
    parser.add_argument("--stack-scale", type=float, help="with --derive: multiply every neutral stack's amount; 0 "
                        "removes the stacks")
    parser.add_argument("--obstacle-keep", type=float, default=1.0,
                        help="with --derive: the share of obstacles kept (default 1: all)")
    parser.add_argument("--starting-buildings", action="store_true",
                        help="with --derive: players' towns start with the training scenario's fort, dwelling and tavern")
    parser.add_argument("--no-neutral-towns", action="store_true", help="with --derive: remove the towns no player owns")
    parser.add_argument("--no-monthly-spawns", action="store_true",
                        help="with --derive: no new wandering armies at month boundaries")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--template", default="2SM2c")
    parser.add_argument("--monsters", default="normal", choices=("weak", "normal", "strong", "random"))
    parser.add_argument("--water", default="none", choices=("none", "normal", "islands", "random"))
    parser.add_argument("--size", type=int, default=36)
    parser.add_argument("--supported", action="store_true",
                        help="ban the unsupported treasure categories and remove unsupported visitable objects")
    parser.add_argument("--runtime", type=Path, default=RUNTIME)
    parser.add_argument("--data", type=Path, default=GAME_DATA)
    arguments = parser.parse_args(argv)
    if arguments.analyse:
        report, picture = analyse(members(arguments.analyse))
        print(picture)
        print(json.dumps(report, indent=1))
        return
    if arguments.derive:
        if arguments.stack_scale is None or arguments.out is None:
            parser.error("--derive needs --stack-scale and --out")
        derive_map(arguments.derive.expanduser().resolve(), arguments.stack_scale, not arguments.no_monthly_spawns,
                   arguments.out.expanduser().resolve(), arguments.obstacle_keep, arguments.starting_buildings,
                   not arguments.no_neutral_towns)
        return
    if arguments.seed is None or arguments.out is None:
        parser.error("--seed and --out are needed to generate a map")
    options = {"template": arguments.template, "size": arguments.size, "levels": 1, "players": 2,
               "faction": "castle", "water": arguments.water, "monsters": arguments.monsters}
    if arguments.supported:
        options["ban-categories"] = SUPPORTED_BANS
        options["town-factions"] = "castle"  # other factions' towns send building notices the engine refuses
    out = arguments.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    name = f"rmg-{arguments.template}-{arguments.size}-{arguments.monsters}-s{arguments.seed}"
    if arguments.supported:
        name += "-supported"
    if (out / f"{name}.vmap").exists():
        raise SystemExit(f"{out / name}.vmap exists already; a kept map is never replaced")
    work = Path(tempfile.mkdtemp(prefix="rmg-"))
    try:
        # The generator's zone placer keeps zones in containers ordered by their memory addresses, so a run now and
        # then lays the zones out differently from the same seed. The kept map is the first one two runs agree on.
        outcomes, first, report = [], None, None
        for attempt in range(1, ATTEMPTS + 1):
            path, generated = generate(arguments.seed, options, arguments.runtime, arguments.data, work)
            content = comparable(members(path))
            match = next((outcome for outcome in outcomes if outcome["content"] == content), None)
            if match is None:
                outcomes.append({"content": content, "path": path, "report": generated, "runs": 1})
                continue
            match["runs"] += 1
            first, report = match["path"], match["report"]
            break
        if first is None:
            raise SystemExit(f"No two of {ATTEMPTS} generator runs with the same seed and options agreed")
        runs = {"generator_runs": attempt, "distinct_maps": len(outcomes)}
        removed = []
        if arguments.supported:
            parts, removed = keep_supported(members(first))
            write(out / f"{name}.vmap", parts)
        else:
            shutil.copyfile(first, out / f"{name}.vmap")
        analysis, picture = analyse(members(out / f"{name}.vmap"))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    digest = hashlib.sha256((out / f"{name}.vmap").read_bytes()).hexdigest()
    record = {"schema": "heroes-generated-map-v1", "map": f"{name}.vmap", "sha256": digest, "seed": arguments.seed,
              "options": options, "generator": {**report, "out": None}, "runtime": str(arguments.runtime),
              "reproduced": runs, "supported_only": arguments.supported,
              "supported_types": sorted(SUPPORTED) if arguments.supported else None,
              "removed_after_generation": removed, "analysis": analysis, "argv": sys.argv}
    (out / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    (out / f"{name}.txt").write_text(picture)
    print(picture)
    print(json.dumps({key: record[key] for key in ("map", "sha256", "seed", "options")}, indent=1))
    print("removed after generation:", dict(Counter(item["type"] for item in removed)))
    print(json.dumps({key: analysis[key] for key in ("players", "symmetry", "own_start_on_right",
                                                     "route_between_towns") if key in analysis}, indent=1))


def derive_map(source, stack_scale, monthly_spawns, out, obstacle_keep=1.0, starting_buildings=False, neutral_towns=True):
    """Write the curriculum step of ``source`` with its record and picture to ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    name = (f"{source.stem}-stacks{stack_scale:g}" + ("" if obstacle_keep == 1 else f"-obstacles{obstacle_keep:g}")
            + ("-scenario" if starting_buildings else "") + ("" if neutral_towns else "-noneutral")
            + ("" if monthly_spawns else "-nospawn"))
    if (out / f"{name}.vmap").exists():
        raise SystemExit(f"{out / name}.vmap exists already; a kept map is never replaced")
    record_path = source.with_suffix(".json")
    source_record = json.loads(record_path.read_text()) if record_path.exists() else {}
    obstacle_seed = source_record.get("seed") or 0
    parts, changes, removed, towns_removed = derive(members(source), stack_scale, monthly_spawns, obstacle_keep,
                                                    obstacle_seed, starting_buildings, neutral_towns)
    write(out / f"{name}.vmap", parts)
    analysis, picture = analyse(members(out / f"{name}.vmap"))
    digest = hashlib.sha256((out / f"{name}.vmap").read_bytes()).hexdigest()
    record = {"schema": "heroes-derived-map-v1", "map": f"{name}.vmap", "sha256": digest,
              "source": {"map": source.name, "path": str(source),
                         "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                         "record": record_path.name if source_record else None},
              "seed": source_record.get("seed"), "options": source_record.get("options"),
              "stack_scale": stack_scale, "monthly_spawns": monthly_spawns, "stack_changes": changes,
              "obstacle_keep": obstacle_keep, "obstacle_seed": obstacle_seed, "obstacles_removed": removed,
              "starting_buildings": SCENARIO_BUILDINGS if starting_buildings else None, "neutral_towns": neutral_towns,
              "towns_removed": towns_removed,
              "analysis": analysis, "argv": sys.argv}
    (out / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")
    (out / f"{name}.txt").write_text(picture)
    print(json.dumps({key: record[key] for key in ("map", "sha256", "seed", "stack_scale", "monthly_spawns")}))
    print(json.dumps({key: analysis[key] for key in ("own_start_on_right", "route_between_towns") if key in analysis}))


if __name__ == "__main__":
    main()
