"""Mirror-symmetric layouts of the training map's objects: the same towns, heroes, mines, guards and gold piles at
other places, for practice games that move the castles.

    python tools/experiments/layouts.py --out DIR --train 32 --held-out 12 --seed 7 [--base MAP] [--rehearsal 0.2]
        [--profile placements|guarded]

Every layout keeps the base map's terrain, players, rules and objects (with their templates and options) and draws
new places for them on red's half; blue's half is its mirror image, x -> width - 1 - x for every visitable tile, so a
seat shown the map mirrored (``--mirror-blue``) sees the same world from either side. A layout is kept only when no
two objects share a tile, every blocking tile keeps a free tile around it toward other objects, and a hero leaving
its town can walk to every object's entrance. ``DIR`` gets ``train/*.vmap``, ``held-out/*.vmap``, a manifest per set
(``heroes.starts`` levels, the held-out one marked as such), ``train-mix.json`` (the training layouts, with the base
map as an ordinary start of share ``--rehearsal``) and ``held-out-mix.json`` (for evaluation only).

The ``neutrals`` profile adds neutral armies to the placements: two 1,000-gold piles per home half, one watched by
a weak or medium stack and the other by a medium or strong one (tiers below). No stack attacks a hero on the tiles
beside a town's entrance, and a hero can walk from one town to the other without stepping where a stack attacks, so
every fight is a choice.

The ``guarded`` profile adds guarded routes and neutral armies: each home half ends at a wall of rocks
(a column at x 12-14 and its mirror), open only at two gaps, and each gap is held by a neutral stack, one of the weak
or medium tier and the other of the medium or strong tier (10 halberdiers, 8 griffins or 3 cavaliers). Every way
from one town to the other then leads through a gap guard, which a check confirms. The towns stand at x 3-8, and
each home half also holds a 1,000-gold pile watched by 5 swordsmen beside the original objects.

The ``directions`` profile puts the enemy town in other directions than straight across, with no neutral stack at
all: per side a town with its hero, a sawmill, a gold pile near the town and two gold mines, and no guard. The
layouts cycle through three families. In a *horizontal* layout blue's objects are red's mirrored left to right and
shifted up to 6 rows; in a *diagonal* one, mirrored and shifted 14 to 24 rows; in a *vertical* one, both towns stand
on the same side of the middle and blue's objects are red's shifted 14 to 26 rows and up to 8 columns. With the
seat-relative view (``--seat-relative``), which mirrors a seat whose town stands right of the middle, a seat then
sees the enemy town to its right, to its upper or lower right, or above or below its own; each seat's own
surroundings are the same as the other's, moved. Every object is at least 3 steps nearer its own town than the
other town, so each side's mines and gold lie on its own side. The manifest names each layout's family and the
offset of the enemy town's entrance from a seat's own in that seat's view.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import zipfile

REPOSITORY = Path(__file__).resolve().parents[2]
BASE = REPOSITORY / "maps" / "hero-management-v6-36x36-gold.vmap"


def read_map(path):
    with zipfile.ZipFile(path) as source:
        return {name: source.read(name) for name in source.namelist()}


def write_map(path, members):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as out:
        for name, data in members.items():
            out.writestr(name, data)


class Shape:
    """An object template's tiles relative to its visitable tile: the anchor is the mask's bottom-right tile."""

    def __init__(self, template):
        mask = template["mask"]
        height, width = len(mask), len(mask[0])
        cells = [(col, row, char) for row, line in enumerate(mask) for col, char in enumerate(line) if char != " "]
        visit = [(col, row) for col, row, char in cells if char == "A"]
        if len(visit) != 1:
            raise ValueError(f"A template needs one visitable tile: {mask}")
        vcol, vrow = visit[0]
        # Offsets of every tile from the visitable tile, and of the anchor (the object's x, y) from it.
        self.anchor = (width - 1 - vcol, height - 1 - vrow)
        self.tiles = [(col - vcol, row - vrow) for col, row, _ in cells]
        self.blocked = [(col - vcol, row - vrow) for col, row, char in cells if char in "BA"]

    def place(self, visit):
        x, y = visit
        return ({(x + dx, y + dy) for dx, dy in self.tiles}, {(x + dx, y + dy) for dx, dy in self.blocked},
                (x + self.anchor[0], y + self.anchor[1]))


def neighbours(tile):
    x, y = tile
    return [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


class Layout:
    """The places drawn for one layout: red's half and its mirror."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.occupied, self.blocked, self.entrances = set(), set(), []
        self.placed = []  # (role, visit, anchor)
        self.extra = []  # map objects of the guarded profile, written as they are
        self.guards = set()  # tiles of the gap guards: blocking unless beaten

    def inside(self, tiles):
        return all(0 <= x < self.width and 0 <= y < self.height for x, y in tiles)

    def fits(self, tiles, blocked, visit, half, max_x=None):
        mirror = {(self.width - 1 - x, y) for x, y in tiles}
        if not self.inside(tiles) or tiles & mirror or tiles & self.occupied or mirror & self.occupied:
            return False
        if half and any(x >= self.width // 2 for x, _ in tiles):
            return False
        if max_x is not None and any(x > max_x for x, _ in tiles):
            return False
        # A free tile around every blocking tile toward the objects already placed, and a free tile beside the
        # entrance to stand on.
        ring = {near for tile in blocked for near in neighbours(tile)} - tiles
        if ring & self.blocked or {(self.width - 1 - x, y) for x, y in ring} & self.blocked:
            return False
        return any(near not in self.occupied and near not in tiles and self.inside([near]) for near in neighbours(visit))

    def add(self, role, shape, visit, mirrored=True):
        tiles, blocked, anchor = shape.place(visit)
        self.occupied |= tiles
        self.blocked |= blocked
        self.entrances.append(visit)
        self.placed.append((role, visit, anchor, shape))
        if mirrored:
            other = (self.width - 1 - visit[0], visit[1])
            tiles, blocked, anchor = shape.place(other)
            self.occupied |= tiles
            self.blocked |= blocked
            self.entrances.append(other)
            self.placed.append((role + "_mirror", other, anchor, shape))

    def reach(self, start, passable_through=()):
        """The tiles a hero leaving ``start`` reaches over unblocked tiles (``passable_through`` counts as free)."""
        free = lambda tile: self.inside([tile]) and (tile not in self.blocked or tile in passable_through)  # noqa: E731
        seen, queue = {start}, deque([start])
        while queue:
            tile = queue.popleft()
            for near in neighbours(tile):
                if near not in seen and free(near):
                    seen.add(near)
                    queue.append(near)
        return seen

    def monsters(self):
        """The tiles of every neutral stack placed so far (their entrances)."""
        return {visit for role, visit, _, _ in self.placed if role.removesuffix("_mirror") in ("monster", "treasure_guard")} \
            | set(self.guards)

    def zone(self):
        """The tiles a neutral stack attacks a hero on: its own and the eight around it."""
        return {near for tile in self.monsters() for near in (tile, *neighbours(tile))}

    def open_route(self, start, goal, passable_through=()):
        """Whether a hero leaving ``start`` reaches a tile beside ``goal`` without stepping where a stack attacks."""
        zone = self.zone()
        free = lambda tile: (self.inside([tile]) and (tile not in self.blocked or tile in passable_through)  # noqa: E731
                             and tile not in zone)
        seen, queue = {start}, deque([start])
        while queue:
            tile = queue.popleft()
            for near in neighbours(tile):
                if near not in seen and free(near):
                    seen.add(near)
                    queue.append(near)
        return goal in seen or any(near in seen for near in neighbours(goal))

    def reaches_any(self, start, goals, passable_through=()):
        """Whether a hero leaving ``start`` reaches one of ``goals`` without stepping where a stack attacks."""
        zone = self.zone()
        free = lambda tile: (self.inside([tile]) and (tile not in self.blocked or tile in passable_through)  # noqa: E731
                             and tile not in zone)
        seen, queue = {start}, deque([start])
        while queue:
            tile = queue.popleft()
            if tile in goals:
                return True
            for near in neighbours(tile):
                if near not in seen and free(near):
                    seen.add(near)
                    queue.append(near)
        return False

    def exits_free(self, entrance):
        """Whether no stack attacks a hero on the free tiles beside a town's entrance."""
        zone = self.zone()
        return not any(near in zone for near in neighbours(entrance) if near not in self.blocked)

    def connected(self, start, passable_through=()):
        """Whether a hero leaving ``start`` reaches a tile beside every entrance over unblocked tiles."""
        seen = self.reach(start, set(passable_through) | self.guards)
        return all(entrance in seen or any(near in seen for near in neighbours(entrance)) for entrance in self.entrances)


def draw(base_objects, size, generator, attempts=2000):
    """A layout of ``base_objects`` (red's and blue's of each kind), or None after ``attempts`` failed draws."""
    width, height = size
    kinds = {}
    for item in base_objects:
        kinds.setdefault(role_of(item), []).append(item)
    town, hero = kinds["town"][0], kinds["hero"][0]
    shapes = {role: Shape(items[0]["template"]) for role, items in kinds.items()}
    for _ in range(attempts):
        layout = Layout(width, height)
        x, y = generator.randint(3, 12), generator.randint(5, height - 3)
        tiles, blocked, _ = shapes["town"].place((x, y))
        if not layout.fits(tiles, blocked, (x, y), half=True):
            continue
        layout.add("town", shapes["town"], (x, y))
        town_visit = (x, y)
        ok = True
        # Per side: one sawmill with its guard beside the way to it, one gold pile near the town, two gold mines.
        plan = [("mine_sawmill", 1), ("resource", 1), ("mine_gold", 2)]
        for role, count in plan:
            for _ in range(count):
                for _ in range(200):
                    if role == "resource":
                        visit = (town_visit[0] + generator.randint(-3, 5), town_visit[1] + generator.randint(-1, 6))
                    else:
                        visit = (generator.randint(1, width // 2 - 2), generator.randint(1, height - 2))
                        if abs(visit[0] - town_visit[0]) + abs(visit[1] - town_visit[1]) < 7:
                            continue
                    tiles, blocked, _ = shapes[role].place(visit)
                    if layout.fits(tiles, blocked, visit, half=True):
                        layout.add(role, shapes[role], visit)
                        if role == "mine_sawmill":
                            ok = place_guard(layout, shapes["monster"], visit, town_visit, generator)
                        break
                else:
                    ok = False
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            continue
        # The heroes stand in their towns' entrances, as on the base map; the town entrances are walkable for this.
        entrances = {town_visit, (width - 1 - town_visit[0], town_visit[1])}
        if not layout.connected(town_visit, passable_through=entrances):
            continue
        return layout, town, hero
    return None


FAMILIES = ("horizontal", "diagonal", "vertical")  # of the directions profile, drawn in turn


class DirectedLayout(Layout):
    """A layout whose blue side is red's moved by ``transform``, a function of a tile: mirrored left to right and
    shifted (horizontal and diagonal families) or only shifted (vertical family). As in the mirror-symmetric
    profiles, a ``_mirror`` role names blue's counterpart of red's object. Both copies are checked with their own
    footprints."""

    def __init__(self, width, height, transform):
        super().__init__(width, height)
        self.transform = transform

    def fits_pair(self, shape, visit):
        """Whether ``shape`` fits at ``visit`` and at its counterpart: both inside the map, apart from each other and
        from every object placed, with a free tile around each blocking tile and one beside each entrance."""
        other = self.transform(visit)
        tiles, blocked, _ = shape.place(visit)
        other_tiles, other_blocked, _ = shape.place(other)
        if not self.inside(tiles) or not self.inside(other_tiles) or tiles & other_tiles:
            return False
        if (tiles | other_tiles) & self.occupied:
            return False
        for own, own_blocked, rest_blocked in ((tiles, blocked, other_blocked), (other_tiles, other_blocked, blocked)):
            ring = {near for tile in own_blocked for near in neighbours(tile)} - own
            if ring & (self.blocked | rest_blocked):
                return False
        taken = self.occupied | tiles | other_tiles
        return all(any(near not in taken and self.inside([near]) for near in neighbours(entrance))
                   for entrance in (visit, other))

    def add(self, role, shape, visit, mirrored=True):
        for name, tile in ((role, visit), (role + "_mirror", self.transform(visit))):
            tiles, blocked, anchor = shape.place(tile)
            self.occupied |= tiles
            self.blocked |= blocked
            self.entrances.append(tile)
            self.placed.append((name, tile, anchor, shape))


def steps(a, b):
    """The fewest king's moves between two tiles on an open map."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def draw_directions(base_objects, size, generator, family, attempts=4000):
    """A layout of the directions profile in ``family`` (one of FAMILIES) and its shift, or None after ``attempts``
    failed draws."""
    width, height = size
    kinds = {}
    for item in base_objects:
        kinds.setdefault(role_of(item), []).append(item)
    town, hero = kinds["town"][0], kinds["hero"][0]
    shapes = {role: Shape(items[0]["template"]) for role, items in kinds.items()}
    right = lambda tile: 2 * tile[0] > width - 1  # noqa: E731 - the seat-relative view mirrors a town right of the middle
    for _ in range(attempts):
        if family == "vertical":
            dx, dy = generator.randint(-8, 8), generator.choice((-1, 1)) * generator.randint(14, 26)
            transform = lambda tile, dx=dx, dy=dy: (tile[0] + dx, tile[1] + dy)  # noqa: E731
            x = generator.randint(3, 13)
            if generator.random() < 0.5:
                x = width - 1 - x
        else:
            dx = None
            dy = (generator.randint(-6, 6) if family == "horizontal"
                  else generator.choice((-1, 1)) * generator.randint(14, 24))
            transform = lambda tile, dy=dy: (width - 1 - tile[0], tile[1] + dy)  # noqa: E731
            x = generator.randint(3, 12)
        red = (x, generator.randint(5, height - 3))
        blue = transform(red)
        # Each town at least four columns from the middle, on the side its family puts it.
        if not 5 <= blue[1] <= height - 3 or not all(c <= width // 2 - 5 or c >= width - width // 2 + 4
                                                      for c in (red[0], blue[0])):
            continue
        if (right(red) != right(blue)) != (family != "vertical"):
            continue
        layout = DirectedLayout(width, height, transform)
        if not layout.fits_pair(shapes["town"], red):
            continue
        layout.add("town", shapes["town"], red)
        ok = True
        # Per side: one sawmill, one gold pile near the town and two gold mines, as in the placements profile
        # without the sawmill's guard.
        for role, count in (("mine_sawmill", 1), ("resource", 1), ("mine_gold", 2)):
            for _ in range(count):
                for _ in range(300):
                    if role == "resource":
                        visit = (red[0] + generator.randint(-3, 5), red[1] + generator.randint(-1, 6))
                    else:
                        visit = (generator.randint(1, width - 2), generator.randint(1, height - 2))
                        if steps(visit, red) < 6:
                            continue
                    other = transform(visit)
                    if steps(visit, red) + 3 > steps(visit, blue) or steps(other, blue) + 3 > steps(other, red):
                        continue
                    if layout.fits_pair(shapes[role], visit):
                        layout.add(role, shapes[role], visit)
                        break
                else:
                    ok = False
                    break
            if not ok:
                break
        if not ok or not layout.connected(red, passable_through={red, blue}):
            continue
        layout.family, layout.shift = family, (dx, dy)
        return layout, town, hero
    return None


def views(red, blue, width):
    """The offset of the enemy town's entrance from a seat's own in that seat's seat-relative view, per color."""
    def shown(tile, mirrored):
        return (width - 1 - tile[0], tile[1]) if mirrored else tile
    found = {}
    for color, own, enemy in (("red", red, blue), ("blue", blue, red)):
        mirrored = 2 * own[0] > width - 1
        a, b = shown(own, mirrored), shown(enemy, mirrored)
        found[color] = [b[0] - a[0], b[1] - a[1]]
    return found


def check_counterparts(members, layout):
    """That the map file's objects stand where ``layout`` placed them (each hero in its town's entrance), each of
    red's with blue's counterpart at its moved place, and that no neutral stack is among them."""
    found = entrances(members)
    written = sorted((role, visit) for role, _, visit in found if role != "hero")
    placed = sorted((role.removesuffix("_mirror"), visit) for role, visit, _, _ in layout.placed)
    if written != placed:
        raise ValueError(f"The written objects are not the placed ones: {written} != {placed}")
    heroes = sorted(visit for role, _, visit in found if role == "hero")
    if heroes != sorted(visit for role, visit in placed if role == "town"):
        raise ValueError(f"The heroes do not stand in the towns' entrances: {heroes}")
    tiles = {(role, visit) for role, visit, _, _ in layout.placed}
    for role, visit, _, _ in layout.placed:
        if not role.endswith("_mirror") and (role + "_mirror", layout.transform(visit)) not in tiles:
            raise ValueError(f"The {role} at {visit} has no counterpart at {layout.transform(visit)}")
    if any(item["type"] == "monster" for item in json.loads(members["objects.json"])):
        raise ValueError("A layout of the directions profile has a neutral stack")


def place_guard(layout, shape, mine, town, generator, max_x=None, role="monster"):
    """A guard two to four tiles from the mine's entrance on the side of the town."""
    for _ in range(200):
        step = generator.randint(2, 4)
        dx = (town[0] > mine[0]) - (town[0] < mine[0])
        dy = (town[1] > mine[1]) - (town[1] < mine[1])
        visit = (mine[0] + dx * step + generator.randint(-1, 1), mine[1] + dy * step + generator.randint(-1, 1))
        tiles, blocked, _ = shape.place(visit)
        if layout.fits(tiles, blocked, visit, half=True, max_x=max_x):
            layout.add(role, shape, visit)
            return True
    return False


# The neutral stacks of the guarded profile: (creature, its id, amount). Fight values: 10 halberdiers about 1,150,
# 8 griffins about 2,800, 3 cavaliers about 5,800, 5 swordsmen about 2,200; the heroes start with 25 pikemen (2,000).
TIERS = {"weak": ("halberdier", 1, 10), "medium": ("griffin", 4, 8), "strong": ("cavalier", 10, 3)}
TREASURE_GUARD = ("swordsman", 6, 5)
TREASURE_GOLD = 1000
ROCK = "AVLrk5d0.def"  # a one-tile rock that stands on dirt


def monster_item(templates, creature, name, anchor):
    kind, subid, amount = creature
    return {"instanceName": name, "type": "monster", "subtype": kind, "x": anchor[0], "y": anchor[1], "l": 0,
            "template": templates.find(oid=54, subid=subid)[0].json(),
            "options": {"amount": amount, "character": "savage", "neverFlees": True, "noGrowing": True}}


GAP_TIERS = (("weak", "medium"), ("medium", "strong"))  # the two gaps' tier choices (stage-2 probe)
# The economy profile's mines (VCMI subtype, object subid) and piles (subtype, subid, amounts), as in VCMI's
# config/objects/moddables.json.
ECONOMY_MINES = {"mine_ore": ("orePit", 2), "mine_crystal": ("crystalCavern", 4)}
PILES = {"wood": (0, (6, 10)), "ore": (2, (6, 10)), "mercury": (1, (3, 5)), "sulfur": (3, (3, 5)),
         "crystal": (4, (3, 5)), "gems": (5, (3, 5))}


def economy_item(templates, role, name, anchor, generator=None, pile=None):
    """A map object of the economy profile: an unguarded mine, or a resource pile of a drawn amount."""
    if role in ECONOMY_MINES:
        subtype, subid = ECONOMY_MINES[role]
        template = (templates.find(oid=53, subid=subid, terrain="dirt") or templates.find(oid=53, subid=subid))[0]
        return {"instanceName": name, "type": "mine", "subtype": subtype, "x": anchor[0], "y": anchor[1], "l": 0,
                "template": template.json(), "options": {"army": []}}
    subid, (low, high) = PILES[pile]
    return {"instanceName": name, "type": "resource", "subtype": pile, "x": anchor[0], "y": anchor[1], "l": 0,
            "template": templates.find(oid=79, subid=subid)[0].json(),
            "options": {"amount": generator.randint(low, high), "army": []}}


def draw_guarded(base_objects, size, generator, templates, attempts=4000, walls=True, gap_tiers=GAP_TIERS,
                 economy=False):
    """A layout of the guarded profile (``walls``) or of the neutral-armies profile, or None after ``attempts``
    failed draws."""
    width, height = size
    kinds = {}
    for item in base_objects:
        kinds.setdefault(role_of(item), []).append(item)
    town, hero = kinds["town"][0], kinds["hero"][0]
    shapes = {role: Shape(items[0]["template"]) for role, items in kinds.items()}
    if economy:
        for role, (_, subid) in ECONOMY_MINES.items():
            shapes[role] = Shape((templates.find(oid=53, subid=subid, terrain="dirt")
                                  or templates.find(oid=53, subid=subid))[0].json())
        shapes["pile"] = Shape(templates.find(oid=79, subid=0)[0].json())  # every pile is a one-by-two template
    for _ in range(attempts):
        layout = Layout(width, height)
        layout.piles = []
        wall = generator.randint(12, 14)
        home = wall - 2 if walls else width // 2 - 1  # home objects keep the wall's column and the one before it free
        x, y = (generator.randint(3, 8) if walls else generator.randint(3, 12)), generator.randint(5, height - 3)
        tiles, blocked, _ = shapes["town"].place((x, y))
        if not layout.fits(tiles, blocked, (x, y), half=True, max_x=home):
            continue
        layout.add("town", shapes["town"], (x, y))
        town_visit = (x, y)
        ok = True
        plan = [("mine_sawmill", 1), ("resource", 1), ("mine_gold", 2), ("treasure", 1 if walls else 2)]
        if economy:
            plan += [("mine_ore", 1), ("mine_crystal", 1), ("pile", 2)]
        for role, count in plan:
            for _ in range(count):
                shape = shapes["resource" if role == "treasure" else role]
                for _ in range(300):
                    if role == "resource":
                        visit = (town_visit[0] + generator.randint(-3, 5), town_visit[1] + generator.randint(-1, 6))
                    else:
                        visit = (generator.randint(1, home), generator.randint(1, height - 2))
                        if abs(visit[0] - town_visit[0]) + abs(visit[1] - town_visit[1]) < 7:
                            continue
                    tiles, blocked, _ = shape.place(visit)
                    if layout.fits(tiles, blocked, visit, half=True, max_x=home):
                        layout.add(role, shape, visit)
                        if role == "pile":
                            layout.piles.append(generator.choice(sorted(PILES)))
                        if role == "mine_sawmill":
                            ok = place_guard(layout, shapes["monster"], visit, town_visit, generator, max_x=home)
                        elif role == "treasure":
                            ok = place_guard(layout, shapes["monster"], visit, town_visit, generator, max_x=home,
                                             role="treasure_guard")
                        break
                else:
                    ok = False
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            continue
        town_visit_other = (width - 1 - town_visit[0], town_visit[1])
        if not walls:
            # Neutral armies: the treasure guards' tiers, and no stack on a town's doorstep or across the way between
            # the towns, so that every fight is a choice.
            tiers = [generator.choice(("weak", "medium")), generator.choice(("medium", "strong"))]
            layout.treasure_tiers = tiers
            entrances = {town_visit, town_visit_other}
            if (not layout.exits_free(town_visit) or not layout.connected(town_visit, passable_through=entrances)
                    or not layout.open_route(town_visit, town_visit_other, passable_through=entrances)):
                continue
            layout.gaps = []
            return layout, town, hero
        if not layout.exits_free(town_visit):
            continue
        gaps = sorted(generator.sample(range(2, height - 2), 2))
        if gaps[1] - gaps[0] < 8:
            continue
        tiers = [generator.choice(gap_tiers[0]), generator.choice(gap_tiers[1])]
        generator.shuffle(tiers)
        rock = templates.find(animation=ROCK)[0].json()
        for row in range(height):
            for column in (wall, width - 1 - wall):
                tile = (column, row)
                if row in gaps:
                    tier = tiers[gaps.index(row)]
                    layout.guards.add(tile)
                    layout.blocked.add(tile)
                    layout.extra.append(("gap_guard", tier, monster_item(templates, TIERS[tier], "", tile)))
                else:
                    layout.blocked.add(tile)
                    layout.extra.append(("rock", None, {"instanceName": "", "type": "rock", "subtype": "object",
                                                        "x": column, "y": row, "l": 0, "template": rock, "options": {}}))
                layout.occupied.add(tile)
        entrances = {town_visit, (width - 1 - town_visit[0], town_visit[1])}
        if not layout.connected(town_visit, passable_through=entrances):
            continue
        # Every way to the other town leads through a gap guard: without beating one, it is out of reach.
        other = (width - 1 - town_visit[0], town_visit[1])
        unguarded = layout.reach(town_visit, passable_through=entrances)
        if other in unguarded or any(near in unguarded for near in neighbours(other)):
            continue
        # A hero leaving its town can walk up to each of its own wall's gap guards (to a tile two steps from it,
        # from where it may step in and attack) without being attacked on the way.
        if not all(layout.reaches_any(town_visit, {(wall - 2, row + dy) for dy in (-2, -1, 0, 1, 2)},
                                      passable_through=entrances) for row in gaps):
            continue
        layout.gaps = [(row, tiers[index]) for index, row in enumerate(gaps)]
        return layout, town, hero
    return None


def role_of(item):
    if item["type"] == "mine":
        return {"sawmill": "mine_sawmill", "orePit": "mine_ore", "crystalCavern": "mine_crystal"}.get(item["subtype"],
                                                                                                       "mine_gold")
    return item["type"]


def build(base, layout, town, hero, name, description, templates=None):
    """The members of the layout's map file: the base map with its objects moved (and the guarded profile's)."""
    header = json.loads(base["header.json"])
    objects = json.loads(base["objects.json"])
    by_role = {}
    for item in objects:
        by_role.setdefault(role_of(item), []).append(item)
    out, counters = [], {}
    red_town = next(item for item in by_role["town"] if item["options"]["owner"] == "red")
    blue_town = next(item for item in by_role["town"] if item["options"]["owner"] == "blue")
    red_hero = next(item for item in by_role["hero"] if item["options"]["owner"] == "red")
    blue_hero = next(item for item in by_role["hero"] if item["options"]["owner"] == "blue")
    for role, visit, anchor, shape in layout.placed:
        base_role = role.removesuffix("_mirror")
        if base_role == "town":
            # Blue's town is red's counterpart; in the mirror-symmetric profiles it is also the one right of the middle.
            blue = role.endswith("_mirror")
            item = copy.deepcopy(blue_town if blue else red_town)
            hero_source = blue_hero if blue else red_hero
            hero_item = copy.deepcopy(hero_source)
            hero_shape = Shape(hero_item["template"])
            _, _, hero_anchor = hero_shape.place(visit)
            hero_item["x"], hero_item["y"] = hero_anchor
            color = item["options"]["owner"]
            header["players"][color]["mainTown"].update(x=visit[0], y=visit[1], l=0)
            item["x"], item["y"] = anchor
            out.append(item)
            out.append(hero_item)
            continue
        index = counters.get(base_role, 0)
        counters[base_role] = index + 1
        if base_role in ECONOMY_MINES:
            item = economy_item(templates, base_role, f"{base_role}_{index}", anchor)
            out.append(item)
            continue
        if base_role == "pile":
            pile = layout.piles[index // 2]  # a pile and its mirror share the kind and the amount
            if index % 2 == 0:
                amount_generator = random.Random(f"{name}:{index // 2}")
                layout_amount = economy_item(templates, "pile", "", anchor, amount_generator, pile)["options"]["amount"]
                layout.pile_amounts = getattr(layout, "pile_amounts", {}) | {index // 2: layout_amount}
            item = economy_item(templates, "pile", f"{base_role}_{index}", anchor, random.Random(0), pile)
            item["options"]["amount"] = layout.pile_amounts[index // 2]
            out.append(item)
            continue
        if base_role == "treasure_guard":
            tiers = getattr(layout, "treasure_tiers", None)
            creature = TIERS[tiers[(index // 2) % len(tiers)]] if tiers else TREASURE_GUARD
            item = monster_item(templates, creature, f"{base_role}_{index}", anchor)
        else:
            item = copy.deepcopy(by_role["resource" if base_role == "treasure" else base_role][0])
            if base_role == "treasure":
                item["options"]["amount"] = TREASURE_GOLD
            item["instanceName"] = f"{base_role}_{index}"
            item["x"], item["y"] = anchor
            item["l"] = 0
        out.append(item)
    for role, _, item in layout.extra:
        index = counters.get(role, 0)
        counters[role] = index + 1
        out.append(dict(item, instanceName=f"{role}_{index}"))
    header["name"] = name
    header["description"] = description
    members = dict(base)
    members["header.json"] = json.dumps(header, separators=(",", ":")).encode()
    members["objects.json"] = json.dumps(out, separators=(",", ":")).encode()
    return members


def entrances(members):
    """(role, owner, visitable tile) of every visitable object of a map file; an obstacle has its anchor instead."""
    found = []
    for item in json.loads(members["objects.json"]):
        if "A" not in "".join(item["template"]["mask"]):
            found.append((role_of(item), None, (item["x"], item["y"])))
            continue
        dx, dy = Shape(item["template"]).anchor
        found.append((role_of(item), item.get("options", {}).get("owner"), (item["x"] - dx, item["y"] - dy)))
    return found


def check_mirror(members, width):
    """That every object's entrance (an obstacle's anchor) has its mirror among those of objects of the same kind,
    and a monster's mirror has the same creature and amount."""
    places, stacks = {}, {}
    for role, owner, visit in entrances(members):
        places.setdefault(role, set()).add(visit)
    for role, tiles in places.items():
        if {(width - 1 - x, y) for x, y in tiles} != tiles:
            raise ValueError(f"The {role} entrances are not mirror images: {sorted(tiles)}")
    for item in json.loads(members["objects.json"]):
        if item["type"] == "monster":
            dx, dy = Shape(item["template"]).anchor
            stacks[(item["x"] - dx, item["y"] - dy)] = (item["subtype"], item["options"]["amount"])
    for (x, y), stack in stacks.items():
        if stacks.get((width - 1 - x, y)) != stack:
            raise ValueError(f"The monster at {(x, y)} has no mirror of the same strength")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=32)
    parser.add_argument("--held-out", type=int, default=12)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rehearsal", type=float, default=0.2, help="share of training games on the base map")
    parser.add_argument("--prefix", default="layout")
    parser.add_argument("--profile", choices=("placements", "neutrals", "guarded", "economy", "directions"),
                        default="placements")
    parser.add_argument("--gap-tiers", default="weak,medium/medium,strong",
                        help="guarded profile: the tiers each of the two gaps draws from, e.g. weak/medium")
    parser.add_argument("--data-dir", type=Path, default=Path("~/Projects/Heroes-artifacts/game-data/Data").expanduser(),
                        help="the original game's Data folder, for the templates the guarded profile adds")
    arguments = parser.parse_args(argv)
    templates = None
    if arguments.profile in ("neutrals", "guarded", "economy"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from templates import Templates
        templates = Templates(arguments.data_dir)
    base = read_map(arguments.base)
    header = json.loads(base["header.json"])
    size = (header["mapLevels"]["surface"]["width"], header["mapLevels"]["surface"]["height"])
    objects = json.loads(base["objects.json"])
    generator = random.Random(arguments.seed)
    out = arguments.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    sets = {"train": [], "held-out": []}
    seen = set()
    for kind, count in (("train", arguments.train), ("held-out", arguments.held_out)):
        while len(sets[kind]) < count:
            gap_tiers = tuple(tuple(part.split(",")) for part in arguments.gap_tiers.split("/"))
            if arguments.profile == "directions":
                drawn = draw_directions(objects, size, generator, FAMILIES[len(sets[kind]) % len(FAMILIES)])
            elif templates is not None:
                drawn = draw_guarded(objects, size, generator, templates, walls=arguments.profile == "guarded",
                                     gap_tiers=gap_tiers, economy=arguments.profile == "economy")
            else:
                drawn = draw(objects, size, generator)
            if drawn is None:
                raise SystemExit("No layout found: loosen the placement rules")
            layout, town, hero = drawn
            key = tuple(sorted((role.removesuffix("_mirror"), visit) for role, visit, _, _ in layout.placed)) + tuple(
                getattr(layout, "gaps", ()))
            if key in seen:
                continue
            seen.add(key)
            index = len(sets[kind])
            name = f"{arguments.prefix}-{kind}-{index:02d}"
            town_visit = next(visit for role, visit, _, _ in layout.placed if role == "town")
            other_visit = next(visit for role, visit, _, _ in layout.placed if role == "town_mirror")
            if arguments.profile == "directions":
                dx, dy = layout.shift
                moved = (f"mirrored left to right and shifted {dy:+d} rows" if dx is None
                         else f"shifted {dx:+d} columns and {dy:+d} rows")
                members = build(base, layout, town, hero, f"{header['name']} ({name})",
                                f"{header['description']} Objects moved (layout {name}, {layout.family}): red's town "
                                f"entrance at {town_visit}, blue's at {other_visit}; blue's objects are red's {moved}. "
                                "No neutral stacks.")
                check_counterparts(members, layout)
                path = out / kind / f"{name}.vmap"
                write_map(path, members)
                sets[kind].append({"name": name, "file": f"{kind}/{name}.vmap", "level": 1, "family": layout.family,
                                   "town_entrance_red": list(town_visit), "town_entrance_blue": list(other_visit),
                                   "shift": [dx, dy], "enemy_offset_seen": views(town_visit, other_visit, size[0]),
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
                continue
            if arguments.profile == "guarded":
                guarded = (f" Walls of rocks at x {min(item['x'] for role, _, item in layout.extra if role == 'rock')} "
                           f"and {max(item['x'] for role, _, item in layout.extra if role == 'rock')}, open at rows "
                           "and held by " + ", ".join(f"{row}: {tier}" for row, tier in layout.gaps) + ".")
            elif arguments.profile == "economy":
                guarded = (" Two 1,000-gold piles per side, watched by "
                           + " and ".join(TIERS[tier][0] + "s" for tier in layout.treasure_tiers)
                           + "; an unguarded ore pit and crystal cavern and piles of " + " and ".join(layout.piles)
                           + " per side.")
            elif arguments.profile == "neutrals":
                guarded = (" Two 1,000-gold piles per side, watched by "
                           + " and ".join(TIERS[tier][0] + "s" for tier in layout.treasure_tiers) + ".")
            else:
                guarded = ""
            members = build(base, layout, town, hero, f"{header['name']} ({name})",
                            f"{header['description']} Objects moved to mirror-symmetric places (layout {name}); "
                            f"red's town entrance at {town_visit}.{guarded}", templates)
            check_mirror(members, size[0])
            path = out / kind / f"{name}.vmap"
            write_map(path, members)
            sets[kind].append({"name": name, "file": f"{kind}/{name}.vmap", "level": 1,
                               "town_entrance_red": list(town_visit), "gaps": getattr(layout, "gaps", None),
                               "treasure_guards": getattr(layout, "treasure_tiers", None),
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    for kind, entries in sets.items():
        (out / kind / "manifest.json").write_text(json.dumps(
            {"base": str(arguments.base.resolve()), "seed": arguments.seed, "held_out": kind == "held-out",
             "starts": [dict(entry, file=Path(entry["file"]).name) for entry in entries]}, indent=1) + "\n")
    share = (1 - arguments.rehearsal) / len(sets["train"])
    train = [{"name": entry["name"], "file": str(out / entry["file"]), "weight": round(share, 6)} for entry in sets["train"]]
    if arguments.rehearsal > 0:
        train.append({"name": "ordinary", "file": None, "weight": arguments.rehearsal})
    (out / "train-mix.json").write_text(json.dumps({"schema": "heroes-start-mix-v1", "starts": train}, indent=1) + "\n")
    held = [{"name": entry["name"], "file": str(out / entry["file"]), "weight": 1.0} for entry in sets["held-out"]]
    (out / "held-out-mix.json").write_text(json.dumps({"schema": "heroes-start-mix-v1", "held_out": True,
                                                        "starts": held}, indent=1) + "\n")
    print(json.dumps({kind: [(entry["name"], entry["town_entrance_red"]) for entry in entries]
                      for kind, entries in sets.items()}, indent=None))


if __name__ == "__main__":
    main()
