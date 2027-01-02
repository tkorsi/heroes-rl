"""Canonical pre-choice inputs for the Ring strategic policy.

Only the player projection and independent public listings enter encode().
This module has no access to planner tasks, history, labels, weights or files.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from heroes.game import contract as game


SIDE = 108
BUILD, RECRUIT = 0, 1
TOWN, GARRISON = 0, 1
TAVERN, SHIPYARD, CAPITOL = 5, 6, 13  # BuildingID
MAX_INT = 2**31 - 1


class Unsupported(ValueError):
    """No safe representation. The caller must retain stock control."""


@dataclass(frozen=True)
class Boundary:
    game: str
    seat: int
    choice: int
    packet: int
    rules: str


@dataclass(frozen=True)
class Snapshot:
    boundary: Boundary
    observation: dict  # the full pre-choice PriorityView, never the recorder envelope


@dataclass(frozen=True)
class Listing:
    position: tuple[int, int, int]
    town_type: int  # public static definition, never an instance ID
    hall: tuple[game.BuildingChoice, ...]
    details: tuple[game.BuildingDetails, ...]
    # One public price/slider projection for each card, keyed by zero-based tier.
    recruitment: tuple[tuple[int, game.RecruitmentPanel], ...]


@dataclass(frozen=True)
class Economy:
    boundary: Boundary
    towns: tuple[Listing, ...]


@dataclass(frozen=True)
class Catalog:
    """Pinned public definitions. Only ordinary recruitable creatures belong here."""
    rules: str
    buildings: dict[str, tuple[int, tuple[int, ...]]]  # static text ID -> local ID, price
    creatures: dict[int, tuple[int, ...]]
    # Native hall slots without invalid entries. (static name, BUILD_NORMAL).
    hall_slots: dict[int, tuple[tuple[tuple[str, bool], ...], ...]]
    daily_build_limit: int


class Command(NamedTuple):
    kind: int
    town: int  # surface cell y * 108 + x
    tier: int  # -1 for construction
    definition: int
    destination: int  # -1 for construction, otherwise TOWN or GARRISON
    slot: int
    quantity: int


class Action(NamedTuple):
    kind: int
    town: int
    tier: int
    definition: int
    destination: int
    slot: int
    maximum: int  # all integer quantities 1..maximum, without truncation


@dataclass(frozen=True)
class Inputs:
    """Integer features only. No handles, instance IDs, absolute player or provenance."""
    day: int
    resources: tuple[int, ...]
    tiles: tuple[int, ...]
    objects: tuple
    heroes: tuple
    towns: tuple
    portraits: tuple | None
    buildings: tuple
    creatures: tuple
    actions: tuple[Action, ...]

    def decode(self, index, quantity):
        option = self.actions[_int(index, 0, len(self.actions) - 1)]
        return Command(*option[:-1], _int(quantity, 1, option.maximum))

    def locate(self, command):
        if type(command) is not Command or any(type(value) is not int for value in command):
            raise ValueError("Expected an exact public command")
        for i, option in enumerate(self.actions):
            if option[:-1] == command[:-1] and 1 <= command.quantity <= option.maximum:
                return i, command.quantity
        raise Unsupported("No exact action and quantity in this menu")

    def arrays(self):
        """One observation, contiguous integer tables, no fitting, padding or truncation."""
        import numpy as np

        def table(width, rows):
            return np.asarray(list(rows), dtype=np.int64).reshape(-1, width)

        # y, x, channels. Zero terrain is reserved for fog, as in the contextual model.
        terrain = np.asarray(self.tiles, dtype=np.int64).reshape(SIDE, SIDE)
        visible = terrain >= 0
        grid = np.stack((visible, (terrain >> 2) + 1, visible & ((terrain & 2) != 0),
                         visible & ((terrain & 1) != 0)), axis=2)
        armies = [(0, i, *stack) for i, h in enumerate(self.heroes) for stack in h[6]]
        armies.extend((1, i, *stack) for i, t in enumerate(self.towns) for stack in t[5])
        return {
            "kingdom": table(9, [(self.day, *self.resources, int(self.portraits is not None))]),
            "map": grid,
            "objects": table(2, self.objects),
            "heroes": table(5, (h[:5] for h in self.heroes)),
            "skills": table(3, ((i, *skill) for i, h in enumerate(self.heroes) for skill in h[5])),
            "armies": table(5, armies),
            "towns": table(5, ((t[0], t[1], t[3], t[4], t[7]) for t in self.towns)),
            "built": table(2, ((t[0], bid) for t in self.towns for bid in t[2])),
            "stock": table(3, ((t[0], j, d[0]) for t in self.towns for j, d in enumerate(t[6]))),
            "variants": table(4, ((t[0], j, k, creature) for t in self.towns for j, d in enumerate(t[6])
                                  for k, creature in enumerate(d[1]))),
            "portraits": table(2, enumerate(self.portraits or ())),
            "buildings": table(10, ((pos, bid, status, *price) for pos, bid, status, price in self.buildings)),
            "recruits": table(14, ((*row[:6], *row[6], row[7]) for row in self.creatures)),
            "actions": table(7, self.actions),
        }


def _int(n, low=0, high=MAX_INT):
    if type(n) is not int or not low <= n <= high:
        raise ValueError("Invalid public integer or index")
    return n


def _fields(row, required, optional=()):
    if type(row) is not dict or not set(required) <= row.keys() <= set(required).union(optional):
        raise ValueError("Missing or unexpected observation field")
    return row


def _array(values):
    if type(values) not in (list, tuple):
        raise ValueError("Expected a public array")
    return values


def _pos(xyz):
    if len(_array(xyz)) != 3 or _int(xyz[2]) != 0:
        raise ValueError("Expected a Ring surface position")
    return _int(xyz[1], 0, SIDE - 1) * SIDE + _int(xyz[0], 0, SIDE - 1)


def _money(values):
    if len(_array(values)) != 7:
        raise ValueError("Expected seven resources")
    return tuple(_int(v) for v in values)


def _world(obs):
    if tuple(_int(n) for n in _array(obs["size"])) != (SIDE, SIDE, 1):
        raise Unsupported("Only Ring L surface is supported")
    runs = _array(obs["tiles"])
    if len(runs) % 2:
        raise ValueError("Incomplete tile run")
    tiles = []
    for i in range(0, len(runs), 2):
        length = _int(runs[i], 1, SIDE * SIDE - len(tiles))
        # -1 is fog. Other cells are terrain * 4 + 2 * blocked + visitable.
        tiles.extend([_int(runs[i + 1], -1, 1023)] * length)
    if len(tiles) != SIDE * SIDE:
        raise ValueError("Incomplete fog mask")
    objects = []
    for obj in _array(obs["objects"]):
        _fields(obj, ("position", "type"))
        pos = _pos(obj["position"])
        if tiles[pos] == -1:
            raise ValueError("Object in hidden cell")
        objects.append((pos, _int(obj["type"])))
    return tuple(tiles), tuple(sorted(objects))


def _army(items):
    slots = {}
    for item in _array(items):
        _fields(item, ("slot", "creature", "count"))
        stack = game.Stack(item["slot"], item["creature"], _int(item["count"], 1))
        if stack.slot in slots:
            raise ValueError("Duplicate army slot")
        slots[stack.slot] = (stack.creature, stack.count)
    return tuple((i, *slots[i]) for i in sorted(slots))


def _heroes(obs, tiles):
    roster = []
    for hero in _array(obs["heroes"]):
        _fields(hero, ("position", "portrait", "movement", "mana", "level", "secondary_skills", "army"))
        pos = _pos(hero["position"])
        if tiles[pos] == -1:
            raise ValueError("Own hero outside visible map")
        skills = []
        for skill in _array(hero["secondary_skills"]):
            _fields(skill, ("skill", "level"))
            skills.append((_int(skill["skill"]), _int(skill["level"], 1)))
        if len({s for s, _ in skills}) != len(skills):
            raise ValueError("Repeated hero skill")
        roster.append((pos, _int(hero["portrait"]), _int(hero["movement"]), _int(hero["mana"]),
                       _int(hero["level"], 1), tuple(sorted(skills)), _army(hero["army"])))
    if len(set(roster)) != len(roster):
        raise Unsupported("Ambiguous own hero identity")
    ordered = tuple(sorted(roster))
    indices = {hero: index for index, hero in enumerate(ordered)}
    return ordered, tuple(indices[hero] for hero in roster)


def _town(raw, tiles, indices, residents):
    _fields(raw, ("position", "built_today", "buildings", "visitor", "garrison",
                  "garrison_army", "army", "dwellings"))
    pos = _pos(raw["position"])
    if tiles[pos] == -1:
        raise ValueError("Own town outside visible map")

    def occupant(index):
        if _int(index, -1, len(indices) - 1) == -1:
            return -1
        if index in residents:
            raise ValueError("Hero assigned to two town roles")
        residents.add(index)
        return indices[index]

    garrison, visitor = occupant(raw["garrison"]), occupant(raw["visitor"])
    if raw["garrison_army"] is not (garrison != -1):
        raise ValueError("Inconsistent upper army")
    built = tuple(sorted(_int(n) for n in _array(raw["buildings"])))
    if len(set(built)) != len(built):
        raise ValueError("Repeated structure")
    tiers = []
    for tier in _array(raw["dwellings"]):
        _fields(tier, ("available", "types"))
        types = tuple(_int(c) for c in _array(tier["types"]))
        if len(set(types)) != len(types) or (not types and tier["available"]):
            raise ValueError("Inconsistent dwelling variants")
        tiers.append((_int(tier["available"]), types))
    return (pos, _int(raw["built_today"]), built, garrison, visitor, _army(raw["army"]), tuple(tiers))


def _displayed(town_type, built, catalog):
    """Mirror displayedHallBuildings using the public town type and built structures."""
    if _int(town_type) not in catalog.hall_slots:
        raise Unsupported("Unknown public town type")
    result = []
    for slot in catalog.hall_slots[town_type]:
        displayed = None
        for name, normal in slot:
            if type(normal) is not bool or name not in catalog.buildings:
                raise Unsupported("Incomplete hall catalog")
            bid, _ = catalog.buildings[name]
            if _int(bid) in built:
                displayed = name
            elif normal:
                displayed = name
                break
        if displayed is not None:
            if displayed in result:
                raise Unsupported("Ambiguous hall slots")
            result.append(displayed)
    return tuple(result)


def _satisfied(requirement, local_ids, built):
    """Evaluate all displayed branches, including those after a decisive child."""
    if requirement.op == "building":
        if requirement.name_text_id not in local_ids:
            raise Unsupported("Unresolved prerequisite for this town type")
        return local_ids[requirement.name_text_id] in built
    values = [_satisfied(child, local_ids, built) for child in requirement.children]
    if requirement.op == "all":
        return all(values)
    if requirement.op == "any":
        return any(values)
    if requirement.op == "none":
        return not any(values)
    raise Unsupported("Unknown prerequisite expression")


def _hall(listing, town, catalog, resources, owns_capitol, buildings, actions):
    pos, today, built = town[:3]
    at_limit = today >= _int(catalog.daily_build_limit)
    if type(listing.hall) is not tuple or type(listing.details) is not tuple:
        raise Unsupported("Missing independent hall listing")
    hall = {}
    for card in listing.hall:
        if type(card) is not game.BuildingChoice or card.ref in hall:
            raise ValueError("Invalid or repeated hall card")
        hall[card.ref] = card
    if {card.name_text_id for card in hall.values()} != set(_displayed(listing.town_type, built, catalog)):
        raise Unsupported("Hall census differs from public town definition")
    local_ids = {name: _int(catalog.buildings[name][0])
                 for slot in catalog.hall_slots[listing.town_type] for name, _ in slot
                 if name in catalog.buildings}
    seen = set()
    for detail in listing.details:
        if type(detail) is not game.BuildingDetails:
            raise ValueError("Malformed building detail")
        card = hall.pop(detail.ref, None)
        if not card or (detail.name_text_id, detail.status) != (card.name_text_id, card.status):
            raise ValueError("Unmatched building detail")
        if card.name_text_id not in catalog.buildings:
            raise Unsupported("Unknown building")
        bid, price = catalog.buildings[card.name_text_id]
        if _int(bid) in seen or _money(price) != detail.cost:
            raise ValueError("Duplicate definition or stale building price")
        seen.add(bid)
        if (bid in built) != (card.status == "already_present"):
            raise ValueError("Inconsistent built structure")
        # The pinned canBuildStructure checks map prohibitions before the
        # kingdom-wide Capitol limit, then shipyard water and prerequisites.
        if card.status not in ("already_present", "forbidden"):
            if (card.status == "have_capital") != (bid == CAPITOL and owns_capitol):
                raise ValueError("Inconsistent Capitol availability")
            if card.status == "no_water" and bid != SHIPYARD:
                raise ValueError("Water restriction on a non-shipyard")
            if card.status in ("missing_base", "add_mages_guild"):
                raise Unsupported("Status unavailable from the pinned town callback")
            if card.status == "prerequires" and _satisfied(detail.requirements, local_ids, built):
                raise ValueError("Displayed prerequisites already met")
        # canBuildStructure checks prerequisites before the daily cap, then resources.
        if card.status in ("allowed", "cant_build_today", "no_resources"):
            affordable = all(cost <= have for cost, have in zip(detail.cost, resources))
            expected = "cant_build_today" if at_limit else ("allowed" if affordable else "no_resources")
            if card.status != expected:
                raise ValueError("Stale construction availability")
        # The town type disambiguates faction-specific local IDs. No raw strings are encoded.
        buildings.append((pos, bid, game.BUILDING_STATUSES.index(card.status), detail.cost))
        if card.status == "allowed":
            actions.append(Action(BUILD, pos, -1, bid, -1, -1, 1))
    if hall:
        raise Unsupported("Missing building detail")


def _slot(army, creature, maximum):
    for slot, kind, count in army:
        if kind == creature:
            if count + maximum > MAX_INT:
                raise Unsupported("Unrepresentable stack quantity")
            return slot
    occupied = {slot for slot, _, _ in army}
    for slot in range(7):
        if slot not in occupied:
            return slot
    if maximum and len({kind for _, kind, _ in army}) < 7:
        raise Unsupported("Recruitment may require a separate merge")
    return -1


def _recruits(listing, town, heroes, catalog, resources, creatures, actions):
    pos, _, _, garrison, _, army, tiers = town
    role = GARRISON if garrison >= 0 else TOWN
    upper = heroes[garrison][-1] if role == GARRISON else army
    expected = {(i, c) for i, (_, types) in enumerate(tiers) for c in types}
    if type(listing.recruitment) is not tuple:
        raise Unsupported("Missing independent recruitment listing")
    destination, controls, variants = None, {}, {}
    for entry in listing.recruitment:
        if type(entry) is not tuple or len(entry) != 2 or type(entry[1]) is not game.RecruitmentPanel:
            raise ValueError("Invalid recruitment listing")
        level, panel = entry
        stock, types = tiers[_int(level, 0, len(tiers) - 1)]
        if (panel.stock != stock or tuple(o.creature for o in panel.offers) != types[::-1]
                or panel.destination.role != ("garrison_hero" if role == GARRISON else "town_garrison")):
            raise ValueError("Mismatched dwelling or destination")
        if destination is not None and panel.destination != destination:
            raise ValueError("Changed upper army")
        destination = panel.destination
        if (controls.setdefault(panel.control_ref, level) != level
                or variants.setdefault(level, (panel.control_ref, panel.offers)) != (panel.control_ref, panel.offers)):
            raise ValueError("Inconsistent recruitment controls")
        creature = next(card.creature for card in panel.offers if card.ref == panel.selected_offer_ref)
        if (level, creature) not in expected:
            raise ValueError("Duplicate or unknown price card")
        expected.remove((level, creature))
        if creature not in catalog.creatures:
            raise Unsupported("Unknown or special creature")
        cost = _money(catalog.creatures[creature])
        maximum = min(stock, MAX_INT - 2, *(r // c for r, c in zip(resources, cost) if c))
        if panel.unit_cost != cost or panel.slider_max != maximum:
            raise ValueError("Stale unit price or slider")
        slot = _slot(upper, creature, maximum)
        creatures.append((pos, level, creature, role, slot, stock, cost, maximum))
        if slot >= 0 and maximum:
            actions.append(Action(RECRUIT, pos, level, creature, role, slot, maximum))
    if expected:
        raise Unsupported("Missing recruitment prices")


def validate_boundary(boundary):
    if (type(boundary) is not Boundary or type(boundary.game) is not str or not boundary.game
            or type(boundary.rules) is not str or not boundary.rules):
        raise ValueError("Missing snapshot identity")
    _int(boundary.seat, 0, 7)
    _int(boundary.choice)
    _int(boundary.packet, 0, 2**63 - 1)


def encode(snapshot: Snapshot, economy: Economy, catalog: Catalog) -> Inputs:
    """Build a fresh, immutable public input. Also the inference entry point."""
    if type(snapshot) is not Snapshot or type(economy) is not Economy or type(catalog) is not Catalog:
        raise Unsupported("Expected a snapshot, independent economy and public catalog")
    validate_boundary(snapshot.boundary)
    validate_boundary(economy.boundary)
    if snapshot.boundary != economy.boundary or snapshot.boundary.rules != catalog.rules:
        raise ValueError("Stale or foreign economic snapshot")
    # Dict lookups otherwise treat True, 1 and 1.0 as the same definition.
    for definitions in (catalog.hall_slots, catalog.creatures):
        if type(definitions) is not dict:
            raise Unsupported("Missing public definitions")
        for key in definitions:
            _int(key)
    obs = _fields(snapshot.observation, ("day", "resources", "heroes", "towns", "size", "tiles", "objects"),
                  ("offer_portraits",))
    day = _int(obs["day"], 1)
    resources = _money(obs["resources"])
    tiles, objects = _world(obs)
    heroes, indices = _heroes(obs, tiles)
    residents = set()
    towns = tuple(sorted(_town(t, tiles, indices, residents) for t in _array(obs["towns"])))
    if len({t[0] for t in towns}) != len(towns):
        raise ValueError("Ambiguous town position")
    for town in towns:
        if any(i != -1 and heroes[i][0] != town[0] for i in town[3:5]):
            raise Unsupported("Cannot bind a resident to this town position")
    if any(TAVERN in town[2] for town in towns) != ("offer_portraits" in obs):
        raise ValueError("Inconsistent public tavern pool")
    portraits = None
    if "offer_portraits" in obs:
        portraits = tuple(_int(p) for p in _array(obs["offer_portraits"]))
        if len(portraits) > 2:
            raise Unsupported("Unexpected tavern pool")

    listings = {}
    if type(economy.towns) is not tuple:
        raise Unsupported("Missing economic census")
    for listing in economy.towns:
        if type(listing) is not Listing or _pos(listing.position) in listings:
            raise ValueError("Malformed or repeated town listing")
        listings[_pos(listing.position)] = listing
    if set(listings) != {town[0] for town in towns}:
        raise Unsupported("Economic census differs from own towns")
    buildings, creatures, actions = [], [], []
    owns_capitol = any(CAPITOL in town[2] for town in towns)
    for town in towns:
        listing = listings[town[0]]
        _hall(listing, town, catalog, resources, owns_capitol, buildings, actions)
        _recruits(listing, town, heroes, catalog, resources, creatures, actions)
    if not actions:
        raise Unsupported("No supported public economic action")
    typed_towns = tuple((*t, listings[t[0]].town_type) for t in towns)
    return Inputs(day, resources, tiles, objects, heroes, typed_towns, portraits, tuple(sorted(buildings)),
                  tuple(sorted(creatures)), tuple(sorted(actions)))
