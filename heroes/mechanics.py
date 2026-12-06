"""What a seat met and did on the adventure map in one game, for evaluation reports and training logs.

A seat's event log (``protocol.Producer.event_log``, ``event_log`` in ``model/native.cpp``) lists its visible events
and its construct, recruit and hire actions with their game days; an action comes with the town panel of the
decision it answered, which names what its selection refers to. ``tally`` turns the log into counts a JSON line can
hold: the objects the seat's heroes visited, the battles they fought, the enemy towns they took and on which day,
what it built and recruited, and its level-ups and dialogs. None of it is a reward or an observation; it describes a
finished game.
"""
from __future__ import annotations

from collections import Counter

# VCMI map object type ids (MapObjectID; the original game's object numbers) the reports name.
NAMES = {
    5: "artifact", 6: "pandoras_box", 12: "campfire", 16: "creature_bank", 17: "dwelling", 33: "garrison",
    34: "hero", 39: "lean_to", 53: "mine", 54: "monster", 55: "mystical_garden", 61: "star_axis", 79: "resource",
    91: "sign", 95: "tavern", 98: "town", 100: "learning_stone", 101: "treasure_chest", 109: "water_wheel",
    112: "windmill", 113: "witch_hut",
}
HERO, MINE, MONSTER, RESOURCE, TOWN, TREASURE_CHEST = 34, 53, 54, 79, 98, 101
LOGGED_ACTIONS = frozenset({"construct", "recruit", "hire_hero"})
# Army actions whose engine results are kept (``protocol.Producer.army_log``), so that ``army_tally`` counts what was
# actually recruited and moved, not what was asked for.
ARMY_ACTIONS = frozenset({"recruit", "split_stack", "merge_stacks", "swap_stacks"})
HERO_ROLES = frozenset({"garrison_hero", "visiting_hero", "hero"})


def name(kind):
    return NAMES.get(kind, f"object_{kind}")


def _building(action, panel):
    """The name text id of the building a construct action chose, from the panel it was chosen in."""
    if panel is not None:
        detail = getattr(panel, "building", None)
        if detail is not None and detail.ref == action.selection:
            return detail.name_text_id
        for choice in getattr(panel, "buildings", ()) or ():
            if choice.ref == action.selection:
                return choice.name_text_id
    return "unknown"


def _creature(panel):
    """The creature id a recruit action bought, from the recruitment panel it answered."""
    recruitment = getattr(panel, "recruitment", None) if panel is not None else None
    if recruitment is not None:
        for offer in recruitment.offers:
            if offer.ref == recruitment.selected_offer_ref:
                return offer.creature
    return None


def tally(log, enemy_town_seen=None, captures_seen=(), won_day=None):
    """The counts of one seat's game from its event log ``[(day, event or action, town panel)]``.

    A battle is credited to the object the seat's hero visited just before it on the same day (a guard, a town, an
    enemy hero), else to ``defended``: the seat was attacked. An enemy town is taken on a day when a visit to it was
    unopposed or its battle won, or when a town the seat had seen as an opponent's was first shown as its own
    (``captures_seen``). Beating the hero who stands in a town's gate takes the town without a visit to it, and a
    game can end on that; a seat that won the game (``won_day``) took its enemy's town by then, so
    ``enemy_town_taken_day`` is the first capture seen, else the day of the win.

    ``pickups`` lists ``[day, object kind, owner]`` for each neutral resource pile and treasure chest the seat's heroes
    visited and each mine they visited while no one or the opponent owned it, unless the seat then attacked in a
    battle credited to that visit and lost it (``heroes.gathering``).
    """
    visits, battles, built, recruited, events = Counter(), Counter(), Counter(), Counter(), Counter()
    captures, neutral_wins, neutral = [], [], []  # neutral: [day, creature id, result] of each battle with a stack
    pickups = []  # [day, object kind, owner] of each pile or chest picked up and each mine taken
    contested = None  # the index in ``pickups`` of the latest visit's pickup, while a battle for it can still be lost
    first = {}  # the first day of each kind of visit
    target = None  # (day, kind) of the latest visit no battle has used
    siege = None  # day of an unresolved visit to an opponent's town
    fighting = None  # what the battle in progress is credited to
    creature = None  # the creature id of the neutral stack it is fought against

    def close_siege():
        nonlocal siege
        if siege is not None:
            captures.append(siege)
            siege = None

    for entry in log:
        day, item = entry[0], entry[1]
        panel = entry[2] if len(entry) > 2 else None
        kind = item.kind
        if kind in LOGGED_ACTIONS:
            if kind == "construct":
                built[_building(item, panel)] += 1
            elif kind == "recruit":
                creature = _creature(panel)
                recruited[str(creature) if creature is not None else "unknown"] += item.count or 0
            else:
                events["hire_hero"] += 1
            continue
        if kind == "visit":
            if fighting is None:
                close_siege()
            label = f"{name(item.object_kind)}:{item.owner}"
            visits[label] += 1
            first.setdefault(label, day)
            target = (day, item.object_kind, item.owner, item.object_subtype)
            if item.object_kind == TOWN and item.owner == "opponent":
                siege = day
            contested = None
            if ((item.object_kind in (RESOURCE, TREASURE_CHEST) and item.owner == "neutral")
                    or (item.object_kind == MINE and item.owner in ("neutral", "opponent"))):
                pickups.append([day, item.object_kind, item.owner])
                contested = len(pickups) - 1
        elif kind == "battle_start":
            if target is not None and target[0] == day:
                fighting = f"{name(target[1])}:{target[2]}"
                creature = target[3] if target[1] == MONSTER else None
                if item.side != "attacker":  # attacked after a pickup: what was gathered stays gathered
                    contested = None
            else:
                fighting, creature, contested = "defended", None, None
            target = None
        elif kind == "battle_complete":
            result = "won" if item.won is True else "lost" if item.won is False else "unknown"
            if contested is not None and item.won is False:  # the guards of what was visited kept it
                del pickups[contested]
            contested = None
            battles[f"{fighting or 'unknown'}:{result}"] += 1
            if fighting == "monster:neutral":
                neutral.append([day, creature, result])
                if item.won is True:
                    neutral_wins.append(day)
            if siege is not None and fighting == "town:opponent":
                if item.won is True:
                    close_siege()
                else:
                    siege = None
            fighting = None
        else:
            events[kind] += 1
    if fighting is None:
        close_siege()
    captures = sorted(set(captures) | set(captures_seen))
    return {"visits": dict(sorted(visits.items())), "first_visit_day": dict(sorted(first.items())),
            "battles": dict(sorted(battles.items())), "enemy_town_captures": captures, "won_day": won_day,
            "enemy_town_taken_day": captures[0] if captures else won_day,
            "enemy_town_seen_day": enemy_town_seen, "neutral_battles_won_days": neutral_wins, "neutral_battles": neutral,
            "pickups": pickups, "built": dict(sorted(built.items())), "recruited": dict(sorted(recruited.items())),
            "events": dict(sorted(events.items()))}


def army_entry(day, action, observation):
    """What an army action asks to move, from the observation of the decision it answered, or None.

    ``moves`` are ``[creature, count, source row, destination row]`` with each row as ``[role, subject]``; a recruit has
    no source row. The entry gets the engine's ``accepted`` and ``status`` when its result arrives.
    """
    from .game.contract import army_slot
    window = getattr(observation, "window", None) if observation is not None else None
    if window is None or action.kind not in ARMY_ACTIONS:
        return None
    if action.kind == "recruit":
        panel = window.town_panel
        recruitment = getattr(panel, "recruitment", None) if panel is not None else None
        if recruitment is None:
            return None
        destination = [recruitment.destination.role, recruitment.destination.ref]
        moves = [[_creature(panel), action.count, None, destination]]
    else:
        armies = getattr(window, "armies", None) or ()
        source_army, source = army_slot(armies, action.selection)
        target_army, target = army_slot(armies, action.destination)
        if source is None or target is None:
            return None
        here, there = [source_army.role, source_army.subject], [target_army.role, target_army.subject]
        if action.kind == "split_stack":
            moves = [[source.creature, action.count, here, there]]
        elif action.kind == "merge_stacks":
            moves = [[source.creature, source.count, here, there]]
        else:  # a swap moves both stacks
            moves = [[source.creature, source.count, here, there]] + (
                [[target.creature, target.count, there, here]] if target.count else [])
    return {"day": day, "kind": action.kind, "moves": moves, "accepted": None, "status": None}


def army_tally(entries):
    """Counts of what a seat actually recruited and delivered to heroes, from its accepted army actions.

    ``recruited`` is creatures bought, by creature id; ``delivered_to_heroes`` creatures that came into a hero's army
    from another army, by a recruitment into a garrison hero or a stack moved into a hero's row; ``army_actions`` every
    army action by kind and outcome (accepted, rejected, or unresolved when the game ended first).
    """
    recruited, delivered, outcomes = Counter(), Counter(), Counter()
    for entry in entries:
        accepted = entry.get("accepted")
        outcomes[f"{entry['kind']}:{'accepted' if accepted else 'rejected' if accepted is False else 'unresolved'}"] += 1
        if not accepted:
            continue
        for creature, count, source, destination in entry["moves"]:
            if not count:  # the empty side of a swap moves nothing
                continue
            key = str(creature) if creature is not None else "unknown"
            if entry["kind"] == "recruit":
                recruited[key] += count
            if destination is not None and destination[0] in HERO_ROLES and (source is None or source[1] != destination[1]):
                delivered[key] += count
    return {"recruited_accepted": dict(sorted(recruited.items())),
            "delivered_to_heroes": dict(sorted(delivered.items())),
            "army_actions": dict(sorted(outcomes.items()))}
