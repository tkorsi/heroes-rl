"""How a frozen policy fares against VCMI's Nullkiller AI at Pawn difficulty. No PPO.

    python tools/experiments/nullkiller.py --policy NAME=PATH [--policy NAME=PATH ...] --maps DIR_OR_MAP [...]
        --seed 7 --out DIR [--seat-relative] [--turned NAME ...] [--trace [--battles [--day-lines]]]
        [--temperature [NAME=]T ...] [--max-days 365] [--workers 16]

The project's goal is to beat Nullkiller at Pawn difficulty in a one-against-one game on a Small (36x36) map with
automatic tactical combat. Here the policy plays one seat and the engine's built-in Nullkiller the other
(``heroes.engine.env``, ``reset(players=(seat,))``; engine patches 0023 and 0029). The engine accepts that only at
difficulty 0 (Pawn) with cheats disabled, so Nullkiller plays in the normal fog of war; every battle, on either
side, is fought by BattleAI. Both seats are AI seats to the engine and start with its AI resources for Pawn.

Every map is played twice per policy, the policy on red and then on blue, with the same engine seed and policy
sampling seed in both games of a map and for every policy. Nullkiller draws on randomness beyond the engine seed,
so a game is not reproducible from its seeds alone. A game ends naturally (one side has won), at the day limit or
the policy's decision limit (a cutoff), or fails (an engine or protocol error, a silent engine).

``--maps`` takes map files or folders of them (every ``*.vmap`` in a folder, in name order). ``plan.json`` gets the
jobs and the identities of the engine (Nullkiller's and BattleAI's libraries, the difficulty and AI settings), the
checkpoints and the maps. ``games.jsonl`` gets a row per game: the result (win, loss, cutoff or failed), the day,
the policy's decisions, when it first saw one of Nullkiller's towns, and what it met and did on the map
(``heroes.mechanics``). It also gets every change of a town's owner the policy saw (``town_changes``: day, town, its
gate as the policy is shown it, owner before and after, from the policy's side). A map from
``tools/experiments/rmg.py`` names each player's town gate in its record (the ``.json`` beside it), so a town the
policy took from Nullkiller is told apart as Nullkiller's starting town (``enemy_home_taken_days``), the policy's
own starting town taken back (``own_home_retaken_days``) or another town (``other_town_taken_days``); a win, which
leaves Nullkiller with no town, counts as taking its starting town on the day of the win when no view showed it
earlier. Each row also gets how Nullkiller's turns went (``opponent_turns``, from the engine log, see
``heroes.actor.opponent_turns``): its turns, the turns it began before the previous one had ended, the requests the
server refused as out of turn, and the repeated ends of turn that engine patch 0036 left out. ``summary.json`` gets,
per policy, the wins, losses, cutoffs by reason and failures (also by side), the games in which it took Nullkiller's
starting town and the other kinds of capture, the sums of Nullkiller's turn counts, and with more than one policy,
the per-game comparison of each pair. A failed game's engine logs are kept in ``failed-games``.

``--turned NAME`` is a diagnostic of the direction the policy explores in. The named policy's seat is shown each map
through the symmetry of its grid that puts Nullkiller's starting town to the right of its own (``turn_toward``,
engine variable ``EXPLORER_RL_VIEW_<player>``): its usual view when that already does, else a turn that swaps the
axes. The turn is chosen from the map record's town gates, which the policy itself does not know, so a turned
policy's results measure a policy given that knowledge, not the policy. Each row names the view its seat was shown
(``view``: "" none, "x" the seat-relative mirror, or another code of ``heroes.engine.process.VIEW_CODES``) and, for a
turned policy, whether the turn differed from the usual view (``turned``).

``--trace`` (off by default) also writes ``traces.jsonl``, one line per game, joined to ``games.jsonl`` by ``number``:
where the seat's heroes went and its visits, battles and lost heroes, each with the frame's sequence number and day so
that one day's moves, battles and losses keep their order (``Trace``). It reads only the frames the seat already
receives: the engine, what the policy is shown, its rewards and the rows of ``games.jsonl`` are the same with or
without it. ``route_cleared_seq`` and ``post_clearance_case`` read a trace afterwards: when the route between the towns
was cleared, and whether the seat's heroes then never advanced, were intercepted on the way, reached Nullkiller's start
and did not attack, took another path, or left the question unresolved.

``--battles`` (with ``--trace``, off by default) also has the engine record every battle of the seat
(``heroes.engine.process.Engine.battle_record``, engine variable ``EXPLORER_RL_BATTLE_RECORD``) and adds the record to
the game's trace line (``battles``, and ``battles_unreadable``: lines cut off when the engine was stopped). Each battle
has a "start" line, with both sides' stacks, heroes and strength figures and both players' whole armies, and an "end"
line with the result and the losses. The record is read from the engine's own state through the fog of war, so it is
never shown to the policy: its game, the rows of ``games.jsonl`` and the rest of the trace are the same without it. It
needs an engine whose ExplorerRL plugin can record battles. ``join_battles`` joins the record to the trace's battle
events by order, ``battle_of_loss`` names the battle that cost a hero, and ``strength_case`` and ``fatal_battles``
read the strengths at the battles that ended an advance after the route's clearance
(``tools/experiments/battle_report.py``). The same record has a "day" line at the start of days 7, 14 and 28 with both
players' whole armies (``PARITY_DAYS``); ``parity_outcome`` reads where a game stood then, keeping a game that had
already ended, by its result, apart from a measurement that is missing. ``--day-lines`` asks for that line at the
start of every day (``tools/experiments/day_curve.py`` reads them).

``--temperature [NAME=]T`` is a diagnostic of how a policy is played, not of what it has learned. Training samples
every choice of an action (its kind, its target, a quantity) from the policy's probabilities; here the named policy
(every policy, without a name) draws each choice with probability proportional to ``p ** (1 / T)`` instead
(``heroes.model.policy.tempered``): below 1 a choice leans toward what the policy holds most likely, and 0 always
takes it. The checkpoint and what it is shown are unchanged. One checkpoint given twice under two names is played at
two temperatures on the same maps with the same seeds. The plan and the summary name the temperatures.
"""
from __future__ import annotations

import argparse
import collections
from dataclasses import replace
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

RESULTS = ("win", "cutoff", "loss")  # best first; a failed game is not ordered
# The files that make the opponent and its rules, relative to the runtime's bin folder.
OPPONENT_FILES = ("vcmiclient", "libvcmi.dylib", "AI/libNullkiller.dylib", "AI/libBattleAI.dylib",
                  "AI/libExplorerRL.dylib", "config/difficulty.json", "config/ai/nkai/nkai-settings.json")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def result_of(row):
    """win, loss, cutoff or failed, from the policy's side of a finished game row."""
    if row.get("status") == "completed" and row.get("outcomes"):
        return "win" if row["outcomes"][0 if row["focal"] == "red" else 1] == "win" else "loss"
    if row.get("status") == "truncated":
        return "cutoff"
    return "failed"


TOWN = 98  # VCMI's map object type of a town


class Towns:
    """Every change of a town's owner the policy saw, by the town's handle, and where its towns stand."""

    def __init__(self, gates=None):
        self.gates = gates  # {"own": [x, y], "enemy": [x, y]}: the starting towns' gates as the policy is shown them
        self.owners = {}  # town handle -> owner last shown ("self", "opponent" or "neutral")
        self.changes = []  # [day, handle, [x, y], owner before, owner after]
        self.scanned = None  # the objects scanned last: views of an unchanged map share them

    def see(self, frame):
        objects = frame.observation.objects if frame.observation is not None else None
        if objects is None or objects is self.scanned:
            return
        self.scanned = objects
        for item in objects:
            if item.kind == TOWN:
                before = self.owners.get(item.handle)
                if before is not None and before != item.owner:
                    self.changes.append([frame.day, item.handle, list(item.position[:2]), before, item.owner])
                self.owners[item.handle] = item.owner

    def taken(self, won_day=None):
        """The days the policy took a town from Nullkiller: its starting town, the policy's own, any other."""
        kinds = {"enemy_home_taken_days": [], "own_home_retaken_days": [], "other_town_taken_days": []}
        for day, _, place, before, after in self.changes:
            if before == "opponent" and after == "self":
                kind = ("enemy_home_taken_days" if self.gates and place == self.gates["enemy"] else
                        "own_home_retaken_days" if self.gates and place == self.gates["own"] else "other_town_taken_days")
                kinds[kind].append(day)
        if self.gates and won_day is not None and not kinds["enemy_home_taken_days"]:
            kinds["enemy_home_taken_days"].append(won_day)  # a win leaves Nullkiller no town
        return kinds


HERO, MONSTER = 34, 54  # VCMI's map object types of a hero and a neutral stack
TRACED = ("visit", "battle_start", "battle_complete", "hero_lost")


class Trace:
    """With ``--trace``: where the seat's heroes went and what happened to them, in the order the seat was shown it.

    Every entry starts with the frame's sequence number and day. ``moves`` are [seq, day, hero, x, y] whenever one of
    the seat's heroes is shown on another tile than before (its first sight included); ``seen`` the same for Nullkiller's
    heroes in view. ``events`` are [seq, day, kind, subject, side, won, object kind, owner, object subtype, x, y, seen]
    for visits, battles and lost heroes, with the last position the seat was shown of the subject and the sequence
    number of that sight: the visited object for a visit (the engine names the object, not the hero), the hero for a
    loss, nothing for a battle. ``end`` is [seq, day, [[hero, x, y, seen], ...]] with the heroes the seat still had.
    Positions are in the seat's shown frame, like ``gates_shown``.
    """

    def __init__(self, gates):
        self.gates = gates
        self.moves, self.seen, self.events = [], [], []
        self.heroes = {}  # the seat's hero -> [x, y, seq] of its last sight
        self.places = {}  # any other object -> [x, y, seq] of its last sight
        self.present = []  # the seat's heroes in its latest observation
        self.scanned = None  # the objects scanned last: views of an unchanged map share them
        self.last = [None, None]  # seq and day of the latest frame

    def see(self, frame):
        self.last = [frame.seq, frame.day]
        observation = frame.observation
        if observation is not None:
            self.present = []
            for hero in observation.heroes:
                x, y = hero.position[:2]
                if self.heroes.get(hero.handle, [None, None])[:2] != [x, y]:
                    self.moves.append([frame.seq, frame.day, hero.handle, x, y])
                self.heroes[hero.handle] = [x, y, frame.seq]
                self.present.append(hero.handle)
            objects = observation.objects
            if objects is not None and objects is not self.scanned:
                self.scanned = objects
                for item in objects:
                    x, y = item.position[:2]
                    if item.kind == HERO and item.owner == "opponent" and self.places.get(item.handle, [None, None])[:2] != [x, y]:
                        self.seen.append([frame.seq, frame.day, item.handle, x, y])
                    self.places[item.handle] = [x, y, frame.seq]
        event = frame.event
        if event is not None and event.kind in TRACED:
            where = self.heroes.get(event.subject) if event.kind == "hero_lost" else self.places.get(event.subject)
            self.events.append([frame.seq, frame.day, event.kind, event.subject, event.side, event.won, event.object_kind,
                                event.owner, event.object_subtype, *(where or (None, None, None))])

    def data(self):
        return {"gates": self.gates, "moves": self.moves, "seen": self.seen, "events": self.events,
                "end": [*self.last, [[hero, *self.heroes[hero]] for hero in self.present]]}


def _battle_after(events, index):
    """The battle the event at ``index`` starts: (side, won) when the next traced event, other than a lost hero, is a
    battle_start on the same day, ``won`` from the battle_complete that follows it (None while it is not known), else
    None. A battle event names no hero, so only a battle that begins right after a visit is that visit's."""
    rest = (e for e in events[index + 1:] if e[2] != "hero_lost")  # another hero's loss can be recorded in between
    start = next(rest, None)
    if start is None or start[2] != "battle_start" or start[1] != events[index][1]:
        return None
    complete = next(rest, None)
    return start[4], complete[5] if complete is not None and complete[2] == "battle_complete" else None


def route_cleared_seq(trace, route):
    """The sequence number of the frame whose battle beat the last of the route's guards in a trace (``route``: their
    creature ids, one per stack), None if the route was not cleared, -1 for a route without guards. A guard counts as
    beaten only by a battle the seat started right after visiting it and won (``_battle_after``): stricter than
    ``heroes.mechanics.tally``, which also credits a later battle of the day to a stack that fled or joined."""
    need = collections.Counter(route)
    if not need:
        return -1
    events, beaten = trace["events"], collections.Counter()
    for index, event in enumerate(events):
        if event[2] != "visit" or event[6] != MONSTER or event[7] != "neutral" or event[8] not in need:
            continue
        battle = _battle_after(events, index)
        if battle is not None and battle == ("attacker", True):
            beaten[event[8]] += 1
            if all(beaten[creature] >= count for creature, count in need.items()):
                return next(e[0] for e in events[index + 2:] if e[2] == "battle_complete")
    return None


TRACE_KEYS = ("number", "map", "focal", "policy", "engine_seed", "policy_seed", "view", "status", "result", "day")
CASES = ("never_advanced", "intercepted", "reached_no_attack")  # the three diagnosed cases (journal, 2026-11-29)


def post_clearance_case(trace, after, near=3, wait=3):
    """What the seat's heroes did after frame ``after`` (the route's clearance, ``route_cleared_seq``) in a trace.

    Distances are Chebyshev, in the seat's shown frame, to the enemy gate; D is the own gate's. A hero has advanced
    when it comes within D/2 of the enemy gate, and reached when within ``near``. Returns (label, details), the label:

    - one of ``CASES``. "never_advanced": no hero came within D/2, and the game went on ``wait`` days or more after the
      clearance. "intercepted": a hero that had advanced was lost on the way, last seen farther than ``near`` and within
      D/2, after losing a battle it defended. "reached_no_attack": a hero reached, no town Nullkiller held
      at the enemy gate was visited afterwards, and the game went on ``wait`` days or more after the reach.
    - another resolved path: "reached_attacked" (that town was visited after the reach; details give the day and
      whether a battle was won, or "unopposed"), "lost_attacking" (lost on the way after a battle it started),
      "turned_back" (every advanced hero ended farther than D/2, or was lost there, and none reached), "stalled_en_route"
      (an advanced hero was still within D/2 at the end, without having moved in its last ``wait`` days).
    - "unresolved:<why>" when the trace cannot settle it: "no_trace" (no gates, no end, no clearance, or no hero after
      it), "ended_soon" (the game ended within ``wait`` days of the clearance, or of the reach), "en_route_at_end" (an
      advanced hero within D/2 was still moving when the game ended), "loss_without_battle" (an advanced hero was lost on
      the way with no lost battle that began before its loss and ended after its last sighting), "ambiguous_battle" (lost
      battles of both sides that did).

    A battle event names no hero, so a loss is put down only to a lost battle that began before the loss and ended after
    the hero was last seen: the engine shows the hero in views during its own battle and records the loss before the
    battle's end, while a battle that ended before the last sighting left the hero alive. A visit to the town at the
    enemy gate is itself a reach and an attack, even when no view showed the hero near the gate first (it walked in, or
    died there, in one move); the assault is the battle that begins right after that visit (``_battle_after``), and
    without one the town was taken unopposed.
    """
    gates, end = trace.get("gates"), trace.get("end")
    if not gates or not end or end[0] is None or after is None:
        return "unresolved:no_trace", {}
    (ex, ey), end_day, events = gates["enemy"], end[1], trace["events"]

    def distance(x, y):
        return max(abs(x - ex), abs(y - ey))
    half = distance(*gates["own"]) / 2
    day0 = next((e[1] for e in events if e[0] == after), None)
    if day0 is None:
        day0 = max([m[1] for m in trace["moves"] if m[0] <= after] + [e[1] for e in events if e[0] <= after], default=1)
    path = collections.defaultdict(list)  # hero -> [(seq, day, x, y)]: where it stood at the clearance, then its moves
    for seq, day, hero, x, y in trace["moves"]:
        if seq <= after:
            path[hero] = [(after, day0, x, y)]
        else:
            path[hero].append((seq, day, x, y))
    losses = {}
    for event in events:
        if event[2] == "hero_lost":
            if event[0] <= after:  # lost before the clearance: only a later return counts
                path[event[3]] = [p for p in path.get(event[3], []) if p[0] > after]
            else:
                losses.setdefault(event[3], event)
    path = {hero: p for hero, p in path.items() if p}
    if not path:
        return "unresolved:no_trace", {"clearance": [after, day0]}
    advanced = sorted(hero for hero, p in path.items() if any(distance(x, y) <= half for _, _, x, y in p))
    details = {"clearance": [after, day0], "half": half, "advanced": advanced}
    reach = min(((seq, day, hero) for hero, p in path.items() for seq, day, x, y in p if distance(x, y) <= near), default=None)
    attack = next((index for index, e in enumerate(events) if e[0] > after and e[2] == "visit" and e[6] == TOWN
                   and e[7] == "opponent" and e[9] is not None and distance(e[9], e[10]) <= 1), None)
    if attack is not None:  # the town at the enemy gate was entered: reached and attacked, seen near it or not
        visit, battle = events[attack], _battle_after(events, attack)
        details["reach"] = list(reach) if reach is not None and reach[0] < visit[0] else [visit[0], visit[1], None]
        details["attack"] = [visit[0], visit[1], battle[1] if battle is not None and battle[0] == "attacker" else "unopposed"]
        return "reached_attacked", details
    if reach is not None:
        details["reach"] = list(reach)
        return ("unresolved:ended_soon" if end_day - reach[1] < wait else "reached_no_attack"), details
    if advanced:
        battles = []  # (start seq, end seq, side, won) of each battle the seat fought, from its battle events
        for index, event in enumerate(events):
            if event[2] == "battle_start":
                complete = next((e for e in events[index + 1:] if e[2] in ("battle_start", "battle_complete")), None)
                ended = complete is not None and complete[2] == "battle_complete"
                battles.append((event[0], complete[0] if ended else None, event[4], complete[5] if ended else None))
        for loss in sorted((losses[hero] for hero in advanced if hero in losses), key=lambda e: e[0]):
            if loss[9] is None or not near < distance(loss[9], loss[10]) <= half:
                continue  # lost after turning back
            details["loss"] = [loss[0], loss[1], loss[3], loss[9], loss[10]]
            # The engine shows the hero in views during its own battle and records the loss before the battle's end, so
            # the fatal battle began before the loss and ended after the hero's last sighting.
            sides = {side for start, end, side, won in battles
                     if start < loss[0] and loss[11] is not None and end is not None and end > loss[11] and won is False}
            if not sides:
                return "unresolved:loss_without_battle", details
            if len(sides) > 1:
                return "unresolved:ambiguous_battle", details
            return ("intercepted" if sides == {"defender"} else "lost_attacking"), details
        last = {hero: (x, y) for hero, x, y, _ in end[2]}
        en_route = [hero for hero in advanced if hero in last and distance(*last[hero]) <= half]
        if en_route:
            moving = any(end_day - path[hero][-1][1] < wait for hero in en_route)
            return ("unresolved:en_route_at_end" if moving else "stalled_en_route"), details
        return "turned_back", details
    return ("unresolved:ended_soon" if end_day - day0 < wait else "never_advanced"), details


def read_battles(path):
    """A game's battle record (``--battles``) as its lines in order, and the number of lines that could not be read (a
    last line cut off when the engine was stopped); (None, 0) without the file."""
    path = Path(path)
    if not path.is_file():
        return None, 0
    records, unreadable = [], 0
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            unreadable += 1
    return records, unreadable


def join_battles(trace):
    """The seat's battles in a trace with ``--battles``, each joined to the engine's record of it.

    The n-th battle_start event of the trace is the n-th start line of the record that reached the seat ("delivered";
    the engine stops delivering events once the game is stopping), and its end line has the same ordinal. Returns
    (battles, problems). A battle is a dict: ``start`` and ``complete``, the sequence numbers of its battle_start and
    battle_complete events (``complete`` None while it did not complete), ``day``, ``side`` and ``won`` from the trace,
    ``record`` (the start line, None without one) and ``end`` (the end line, or None). ``problems`` lists every
    disagreement: no record, unreadable lines, another number of battles, a start the engine could not describe, or a
    battle whose day, side or result differ between the trace and the record.
    """
    records = trace.get("battles")
    if records is None:
        return [], ["no_record"]
    events = trace["events"]
    starts = [r for r in records if r.get("kind") == "start" and r.get("delivered")]
    ends = {r["ordinal"]: r for r in records if r.get("kind") == "end" and r.get("ordinal") is not None}
    problems = [f"unreadable lines: {trace['battles_unreadable']}"] if trace.get("battles_unreadable") else []
    battles = []
    for index, event in enumerate(events):
        if event[2] == "battle_start":
            following = next((e for e in events[index + 1:] if e[2] in ("battle_start", "battle_complete")), None)
            complete = following if following is not None and following[2] == "battle_complete" else None
            battles.append({"start": event[0], "complete": None if complete is None else complete[0], "day": event[1],
                            "side": event[4], "won": None if complete is None else complete[5], "record": None,
                            "end": None})
    if len(battles) != len(starts):
        problems.append(f"battles: trace {len(battles)}, record {len(starts)}")
    for battle, record in zip(battles, starts):
        ordinal = record.get("ordinal")
        battle["record"], battle["end"] = record, ends.get(ordinal)
        if record.get("failure"):
            problems.append(f"#{ordinal}: start not described ({record['failure']})")
        elif (record.get("day"), record.get("side")) != (battle["day"], battle["side"]):
            problems.append(f"#{ordinal}: day and side {battle['day']} {battle['side']} in the trace, "
                            f"{record.get('day')} {record.get('side')} in the record")
        if battle["complete"] is not None and (battle["end"] is None or battle["end"].get("won") != battle["won"]):
            problems.append(f"#{ordinal}: won {battle['won']} in the trace, "
                            f"{None if battle['end'] is None else battle['end'].get('won')} in the record")
    return battles, problems


def _seat_index(record):
    """The seat's side in a start line: 0 attacker, 1 defender (``sides`` and ``handles`` list the attacker first)."""
    return 0 if record.get("side") == "attacker" else 1


def _handle(battle, slot):
    """The seat's handle at ``slot`` of a joined battle's handles (attacker's army and hero, then the defender's), from
    the start line, else from the end line (a participant first shown during the battle), or None."""
    for line in (battle.get("record"), battle.get("end")):
        handles = (line or {}).get("handles") or []
        if len(handles) > slot and handles[slot] is not None:
            return handles[slot]
    return None


def battle_of_loss(loss, battles):
    """The joined battle that cost the seat the hero of the hero_lost event ``loss``: the battle in which the record
    names that hero on the seat's side, which began before the loss, had not completed before it (the engine records a
    loss inside its battle) and was not won. None when there is none, or more than one."""
    found = [battle for battle in battles if battle["record"] is not None and not battle["record"].get("failure")
             and _handle(battle, 1 + 2 * _seat_index(battle["record"])) == loss[3] and battle["start"] < loss[0]
             and (battle["complete"] is None or loss[0] < battle["complete"])
             and (battle["end"] or {}).get("won") is not True]
    return found[0] if len(found) == 1 else None


def side_strength(side):
    """A battle side's strength as VCMI's AI rates it and Nullkiller compares it before an attack: a hero's total
    strength (its fighting and magic strength times its army's AI value, ``CGHeroInstance::getTotalStrength``), else the
    army's AI value (``CCreatureSet::getArmyStrength``). None when the record lacks it."""
    if side.get("hero") is not None:
        return side["hero"].get("total_strength")
    return side.get("army_strength")


def whole_strength(totals):
    """A player's whole army in a start line's totals: its heroes' total strengths and its towns' own garrisons."""
    if not totals or totals.get("hero_total_strength") is None or totals.get("garrison_strength") is None:
        return None
    return totals["hero_total_strength"] + totals["garrison_strength"]


STRENGTH_CASES = ("outgrown", "outnumbered_locally", "not_outmatched")  # journal, 2026-11-30


def strength_case(record):
    """How the opposing side of a battle's start line compares with the seat's, by VCMI's own strength figures.

    Returns (case, ratios). ``ratios``: "local", the opposing side's strength over the seat's side (``side_strength``);
    "army", the same for the armies' AI values alone; "whole", the opposing side over the seat's whole army
    (``whole_strength``); "players", the opponent's whole army over the seat's. The case is "outgrown" when the opposing
    side alone was at least the seat's whole army ("whole" >= 1), "outnumbered_locally" when it was at least the seat's
    side but not its whole army, "not_outmatched" when the seat's side was the stronger ("local" < 1), and None when a
    figure is missing. The seat's side is part of its whole army, so "whole" never exceeds "local".
    """
    seat = _seat_index(record)
    own, other = record["sides"][seat], record["sides"][1 - seat]
    totals = {item.get("player"): item for item in record.get("totals") or ()}
    player = record.get("player")

    def ratio(top, bottom):
        return None if top is None or not bottom else top / bottom
    ratios = {"local": ratio(side_strength(other), side_strength(own)),
              "army": ratio(other.get("army_strength"), own.get("army_strength")),
              "whole": ratio(side_strength(other), whole_strength(totals.get(player))),
              "players": ratio(whole_strength(totals.get(None if player is None else 1 - player)),
                               whole_strength(totals.get(player)))}
    if ratios["local"] is None or ratios["whole"] is None:
        return None, ratios
    return ("outgrown" if ratios["whole"] >= 1 else "outnumbered_locally" if ratios["local"] >= 1 else "not_outmatched"), ratios


PARITY_DAYS = (7, 14, 28)  # the days whose start the battle record measures (BattleRecord.cpp)
# Where a game stood at the start of a day: measured ahead or behind, ended before it (by result), or no measurement.
PARITY_OUTCOMES = ("ahead", "behind", "won_before", "lost_before", "cut_before", "failed", "missing", "no_figure")


def parity_outcome(row, trace, day):
    """Where a game stood at the start of ``day`` (one of ``PARITY_DAYS``), from its row and the engine's record in its
    trace. Returns (outcome, ratio), the ratio being Nullkiller's whole army over the seat's when it was measured.

    The start of a day is the engine's: its first turn start, after the new day's income and growth, before any action
    of that day. The outcome is one of ``PARITY_OUTCOMES``:

    - "ahead": measured, the seat's whole army at least Nullkiller's; "behind": measured, less (a seat with no army at
      all is behind, with an infinite ratio);
    - "no_figure": the day's line is there, but without its figures (the engine could not measure them);
    - "won_before", "lost_before", "cut_before": no line, and the game ended on or before that day, by its result (a
      game can end as a day starts, before its first turn);
    - "failed": the game failed for a technical reason, whatever the record holds;
    - "missing": the game went on past that day without the day's line. A missing line is never a measurement.
    """
    if row["result"] == "failed":
        return "failed", None
    line = next((item for item in trace.get("battles") or () if item.get("kind") == "day" and item.get("day") == day), None)
    if line is not None:
        totals = {item.get("player"): item for item in line.get("totals") or ()}
        player = line.get("player")
        seat = whole_strength(totals.get(player))
        other = whole_strength(totals.get(None if player is None else 1 - player))
        if line.get("failure") or seat is None or other is None:
            return "no_figure", None
        if seat == 0:
            return ("behind", math.inf) if other > 0 else ("ahead", None)
        return ("ahead" if other <= seat else "behind"), other / seat
    if row.get("day") is not None and row["day"] <= day:
        return {"win": "won_before", "loss": "lost_before", "cutoff": "cut_before"}[row["result"]], None
    return "missing", None


def opponent_kind(record):
    """What the seat fought in a battle's start line: "siege" (a battle at a town's walls, either way), "neutral" (an
    unowned army), "hero" (a hero of the other player in the field), or "other"."""
    other = record["sides"][1 - _seat_index(record)]
    if record.get("siege") is not None:
        return "siege"
    if other.get("relation") == "neutral":
        return "neutral"
    return "hero" if other.get("relation") == "opponent" and other.get("hero") is not None else "other"


def fatal_battles(trace, after, battles, near=3):
    """Every loss, after frame ``after`` (the route's clearance), of a hero that had advanced, with the battle that cost it.

    ``battles`` are the trace's joined battles (``join_battles``). A hero has advanced as in ``post_clearance_case``:
    it came within D/2 of the enemy gate after the clearance. Returns a dict per loss, in order: ``hero``; ``loss``,
    [seq, day, x, y] of the hero_lost event; ``where``, "gate" within ``near`` of the enemy gate, "way" farther but within
    D/2, "back" beyond; ``battle`` (``battle_of_loss``, None when the record names no battle for it); and, with a
    battle, ``opponent`` (``opponent_kind``), ``case`` and ``ratios`` (``strength_case``), the opposing hero's handle
    (``opponent_handle``, None when the seat has none for it) and ``seen_before``: the sequence number of the seat's
    last sighting of that hero before the battle began, None when it had not seen it (sightings are recorded on a change
    of tile, so this is a lower bound).
    """
    _, details = post_clearance_case(trace, after, near=near)
    if "advanced" not in details:
        return []
    (ex, ey), half, advanced = trace["gates"]["enemy"], details["half"], set(details["advanced"])
    losses = []
    for loss in trace["events"]:
        if loss[2] != "hero_lost" or loss[0] <= after or loss[3] not in advanced or loss[9] is None:
            continue
        distance = max(abs(loss[9] - ex), abs(loss[10] - ey))
        battle = battle_of_loss(loss, battles)
        item = {"hero": loss[3], "loss": [loss[0], loss[1], loss[9], loss[10]],
                "where": "gate" if distance <= near else "way" if distance <= half else "back", "battle": battle,
                "opponent": None, "case": None, "ratios": None, "opponent_handle": None, "seen_before": None}
        if battle is not None:
            record = battle["record"]
            item["opponent"] = opponent_kind(record)
            item["case"], item["ratios"] = strength_case(record)
            handle = _handle(battle, 3 - 2 * _seat_index(record))  # the opposing side's hero
            item["opponent_handle"] = handle
            if handle is not None:
                item["seen_before"] = max((seen[0] for seen in trace["seen"] if seen[2] == handle and seen[0] < battle["start"]),
                                          default=None)
        losses.append(item)
    return losses


VIEWS =("", "x", "y", "xy", "s", "xs", "ys", "xys")  # no symmetry, then heroes.engine.process.VIEW_CODES


def turn_toward(gates, focal, usual=""):
    """The view that shows the seat ``focal`` Nullkiller's starting town to the right of its own: the ``usual`` view
    when it does that already (the step from its gate to the other's is at least as long to the right as up or down),
    else the symmetry whose step comes closest to straight right, the first in ``VIEWS`` order on a tie. ``gates`` as
    ``gates_of`` gives them. A turn that swaps the axes needs a square map."""
    from heroes.engine.process import shown_place
    width, other = gates["width"], "blue" if focal == "red" else "red"

    def step(code):
        (ox, oy), (ex, ey) = (shown_place(code, width, width, *gates[color]) for color in (focal, other))
        return ex - ox, ey - oy
    dx, dy = step(usual)
    if dx >= abs(dy):
        return usual
    return max(VIEWS, key=lambda code: (step(code)[0] / math.hypot(*step(code)) if any(step(code)) else 0,
                                        -VIEWS.index(code)))


def gates_of(game_map):
    """Each player's starting town gate and the map's width, from ``rmg.py``'s record beside the map, or None."""
    record = Path(game_map).with_suffix(".json")
    if not record.is_file():
        return None
    analysis = json.loads(record.read_text()).get("analysis") or {}
    players = analysis.get("players") or {}
    gates = {color: (players.get(color) or {}).get("town_gate") for color in ("red", "blue")}
    if not all(gates.values()) or "width" not in analysis:
        return None
    return {"width": analysis["width"], **gates}


def _play(task):
    import gc
    import torch
    torch.set_num_threads(1)
    gc.disable()
    from heroes import actor, checkpoint
    from heroes.config import Config
    from heroes.engine.env import Env, Limits, Request
    from heroes.game import guard as interaction_guard

    spec, job = task
    config = Config()
    config = replace(config, game_map=Path(job["map_path"]), vcmi=Path(spec["vcmi"]) if spec.get("vcmi") else config.vcmi,
                     seat_relative=spec["seat_relative"])
    limits = Limits(max_days=spec["max_days"], max_actions=spec["max_actions"], idle_seconds=spec["idle_seconds"])
    directory = Path(spec["work"]) / f"game-{job['number']:07d}"
    shutil.rmtree(directory, ignore_errors=True)
    focal = 0 if job["focal"] == "red" else 1
    row, started, decisions = dict(job), time.monotonic(), 0
    towns, most_towns, lost, heroes = None, 0, [], None  # the policy's own towns and heroes as it is shown them
    mirrored = False
    if spec["seat_relative"]:
        from heroes.engine.process import own_start_on_right
        mirrored = row["mirrored"] = focal in own_start_on_right(job["map_path"])
    view = row["view"] = "x" if mirrored else ""  # the symmetry of the map's grid the seat is shown
    engine = config.engine()
    if spec.get("battles"):  # --battles: the engine records the seat's battles in a file the policy never reads
        engine = replace(engine, battle_record=True)
    if spec.get("day_lines"):  # --day-lines: the record's day line at the start of every day
        engine = replace(engine, day_lines=True)
    if spec.get("stack_sizes"):  # --stack-sizes: the seat is shown each visible neutral stack's size band
        engine = replace(engine, stack_sizes=True)
    if spec.get("threat_levels"):  # --threat-levels: and each one's threat level against its strongest hero
        engine = replace(engine, threat_levels=True)
    if interaction_guard.fights(spec["guard"]):  # the guard's fights rule reads each stack's level against each hero
        engine = replace(engine, hero_threats=True)
    if interaction_guard.towns(spec["guard"]):  # and its towns rule each neutral town's
        engine = replace(engine, town_threats=True)
    battles = (None, 0)
    if job["policy"] in spec.get("turned", ()):
        view = row["view"] = turn_toward(job["gates"], job["focal"], view)
        row["turned"] = view != ("x" if mirrored else "")
        if row["turned"]:  # the usual view stays the usual mechanism, so an unturned game is the control's
            engine = replace(engine, seat_relative=False, views=((focal, view),))
    env = Env(engine, limits)
    gates = None
    if job.get("gates"):  # the starting towns' gates as the policy's seat is shown them
        from heroes.engine.process import shown_place
        shown = job["gates"]

        def place(color):
            return list(shown_place(view, shown["width"], shown["width"], *shown[color]))
        gates = {"own": place(job["focal"]), "enemy": place("blue" if focal == 0 else "red")}
    seen, scanned = Towns(gates), 0  # scanned: the policy's frames whose towns were read, before it forgets them
    trace = Trace(gates) if spec.get("trace") else None  # --trace: the frames the seat receives anyway, read once
    try:
        model = checkpoint.load_model(spec["checkpoints"][job["policy"]]).freeze()
        seat = actor.Seat(model, job["policy_seed"], guard=spec["guard"] or interaction_guard.VERSION,
                          temperature=(spec.get("temperatures") or {}).get(job["policy"], 1.0))
        state = env.reset(directory, job["number"], job["engine_seed"], players=(focal,))
        while isinstance(state, Request):
            for frame in state.frames:
                seen.see(frame)
                if trace is not None:
                    trace.see(frame)
            scanned = state.frames[-1].seq + 1
            if state.limit is not None:
                seat.observe(env.received(focal), state.frames[-1].seq + 1)
                state = env.stop(state.limit)
                break
            observation = state.frames[-1].observation
            if observation is not None:
                count = len(observation.towns)
                if towns is not None and count < towns:
                    lost.append(env.day)
                towns, most_towns, heroes = count, max(most_towns, count), len(observation.heroes)
            seat.observe(env.received(focal), state.frames[-1].seq + 1)
            seat.forget(env, focal)
            state = env.step(seat.act())
            decisions += 1
        for frame in env.received(focal)[scanned:]:  # the views after the last decision, the game's end among them
            seen.see(frame)
            if trace is not None:
                trace.see(frame)
        tally, = env.mechanics()
        won = state.status == "completed" and state.outcomes[focal] == "win"
        row.update(status=state.status, reason=state.reason, outcomes=state.outcomes, detail=state.detail, day=env.day,
                   decisions=decisions, towns_last=towns, towns_most=most_towns, heroes_last=heroes,
                   own_town_lost_days=lost, enemy_town_captures=tally["enemy_town_captures"],
                   enemy_town_seen_day=tally["enemy_town_seen_day"], gates_shown=gates, town_changes=seen.changes,
                   **seen.taken(env.day if won else None), mechanics=tally)
    except Exception:
        row.update(status="failed", reason="evaluation_error", detail=traceback.format_exc(limit=8))
    finally:
        env.close()
        row["opponent_turns"] = actor.opponent_turns(directory)
        if spec.get("battles"):  # read before the game's folder is removed
            battles = read_battles(directory / "engine" / f"battles-p{focal}.jsonl")
        if row.get("status") not in ("completed", "truncated") and (directory / "logs").is_dir():
            shutil.copytree(directory / "logs", Path(spec["kept"]) / directory.name, dirs_exist_ok=True)
        shutil.rmtree(directory, ignore_errors=True)
    row["result"] = result_of(row)
    row["seconds"] = round(time.monotonic() - started, 1)
    if trace is not None:  # taken off the row before it is written: games.jsonl is the same with or without a trace
        row["_trace"] = trace.data()
        if spec.get("battles"):
            row["_trace"].update(battles=battles[0], battles_unreadable=battles[1])
    return row


def wilson(successes, total, z=1.96):
    """A 95% Wilson interval for a share, or None without games."""
    if total == 0:
        return None
    share = successes / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def _median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else None


def summarize(rows, names):
    summary = {}
    for name in names:
        games = [row for row in rows if row["policy"] == name]
        by = {result: [row for row in games if row["result"] == result] for result in (*RESULTS, "failed")}
        captured = [row for row in games if row.get("enemy_town_captures")]
        home = [row for row in games if row.get("enemy_home_taken_days")]
        seen = [row for row in games if row.get("enemy_town_seen_day") is not None]
        lost = [row for row in games if row.get("own_town_lost_days")]
        summary[name] = {
            "games": len(games), "wins": len(by["win"]), "losses": len(by["loss"]), "cutoffs": len(by["cutoff"]),
            "failed": len(by["failed"]), "win_share_interval": wilson(len(by["win"]), len(games)),
            "cutoff_reasons": {reason: sum(row.get("reason") == reason for row in by["cutoff"])
                               for reason in ("game_day_limit", "agent_action_limit")},
            "by_side": {side: {result: sum(row["focal"] == side for row in by[result]) for result in (*RESULTS, "failed")}
                        for side in ("red", "blue")},
            # Nullkiller's starting town taken (from rmg.py records; a win counts), then any town Nullkiller held.
            "enemy_home_taken_games": len(home),
            "enemy_home_taken_by_side": {side: sum(row["focal"] == side for row in home) for side in ("red", "blue")},
            "median_first_enemy_home_taken_day": _median(row["enemy_home_taken_days"][0] for row in home),
            "own_home_retaken_games": sum(bool(row.get("own_home_retaken_days")) for row in games),
            "other_town_taken_games": sum(bool(row.get("other_town_taken_days")) for row in games),
            "enemy_town_captured_games": len(captured),
            "enemy_town_captured_by_side": {side: sum(row["focal"] == side for row in captured) for side in ("red", "blue")},
            "median_first_capture_day": _median(row["enemy_town_captures"][0] for row in captured),
            "enemy_town_seen_games": len(seen), "median_enemy_town_seen_day": _median(row["enemy_town_seen_day"] for row in seen),
            "own_town_lost_games": len(lost), "median_first_own_town_loss_day": _median(row["own_town_lost_days"][0] for row in lost),
            "median_day_of_wins": _median(row["day"] for row in by["win"]),
            "median_day_of_losses": _median(row["day"] for row in by["loss"]),
            "median_decisions": _median(row["decisions"] for row in games if row.get("decisions") is not None),
            "turned_games": sum(bool(row.get("turned")) for row in games),
            "opponent_turns": _opponent_turns(games)}
    return summary


def _opponent_turns(games):
    """Nullkiller's turn counts summed over the games whose engine log was read, and the games with each event."""
    counted = [row["opponent_turns"] for row in games if row.get("opponent_turns")]
    keys = ("turns", "overlaps", "refused", "avoided")
    return {"games": len(counted), **{key: sum(turns.get(key, 0) for turns in counted) for key in keys},
            **{f"games_with_{key}": sum(bool(turns.get(key)) for turns in counted) for key in keys[1:]}}


def paired(rows, first, second):
    """Per map and side, whether ``first`` ended better than ``second`` (win, then cutoff, then loss)."""
    played = {(row["map"], row["focal"], row["policy"]): row["result"] for row in rows}
    better = worse = same = unordered = 0
    for (game_map, side, policy), result in played.items():
        if policy != first or (game_map, side, second) not in played:
            continue
        other = played[(game_map, side, second)]
        if "failed" in (result, other):
            unordered += 1
        elif result == other:
            same += 1
        elif RESULTS.index(result) < RESULTS.index(other):
            better += 1
        else:
            worse += 1
    return {"better": better, "worse": worse, "same": same, "with_a_failed_game": unordered}


def temperatures_of(items, policies):
    """{policy: temperature} from ``[NAME=]T`` items; a bare number is for every policy, a named one for its own."""
    result = {}
    for named in (False, True):  # the named ones last, whatever the order they were given in
        for item in items:
            name, _, value = item.rpartition("=")
            if bool(name) != named:
                continue
            try:
                temperature = float(value)
            except ValueError:
                raise SystemExit(f"--temperature {item}: {value!r} is not a number") from None
            if not 0 <= temperature < math.inf:
                raise SystemExit(f"--temperature {item}: a temperature is a finite number, zero or more")
            if name and name not in policies:
                raise SystemExit(f"--temperature names a policy not given with --policy: {name}")
            for policy in ([name] if name else policies):
                result[policy] = temperature
    return result


def maps_of(paths):
    found = []
    for path in paths:
        path = Path(path).expanduser().resolve()
        found.extend(sorted(path.glob("*.vmap")) if path.is_dir() else [path])
    if not found or len(set(found)) != len(found):
        raise SystemExit("--maps names no map, or one map twice")
    return found


def identities(vcmi, maps, checkpoints):
    """The runtime files that make the opponent, the maps and the checkpoints, by SHA-256."""
    import torch
    binary = Path(vcmi).expanduser().resolve()
    runtime = {name: sha256(binary.parent / name) for name in OPPONENT_FILES if (binary.parent / name).is_file()}
    recorded = {}
    for path in maps:
        record = path.with_suffix(".json")
        seed = json.loads(record.read_text()).get("seed") if record.is_file() else None
        recorded[path.name] = {"sha256": sha256(path), "generator_seed": seed}
    policies = {}
    for name, path in checkpoints.items():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        policies[name] = {"path": path, "file_sha256": sha256(path), "weights_sha256": payload.get("weights_sha256"),
                          "updates": (payload.get("progress") or {}).get("updates")}
    return {"vcmi": str(binary), "runtime": runtime, "maps": recorded, "checkpoints": policies}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", required=True, help="NAME=CHECKPOINT; repeat for each policy")
    parser.add_argument("--maps", nargs="+", type=Path, required=True, help="map files, or folders of *.vmap files")
    parser.add_argument("--seed", type=int, required=True, help="draws each map's engine and policy sampling seeds")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vcmi", type=Path)
    parser.add_argument("--max-days", type=int, default=365)
    parser.add_argument("--max-actions", type=int, default=327_680)
    parser.add_argument("--idle-seconds", type=float, default=900.0,
                        help="a game whose engine is silent this long fails (a stuck opponent turn)")
    parser.add_argument("--guard")
    parser.add_argument("--seat-relative", action="store_true",
                        help="show the policy's seat the map mirrored when its main town stands right of the middle")
    parser.add_argument("--turned", action="append", default=[], metavar="NAME",
                        help="diagnostic: show this policy each map turned so that Nullkiller's start lies to the right "
                             "of its own, chosen from the map record (needs rmg.py maps and an engine that can turn)")
    parser.add_argument("--trace", action="store_true",
                        help="also write traces.jsonl: per game, the seat's hero moves, Nullkiller heroes in view, visits, "
                             "battles and lost heroes, each with frame sequence and day (Trace); off by default")
    parser.add_argument("--battles", action="store_true",
                        help="with --trace: the engine also records each of the seat's battles, both sides' armies and "
                             "both players' totals, never shown to the policy, and the trace lines carry it (needs an "
                             "engine that can record battles); off by default")
    parser.add_argument("--day-lines", action="store_true",
                        help="with --battles: the engine's record gets both players' whole armies and hero and town "
                             "counts at the start of every day, not of days 7, 14 and 28 alone (needs an engine "
                             "that can record every day)")
    parser.add_argument("--stack-sizes", action="store_true",
                        help="show every policy each visible neutral stack's size band, as its hover text names it "
                             "(needs an engine that can; for policies trained with heroes train --stack-sizes)")
    parser.add_argument("--threat-levels", action="store_true",
                        help="show every policy each visible neutral stack's threat level against its strongest hero, "
                             "as VCMI's popup names it (needs an engine that can; for policies trained with heroes "
                             "train --threat-levels)")
    parser.add_argument("--temperature", action="append", default=[], metavar="[NAME=]T",
                        help="diagnostic: sample this policy's choices (every policy's, without NAME=) at temperature "
                             "T instead of 1. Below 1 each choice leans toward what the policy holds most likely, 0 "
                             "always takes it. The checkpoint is the same: give one twice under two names to "
                             "compare temperatures on the same maps and seeds")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--first-number", type=int, default=9_000_001)
    arguments = parser.parse_args(argv)
    policies = {name: str(Path(path).expanduser().resolve())
                for name, path in (item.split("=", 1) for item in arguments.policy)}
    temperatures = temperatures_of(arguments.temperature, policies)
    maps = maps_of(arguments.maps)
    from heroes.config import Config
    config = Config()
    vcmi = Path(arguments.vcmi) if arguments.vcmi else config.vcmi
    if arguments.battles:
        from heroes.engine.process import records_battles
        if not arguments.trace:
            raise SystemExit("--battles adds the engine's battle record to the trace: give --trace too")
        if not records_battles(vcmi):
            raise SystemExit(f"This engine cannot record battles (its ExplorerRL plugin has no EXPLORER_RL_BATTLE_RECORD): {vcmi}")
    if arguments.day_lines:
        from heroes.engine.process import records_every_day
        if not arguments.battles:
            raise SystemExit("--day-lines adds to the engine's battle record: give --trace --battles too")
        if not records_every_day(vcmi):
            raise SystemExit(f"This engine cannot record every day (its ExplorerRL plugin has no EXPLORER_RL_DAY_LINES): {vcmi}")
    for game_map in maps:
        replace(config, game_map=game_map, vcmi=vcmi, seat_relative=arguments.seat_relative,
                stack_sizes=arguments.stack_sizes, threat_levels=arguments.threat_levels,
                guard=arguments.guard or config.guard).engine().check()
    if arguments.turned:
        from heroes.engine.process import turns
        if not set(arguments.turned) <= set(policies):
            raise SystemExit(f"--turned names a policy not given with --policy: {arguments.turned}")
        if not turns(vcmi):
            raise SystemExit(f"This engine cannot turn the map (its ExplorerRL plugin has no EXPLORER_RL_VIEW_): {vcmi}")
        if missing := [game_map.name for game_map in maps if gates_of(game_map) is None]:
            raise SystemExit(f"A turned policy needs each map's rmg.py record with its town gates: {missing}")
    out = arguments.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = {"vcmi": str(vcmi), "max_days": arguments.max_days, "max_actions": arguments.max_actions,
            "idle_seconds": arguments.idle_seconds, "guard": arguments.guard, "seat_relative": arguments.seat_relative,
            "turned": sorted(set(arguments.turned)), "trace": arguments.trace, "battles": arguments.battles,
            "stack_sizes": arguments.stack_sizes, "threat_levels": arguments.threat_levels, "temperatures": temperatures,
            "day_lines": arguments.day_lines,
            "opponent": {"module": "Nullkiller", "difficulty": 0, "difficulty_name": "pawn", "cheats": False,
                         "combat": "BattleAI"},
            "work": str(out / "work"), "kept": str(out / "failed-games"), "checkpoints": policies}
    generator = random.Random(arguments.seed)
    jobs, number = [], arguments.first_number
    for index, game_map in enumerate(maps):
        engine_seed, policy_seed = generator.randrange(1, 2**31 - 1), generator.getrandbits(62)
        gates = gates_of(game_map)
        for focal in ("red", "blue"):
            for name in policies:
                jobs.append({"map_index": index, "map": game_map.name, "map_path": str(game_map), "number": number,
                             "engine_seed": engine_seed, "policy_seed": policy_seed, "focal": focal, "policy": name,
                             "gates": gates})
                number += 1
    (out / "plan.json").write_text(json.dumps({"spec": spec, "seed": arguments.seed, "jobs": jobs,
                                               "identities": identities(vcmi, maps, policies), "argv": sys.argv},
                                              indent=1) + "\n")
    rows, started = [], time.monotonic()
    traces = (out / "traces.jsonl").open("w") if arguments.trace else None
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=min(arguments.workers, len(jobs)), maxtasksperchild=1) as pool, \
            (out / "games.jsonl").open("w") as stream:
        for row in pool.imap_unordered(_play, [(spec, job) for job in jobs]):
            trace = row.pop("_trace", None)
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            if traces is not None and trace is not None:
                traces.write(json.dumps({key: row.get(key) for key in TRACE_KEYS} | trace) + "\n")
                traces.flush()
            print(f"{len(rows)}/{len(jobs)} {row['policy']} as {row['focal']} on {row['map']}: {row['result']} "
                  f"({row.get('reason')}) day {row.get('day')}, took Nullkiller's town on {row.get('enemy_home_taken_days')} "
                  f"({row['seconds']} s)", flush=True)
    if traces is not None:
        traces.close()
    names = list(policies)
    summary = {"policies": summarize(rows, names), "games": len(rows), "maps": len(maps),
               "max_days": arguments.max_days, "seconds": round(time.monotonic() - started, 1)}
    if temperatures:
        summary["temperatures"] = temperatures
    if len(names) > 1:
        summary["paired"] = {f"{first} vs {second}": paired(rows, first, second)
                             for position, first in enumerate(names) for second in names[position + 1:]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    shutil.rmtree(out / "work", ignore_errors=True)


if __name__ == "__main__":
    main()
