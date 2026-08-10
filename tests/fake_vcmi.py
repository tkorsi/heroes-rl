"""A stand-in for ``vcmiclient`` that plays a scripted two-seat game.

It speaks the real wire protocol over the real sockets and writes the log lines
the environment reads, so the environment, the actor and the training loop can
be exercised without the engine. It is not VCMI: the "game" is two seats
ending their turns on a one-tile map until the script says who wins.

The script is the JSON in ``FAKE_VCMI``:
  days     full days to play before the game ends (default 3)
  winner   seat that wins, 0 or 1 (default 0)
  map      side of a square map whose objects and resources change from day
           to day, so every decision shows a different observation (default:
           the same one-tile view every day)
  end      "natural" (default), "closure" (the last action is closed by the
           terminal instead of a result), "endless" (never ends), "crash"
           (exits with an error on day 2), "hang" (goes silent on day 2 until
           the policy side hangs up) or "abort" (fails before connecting)
  still    true for a map whose objects stay where they are, so only the
           resources change from day to day (default false)
  abort_from  game number from which every game fails before connecting, like
           "abort" (default: none)
  repeat   true for an engine that ignores EXPLORER_RL_DECISION_OBSERVATION=0
           and sends the observation again in every decision (default false)
  flicker  true for a map on which two tiles change from day to day (default false)
  repeat_map  true for an engine that ignores EXPLORER_RL_REPEATED_MAP=0 and
           EXPLORER_RL_TILE_CHANGES=1 and sends tiles and objects in every
           view (default false)
  events   true for map events while turns end: on day 1 red's hero beats a
           neutral guard, on day 2 it walks into blue's town unopposed and blue
           loses a battle it was attacked in; blue's town shows on the map from
           day 2 (default false)
  captured true with events for blue's town to be red's from day 3 on, as each
           seat is shown it (default false)
  defeats  true with events: blue's hero also attacks a neutral stack on day 1
           and loses, and red's on day 3 (default false)
  pickups  true with events: red's hero picks up a resource pile and opens a
           treasure chest on day 1 and takes a neutral mine on day 2; blue's
           hero visits a guarded neutral mine on day 1 and loses its battle,
           and on day 2 visits its own mine and picks up a pile (default false)
  economy  true for day lines that carry both players' economy, as the
           plugin of claude-nk-econ-v1 writes it: red's daily income 500 + 50
           gold a day, blue's 750 + 50, both with 2 wood a day from day 5; a
           weekly growth value of 300 a day for red, 200 for blue (default false)
  native_winner  the seat the engine's native end-of-game lines name as the
           winner of a game against the built-in opponent (default: winner)
  teacher  the lines the engine's army teacher recorder writes for the
           built-in opponent (engine patch 0035) when told EXPLORER_RL_TEACHER=1,
           as JSON objects (default: none)
  client_log  lines written to VCMI_Client_log.txt in the log location, such
           as the built-in opponent's turn lines (default: none)

Told EXPLORER_RL_BATTLE_RECORD=1, each seat writes the engine's battle record
(ExplorerRL's BattleRecord.cpp) for its scripted battles to
battles-p<player>.jsonl in VCMI_EXPERIMENT_DIR: a "start" and an "end" line per
battle, in the record's shape, with fixed armies, and at the start of days 7, 14
and 28 (of every day with EXPLORER_RL_DAY_LINES=1), before either seat decides,
a "day" line with both players' whole armies: red's heroes 1000 + 100 per day,
blue's 800 + 150, a garrison of 100 each, so red is behind from day 5 on.

A full map (``map``) with ``"stacks": true`` also shows two neutral stacks
(object kind 54). Told EXPLORER_RL_STACK_SIZE=1, a full map always shows them,
with their size bands, which change with the day. Told EXPLORER_RL_THREAT=1, it
shows them with threat levels, which change with the day and differ by seat.
Told EXPLORER_RL_HERO_THREAT=1, it shows them, and each decision carries their
threat levels against a hero "hero-0" (``Frame.hero_threats``), which change
with the day and the seat. Told EXPLORER_RL_TOWN_THREAT=1, a full map also
shows a neutral town "neutral-town" (object kind 98), and each decision carries
its level against "hero-0" after the stacks' (if any), changing the same way.

With EXPLORER_RL_BUILTIN_OPPONENT=Nullkiller and one seat in
EXPLORER_RL_PLAYERS, only that seat connects and decides; the other seat's
turns pass without a word, and the game ends with the seat's terminal and the
log lines of the engine's built-in evaluation (engine patch 0023).

Like the engine it sends a view whenever what the seat sees has changed, and
then the decision; told EXPLORER_RL_DECISION_OBSERVATION=0, the decision
carries no second copy of that observation. Told EXPLORER_RL_REPEATED_MAP=0, a
view whose tiles and objects are those of the seat's previous view carries
neither; told EXPLORER_RL_TILE_CHANGES=1 as well, a view that changed the map
on the same tiles carries its objects and only the tiles that changed.

Like the engine it runs in its own folder, so it finds its profile only when
the paths it was given are absolute.
"""
import json
import os
from pathlib import Path
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heroes.game import contract as c  # noqa: E402
from heroes.engine.protocol import RECORD_FIELDS  # noqa: E402

SCRIPT = {"days": 3, "winner": 0, "end": "natural", **json.loads(os.environ.get("FAKE_VCMI", "{}"))}
CONFIG = (Path(os.environ["VCMI_USER_DATA_DIR"]) / "config" if "VCMI_USER_DATA_DIR" in os.environ
          else Path(os.environ["XDG_CONFIG_HOME"]) / "vcmi")
EPISODE = os.environ["EXPLORER_RL_EPISODE"]
PLAYERS = tuple(int(player) for player in os.environ["EXPLORER_RL_PLAYERS"].split(","))
BUILTIN = os.environ.get("EXPLORER_RL_BUILTIN_OPPONENT")
PROFILE = c.profile_for(os.environ["EXPLORER_RL_INTERFACE"])
ARMIES = os.environ.get("EXPLORER_RL_ARMY_INFORMATION")
OBSERVATION = c.Observation((2, 2, 1), (c.Tile((0, 0, 0), 1, 0, False, False),), (), (0,) * 7, (), (),
                            army_information=ARMIES, own_armies=() if ARMIES else None)
SIDE = SCRIPT.get("map")
REPEAT = SCRIPT.get("repeat", False) or os.environ.get("EXPLORER_RL_DECISION_OBSERVATION") != "0"
REPEAT_MAP = SCRIPT.get("repeat_map", False) or os.environ.get("EXPLORER_RL_REPEATED_MAP") != "0"
TILE_CHANGES = not REPEAT_MAP and os.environ.get("EXPLORER_RL_TILE_CHANGES") == "1"
STILL = SCRIPT.get("still", False)
FLICKER = SCRIPT.get("flicker", False)
TILES = SIDE and tuple(c.Tile((x, y, 0), 1 + (x * 7 + y * 3) % 5, int((x + 2 * y) % 5 == 0), (x * y) % 11 == 3, False)
                       for y in range(SIDE) for x in range(SIDE))


EVENTS = SCRIPT.get("events", False)
CAPTURED = SCRIPT.get("captured", False)
DEFEATS = SCRIPT.get("defeats", False)
PICKUPS = SCRIPT.get("pickups", False)
BATTLES = os.environ.get("EXPLORER_RL_BATTLE_RECORD") == "1"
DAY_LINES = os.environ.get("EXPLORER_RL_DAY_LINES") == "1"  # the record's day line every day, not on three days
ECONOMY = SCRIPT.get("economy", False)  # day lines with both players' economy, as claude-nk-econ-v1 writes them
BANDS = os.environ.get("EXPLORER_RL_STACK_SIZE") == "1"
THREATS = os.environ.get("EXPLORER_RL_THREAT") == "1"
HERO_THREATS = os.environ.get("EXPLORER_RL_HERO_THREAT") == "1"
TOWN_THREATS = os.environ.get("EXPLORER_RL_TOWN_THREAT") == "1"


def battle_side(relation, strength, hero=None):
    """One side of a start line of the battle record, with one stack of the given strength."""
    return {"id": 50 + strength % 7, "object": 34 if hero else 54, "subtype": 0, "owner": 0 if relation == "self" else 255,
            "relation": relation, "kind": "hero" if hero else "neutral",
            "stacks": [{"slot": 0, "creature": 1, "count": strength // 10, "ai_value": 10, "morale": 0, "luck": 0}],
            "army_strength": strength, "hero": hero}


def observation(day, player):
    """What the seat sees on ``day``: the fixed view, or a full map with wandering objects."""
    if not SIDE:
        if EVENTS and day >= 2:  # blue's town, as each seat is told whose it is
            red_holds = CAPTURED and day >= 3
            town = c.ObjectView("town-blue", (0, 0, 0), 98, 0,
                                ("self" if player == 0 else "opponent") if red_holds else
                                ("opponent" if player == 0 else "self"))
            return c.Observation((2, 2, 1), OBSERVATION.tiles, (town,), (0,) * 7, (), (),
                                 army_information=ARMIES, own_armies=() if ARMIES else None)
        return OBSERVATION
    moved = 0 if STILL else day
    objects = tuple(c.ObjectView(f"object-{index}", ((index * 5 + moved * (index % 3) + player) % SIDE,
                                                      (index * 11 + (moved * (index % 4)) // 2) % SIDE, 0),
                                 10 + index % 7, index % 4, ("self", "opponent", "neutral")[index % 3])
                    for index in range(14))
    if BANDS or THREATS or HERO_THREATS or SCRIPT.get("stacks"):  # two neutral stacks; their bands and levels change
        objects += tuple(c.ObjectView(f"stack-{index}", ((index * 7 + 3) % SIDE, (index * 3 + 5) % SIDE, 0), 54,
                                      30 + index, "neutral", 1 + (day + 4 * index) % 9 if BANDS else None,
                                      1 + (day + 5 * index + player) % 12 if THREATS else None)
                         for index in range(2))
    if TOWN_THREATS:  # a neutral town, whose levels the decisions carry
        objects += (c.ObjectView("neutral-town", (11 % SIDE, 7 % SIDE, 0), 98, 2, "neutral"),)
    resources = (1000 * day % 20011, day % 17, day % 13, (day + player) % 11, day % 7, day % 5, day % 3)
    tiles = TILES
    if FLICKER:  # the tiles at two places that move with the day are blocked
        marked = {(day * 3 + player) % len(TILES), (day * 5 + 1) % len(TILES)}
        tiles = tuple(c.Tile(tile.position, tile.terrain, tile.road, True, tile.visitable) if place in marked else tile
                      for place, tile in enumerate(TILES))
    return c.Observation((SIDE, SIDE, 1), tiles, objects, resources, (), (),
                         army_information=ARMIES, own_armies=() if ARMIES else None)


class Seat:
    def __init__(self, player):
        self.player = player
        self.history = c.PlayerHistory(EPISODE, player, schema=PROFILE.history_schema)
        self.socket = socket.create_connection(("127.0.0.1", int(os.environ[f"EXPLORER_RL_PORT_{player}"])))
        self.reader = self.socket.makefile("rb")
        ready = {"interface": PROFILE.environment, "history_schema": PROFILE.history_schema,
                 "action_schema": PROFILE.action_schema}
        if ARMIES:
            ready["army_information"] = ARMIES
        self.send("ready", **ready)
        self.batch = []
        self.seen = None  # (observation, day) of the last view sent
        self.battles = 0  # battle starts recorded
        self.record = (Path(os.environ["VCMI_EXPERIMENT_DIR"]) / f"battles-p{player}.jsonl").open("w") if BATTLES else None

    def day_line(self, day):
        """The battle record's line at the start of a measured day, when the engine was told to record battles."""
        if self.record is None or not (DAY_LINES or day in (7, 14, 28)):
            return
        totals = [{"player": player, "heroes": 1, "towns": 1, "hero_army_strength": base,
                   "hero_total_strength": base + step * day, "garrison_strength": 100}
                  for player, base, step in ((0, 1000, 100), (1, 800, 150))]
        line = {"kind": "day", "player": self.player, "day": day, "first_player": 0, "totals": totals}
        if ECONOMY:
            line["economy"] = [{"player": player, "resources": [10, 0, 10, 0, 0, 0, 5000 + 100 * day],
                                "income": [2 * (day >= 5), 0, 0, 0, 0, 0, gold + 50 * day], "growth_value": growth * day,
                                "buildings": 1 + day // 3}
                               for player, gold, growth in ((0, 500, 300), (1, 750, 200))]
        self.record.write(json.dumps(line, separators=(",", ":")) + "\n")
        self.record.flush()

    def battle_line(self, day, event):
        """The battle record's line for a scripted battle event, when the engine was told to record battles."""
        if self.record is None or event.kind not in ("battle_start", "battle_complete"):
            return
        if event.kind == "battle_start":
            self.battles, self.side = self.battles + 1, event.side
        # The seat's hero by its handle: the attacker's army and hero come first, then the defender's.
        handles = [None, "hero-own", None, None] if self.side == "attacker" else [None, None, None, "hero-own"]
        if event.kind == "battle_start":
            own = battle_side("self", 800, {"id": 7, "level": 3, "attack": 2, "defense": 2, "army_strength": 800,
                                            "total_strength": 880})
            other = battle_side("neutral", 300) if self.side == "attacker" else battle_side(
                "opponent", 2400, {"id": 9, "level": 6, "attack": 4, "defense": 3, "army_strength": 2400, "total_strength": 2900})
            line = {"kind": "start", "player": self.player, "battle_id": self.battles, "day": day, "side": self.side,
                    "tile": [0, 0, 0], "terrain": 1, "battlefield": 0, "siege": None,
                    "sides": [own, other] if self.side == "attacker" else [other, own],
                    "totals": [{"player": player, "heroes": 1, "towns": 1, "hero_army_strength": 800,
                                "hero_total_strength": 880, "garrison_strength": 100} for player in (0, 1)],
                    "ordinal": self.battles, "delivered": True, "tile_shown": [0, 0, 0], "handles": handles}
        else:
            winner = self.side if event.won else ("defender" if self.side == "attacker" else "attacker")
            line = {"kind": "end", "battle_id": self.battles, "ordinal": self.battles, "day": day, "result": "normal",
                    "winner": winner, "won": event.won, "casualties": [[], []], "experience": [0, 0], "handles": handles}
        self.record.write(json.dumps(line, separators=(",", ":")) + "\n")
        self.record.flush()

    def send(self, kind, **fields):
        message = {"protocol_version": PROFILE.protocol, "type": kind, "episode": EPISODE, "player": self.player, **fields}
        self.socket.sendall((json.dumps(message, separators=(",", ":")) + "\n").encode())

    def emit(self, kind, **payload):
        """Add one frame to this seat's history and queue its wire record."""
        frame = self.history.emit(kind, **payload)
        encoded = c.encode_frame(frame)
        record = {"kind": kind, "day": frame.day}
        for name in RECORD_FIELDS[kind]:
            record[name] = (frame.seq if kind == "decision" else frame.decision_seq) if name == "decision_id" else encoded[name]
        self.batch.append(record)
        return frame

    def flush(self):
        if self.batch:
            self.send("contextual", records=self.batch)
            self.batch = []

    def decide(self, day):
        """Offer a decision and wait for the policy's answer."""
        seen = observation(day, self.player)
        if self.seen != (seen, day):
            self.emit("view", day=day, observation=seen)
            wire = self.batch[-1]["observation"]
            if REPEAT_MAP or self.seen is None:
                pass
            elif (seen.tiles, seen.objects) == (self.seen[0].tiles, self.seen[0].objects):
                self.batch[-1]["observation"] = {name: wire[name] for name in wire if name not in ("tiles", "objects")}
            elif TILE_CHANGES and [tile.position for tile in seen.tiles] == [tile.position for tile in self.seen[0].tiles]:
                self.batch[-1]["observation"] = {name: wire[name] for name in wire if name != "tiles"} | {
                    "tile_changes": [item for item, tile, before in zip(wire["tiles"], seen.tiles, self.seen[0].tiles)
                                     if tile != before]}
            self.seen = seen, day
        offers = c.Offers.from_observation(seen, schema=PROFILE.action_schema)
        levels = (tuple((f"stack-{index}", "hero-0", 1 + (day + 3 * index + self.player) % 12) for index in range(2))
                  if HERO_THREATS else ())
        if TOWN_THREATS:
            levels += (("neutral-town", "hero-0", 1 + (day + 7 + self.player) % 12),)
        levels = levels or None
        decision = self.history.emit("decision", day=day, observation=seen, offers=offers,
                                     revision=self.history.revision + 1, hero_threats=levels)
        record = {"kind": "decision", "day": day, "decision_id": decision.seq, "revision": decision.revision}
        if REPEAT:
            record["observation"] = c.encode_frame(decision)["observation"]
        if levels is not None:
            record["hero_threats"] = [list(entry) for entry in levels]
        self.batch.append(record)
        self.flush()
        answer = json.loads(self.reader.readline())
        assert answer["type"] == "context_action" and answer["decision_id"] == decision.seq, answer
        action = c.Action(**answer["action"])
        self.history.emit("submitted", decision_seq=decision.seq, action=action)  # the policy's own frame
        self.emit("consumed", decision_seq=decision.seq, consumer="engine")
        return decision.seq


def scripted_events(day, player):
    """The map events of the ``events`` script for this seat while its turn of ``day`` ends."""
    found = []
    if player == 0 and day == 1:
        found = [c.VisibleEvent("visit", subject="guard", object_kind=54, object_subtype=0, owner="neutral"),
                 c.VisibleEvent("battle_start", side="attacker"), c.VisibleEvent("battle_complete", won=True)]
    if player == 0 and day == 2:
        found = [c.VisibleEvent("visit", subject="town-blue", object_kind=98, object_subtype=0, owner="opponent")]
    if player == 1 and day == 2:
        found = [c.VisibleEvent("battle_start", side="defender"), c.VisibleEvent("battle_complete", won=False)]
    if DEFEATS and (player, day) in ((1, 1), (0, 3)):  # a neutral stack the seat's hero attacks and loses to
        found += [c.VisibleEvent("visit", subject="stack", object_kind=54, object_subtype=7, owner="neutral"),
                  c.VisibleEvent("battle_start", side="attacker"), c.VisibleEvent("battle_complete", won=False)]
    if PICKUPS:
        def visit(subject, kind, owner, subtype=0):
            return c.VisibleEvent("visit", subject=subject, object_kind=kind, object_subtype=subtype, owner=owner)
        if (player, day) == (0, 1):
            found += [visit("pile-ore", 79, "neutral", 2), visit("chest", 101, "neutral")]
        elif (player, day) == (0, 2):
            found = [visit("sawmill", 53, "neutral")] + found
        elif (player, day) == (1, 1):
            found += [visit("ore-pit", 53, "neutral", 2), c.VisibleEvent("battle_start", side="attacker"),
                      c.VisibleEvent("battle_complete", won=False)]
        elif (player, day) == (1, 2):
            found += [visit("own-mine", 53, "self"), visit("pile-wood", 79, "neutral")]
    return found


def main():
    if not (CONFIG / "settings.json").is_file() or not Path(sys.argv[sys.argv.index("--logLocation") + 1]).is_dir():
        sys.exit("Headless game start failed: no profile at " + str(CONFIG))
    if SCRIPT["end"] == "abort" or "abort_from" in SCRIPT and int(EPISODE) >= SCRIPT["abort_from"]:
        print("Headless game start failed: scripted", flush=True)
        sys.exit(134)
    if (BUILTIN is not None and (BUILTIN != "Nullkiller" or PLAYERS not in ((0,), (1,)))
            or BUILTIN is None and PLAYERS != (0, 1)):
        print("Experiment failure: Built-in evaluation requires one explicit v7/v8 ExplorerRL seat and Nullkiller",
              flush=True)
        sys.exit(134)
    if os.environ.get("EXPLORER_RL_TEACHER") == "1":
        if BUILTIN is None:
            print("Experiment failure: EXPLORER_RL_TEACHER=1 records only the built-in opponent", flush=True)
            sys.exit(134)
        record = Path(os.environ["VCMI_EXPERIMENT_DIR"]) / f"teacher-p{1 - PLAYERS[0]}.jsonl"
        record.write_text("".join(json.dumps(line, separators=(",", ":")) + "\n"
                                  for line in SCRIPT.get("teacher", ())))
    if "client_log" in SCRIPT:
        log_location = Path(sys.argv[sys.argv.index("--logLocation") + 1])
        (log_location / "VCMI_Client_log.txt").write_text("".join(line + "\n" for line in SCRIPT["client_log"]))
    seats = [Seat(player) for player in PLAYERS]
    day = 1
    while True:
        for seat in seats:  # the start of the day: before the first seat's turn
            seat.day_line(day)
        for seat in seats:
            seq = seat.decide(day)
            last = SCRIPT["end"] == "closure" and day == SCRIPT["days"] and seat.player == 1
            if last:
                seat.emit("superseded", decision_seq=seq, reason="terminal")
            else:
                seat.emit("issued", decision_seq=seq, command_index=0)
                seat.emit("acknowledged", decision_seq=seq, command_index=0, accepted=True)
                if EVENTS:
                    for event in scripted_events(day, seat.player):
                        seat.emit("event", day=day, event=event)
                        seat.battle_line(day, event)
                seat.emit("result", decision_seq=seq, result=c.Result("turn_ended", True))
            seat.flush()
        if SCRIPT["end"] == "crash" and day == 2:
            sys.exit(3)
        if SCRIPT["end"] == "hang" and day == 2:
            seats[0].reader.read()  # until the policy side closes the connection
            sys.exit(4)
        if SCRIPT["end"] != "endless" and day == SCRIPT["days"]:
            break
        day += 1
    for seat in seats:
        won = seat.player == SCRIPT["winner"]
        seat.emit("terminal", outcome="win" if won else "loss")
        seat.flush()
        print(f"Experiment player {seat.player} {'won' if won else 'lost'}. Terminal received.", flush=True)
    if BUILTIN is not None:
        for player in (0, 1):
            won = player == SCRIPT.get("native_winner", SCRIPT["winner"])
            print(f"Experiment native player {player} {'won' if won else 'lost'}. Terminal callbacks complete.",
                  flush=True)
        print("Experiment built-in evaluation complete. Ending game.", flush=True)
    else:
        print("Experiment self-play complete. Ending game.", flush=True)
    for seat in seats:
        seat.socket.shutdown(socket.SHUT_WR)


if __name__ == "__main__":
    main()
