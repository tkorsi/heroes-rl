"""What the arms of a stage did in training, round by round, with same-seed contrasts between arms (read-only).

    python tools/experiments/training_readout.py ROOT --parent-updates 2096 [--games 100] [--early 1-2] [--late 7-12]
        [--starts nk-] [--contrast NAME=WITH:WITHOUT,WITH:WITHOUT...] [--threshold 0.02]
        [--yardstick 0.5:4400,5100,15500[:field]] [--failed-allowed 0] [--json OUT]

``ROOT/arms/<ARM>/log.jsonl`` are the arms' training logs, as ``pipeline.py`` leaves them. Round ``r`` of an arm is
its update ``parent-updates + r``; its games are the ones logged for that update.

Per arm and round, over the admitted games that began from a start whose name begins with ``--starts`` (the
generated maps): the mean parity bonus paid per seat (``Q``, the quantity the reward pays for), the mean own army at
the start of days 7, 14 and 28, the share of seats that never recruited, the shares of games decided and stopped at
the day limit, the mean last day and the share of seats that saw the enemy's town; and from the update record its
KL, optimizer steps, value loss and value readout. Then each arm's mean ``Q`` over the early and the late rounds.
A second table per arm is about what its seats did with their heroes: the mean number of heroes a seat lost, the
mean number of battles with neutral stacks it fought and the share of them it lost, and, from logs that keep it, the
mean field army (the heroes' alone, without the towns' garrisons) at the start of days 7, 14 and 28. A third is
about the economy: the mean daily bonus for army growth a seat was paid (``heroes.growth``; only arms paid it), the
share of seats that built a creature dwelling, the mean number of buildings a seat built, and, from logs of an engine
that records the economy (``economy_marks``, ``heroes.economy``), the mean economy bonus paid (only arms paid it),
the mean daily income in gold and weekly growth value at the start of day 28, and the mean gold held at the start of
day 112. A fourth is about what the heroes gathered, from the tallies' visit counts: the mean number of neutral
resource piles and treasure chests a seat's heroes visited, of visits to mines no one or the opponent owned, and the
share of seats that picked up a pile by day 7; and the mean gathering bonus paid (``heroes.gathering``; only arms paid
it).

Arms that are paid on different days or by different scales cannot be compared by what they were paid. With
``--yardstick WEIGHT:SCALE7,SCALE14,SCALE28`` ``Q`` is instead computed for every arm from the logged armies: the
weight times min(1, own army / scale), summed over days 7, 14 and 28 (a day the game did not reach gives nothing),
whatever the arm's own bonus was. A third part, ``:field``, reads the field armies (the heroes' alone) instead of
the whole ones; only logs that keep them can be read so.

``--contrast`` names a setting and the pairs of arms that differ in it only and played the same job draws. For each
pair it prints the mean over the late rounds of the difference, with the setting minus without it, for ``Q`` and the
other columns; and for ``Q`` the reading fixed in the journal (2026-12-03): the setting raises the paid quantity if
every pair's difference is positive and their mean is at least ``--threshold``, and lowers it by the mirror rule.

It also checks every update: the games asked for were admitted and none failed, at least one optimizer step was
taken and counted by Adam, the first-step check passed, the weights chain from the update before, and the arm's runs
all had the same settings. Arms whose runs had the same seeds must have played the same job draws. Problems are
listed and make the exit status 1; the tables are printed either way. (Arms with different start mixes draw
different games from the same seed; they are not held to the same draws.)

A game whose engine fails is not admitted, and the trainer plays another job draw in its place. With
``--failed-allowed N`` an update with up to N such games is not a problem, and neither is a round in which two arms
of one seed differ only by the draws that failed games were replaced with: both are listed as notes instead, which
leave the exit status alone. The default, 0, keeps every failed game a problem.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

SEATS = ("red", "blue")
DAYS = ("7", "14", "28")
COLUMNS = ("Q", "army7", "army14", "army28", "field7", "field14", "field28", "heroes_lost", "fights", "fights_lost",
           "never_recruited", "decided", "day_limit", "days", "saw_town", "kl", "rate", "explained", "policy_step",
           "growth", "dwelling", "buildings", "economy", "income28", "growth28", "gold112", "piles", "mines", "pile7",
           "gathering", "lead", "army_end", "took_town")


def load(path):
    """An arm's log as (start records, {update: game records}, {update: update record}, discarded).

    A run that ended before its update (it was stopped, or the machine went down) leaves its game records in the
    log, and the next run plays the round again from its seed under new game numbers (heroes.train). Those records
    are no games of the update: they come back apart as ``discarded``, {update: game records}. The records after
    the last start that no update has closed yet are the round in flight and stay with the games."""
    starts, games, updates, discarded = [], {}, {}, {}
    waiting = []  # the game records no update record has closed yet
    with Path(path).open() as stream:
        for line in stream:
            if line.startswith('{"event": "game"'):
                waiting.append(json.loads(line))
            elif line.startswith('{"event": "update"'):
                record = json.loads(line)
                updates[record["update"]] = record
                games.setdefault(record["update"], []).extend(
                    game for game in waiting if game.get("update") == record["update"])
                waiting = [game for game in waiting if game.get("update") != record["update"]]
            elif line.startswith('{"event": "start"'):
                starts.append(json.loads(line))
                for game in waiting:  # the run before this start ended without their update
                    discarded.setdefault(game.get("update"), []).append(game)
                waiting = []
    for game in waiting:
        games.setdefault(game.get("update"), []).append(game)
    return starts, games, updates, discarded


SAME_GAME = ("status", "reason", "day", "outcomes", "parity", "field", "samples")


def played_again(discarded, games):
    """A note for a round whose first run ended without its update: how many game records are left out, and how
    many of the draws both runs finished ended the same (the same weights and seeds should give the same games)."""
    key = lambda game: (game.get("engine_seed"), tuple(game.get("policy_seeds") or ()), game.get("learner"),
                        game.get("start"))
    again = {key(game): game for game in games if game.get("status") != "failed"}
    both = [(game, again[key(game)]) for game in discarded if game.get("status") != "failed" and key(game) in again]
    same = sum(all(first.get(name) == second.get(name) for name in SAME_GAME) for first, second in both)
    return (f"a run before it ended without an update: its {len(discarded)} game records are left out and the round "
            f"was played again; {same} of the {len(both)} draws both runs finished ended the same")


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def step_scales(update, limit):
    """By what the gradient clip scaled the steps of ``update``, whose gradient norm is held to ``limit``: the
    mean factor on the policy's parameters (every one but the value head's) and on the value head's, and the share
    of steps that scaled the policy's down. One norm over all gives both the same factor; with the update's
    ``clip_groups`` each group has its own. Empty without the steps' norms."""
    steps = (update or {}).get("steps") or []
    if not steps or not limit:
        return {}
    norms = update.get("clip_groups") or [[step[-1], step[-1]] for step in steps]
    factors = [[min(1.0, limit / (norm + 1e-6)) for norm in pair] for pair in norms]
    return {"policy_step": mean(pair[0] for pair in factors), "value_step": mean(pair[1] for pair in factors),
            "policy_clipped": mean(pair[0] < 1 for pair in factors)}


def round_metrics(games, update, prefix, yardstick=None, limit=None):
    """One round of one arm: what its admitted games from ``prefix`` starts show, and its update's own figures.

    ``yardstick`` is None for ``Q`` as paid, or ``(weight, scales)`` or ``(weight, scales, measure)`` for ``Q`` from
    the logged armies of days 7, 14 and 28, the same for every arm; the measure is "whole" or "field". ``limit`` is
    the arm's gradient-norm limit, for ``step_scales``."""
    yard_key = {"whole": "parity", "field": "field"}[yardstick[2] if yardstick and len(yardstick) > 2 else "whole"]
    admitted = [game for game in games if game.get("status") != "failed"]
    chosen = [game for game in admitted if (game.get("start") or "").startswith(prefix)]
    bonuses, armies, fields, seats, grown = [], {day: [] for day in DAYS}, {day: [] for day in DAYS}, [], []
    developed, incomes, growths, golds, gathered = [], [], [], [], []
    leads, ends = [], []  # day-limit games: each seat's lead in the standing and whole army on its last measured day
    for game in chosen:
        if game.get("reason") == "game_day_limit":
            for seat in SEATS:
                measured = (game.get("parity") or {}).get(seat) or {}
                found = [(int(day), pair) for day, pair in measured.items()
                         if pair is not None and len(pair) == 2 and None not in pair]
                if found:
                    own, other = max(found)[1]
                    total = max(0, own) + max(0, other)
                    leads.append(abs((0.5 if total <= 0 else max(0, own) / total) - 0.5))
                    ends.append(own)
        for seat in SEATS:
            paid = (game.get("parity_bonuses") or {}).get(seat)
            measured = (game.get("parity") or {}).get(seat) or {}
            if paid is not None and yardstick is None:
                bonuses.append(float(paid))
            elif paid is not None:  # the seats that were trained on, by the yardstick
                weight, scales = yardstick[:2]
                read = (game.get(yard_key) or {}).get(seat)
                if read is not None:  # None: a log from before the field armies were kept
                    bonuses.append(sum(weight * min(1.0, max(0.0, read[day][0]) / scale)
                                       for day, scale in zip(DAYS, scales) if read.get(day) and read[day][0] is not None))
            for found, source in ((armies, measured), (fields, (game.get("field") or {}).get(seat) or {})):
                for day, pair in source.items():
                    if pair is not None and pair[0] is not None and day in found:
                        found[day].append(pair[0])
            mechanics = (game.get("mechanics") or {}).get(seat)
            if mechanics is not None:
                seats.append(mechanics)
            paid_growth = ((game.get("growth") or {}).get(seat) or {}).get("paid")
            if paid_growth is not None:
                grown.append(float(paid_growth))
            paid_economy = ((game.get("economy") or {}).get(seat) or {}).get("paid")
            if paid_economy is not None:
                developed.append(float(paid_economy))
            paid_gathering = ((game.get("gathering") or {}).get(seat) or {}).get("bonus")
            if paid_gathering is not None:
                gathered.append(float(paid_gathering))
            marks = ((game.get("economy_marks") or {}).get(seat) or {})
            if marks.get("28") is not None:  # [income, growth value, gold, buildings]
                incomes.append(marks["28"][0])
                growths.append(marks["28"][1])
            if marks.get("112") is not None:
                golds.append(marks["112"][2])
    readout = (update or {}).get("value_readout") or {}
    fights = [battle for seat in seats for battle in seat.get("neutral_battles") or ()]
    row = {
        "games": len(admitted), "chosen": len(chosen), "seats": len(bonuses),
        "Q": mean(bonuses),
        **{f"army{day}": mean(armies[day]) for day in DAYS},
        **{f"field{day}": mean(fields[day]) for day in DAYS},
        "heroes_lost": mean((seat.get("events") or {}).get("hero_lost", 0) for seat in seats),
        "fights": len(fights) / len(seats) if seats else None,
        "fights_lost": mean(battle[2] == "lost" for battle in fights),
        "never_recruited": mean(not seat.get("recruited") for seat in seats),
        "saw_town": mean(seat.get("enemy_town_seen_day") is not None for seat in seats),
        "took_town": mean(bool(seat.get("enemy_town_captures")) for seat in seats),
        "decided": mean(game.get("status") == "completed" for game in chosen),
        "day_limit": mean(game.get("reason") == "game_day_limit" for game in chosen),
        "days": mean(game["day"] for game in chosen),
        "growth": mean(grown),
        "dwelling": mean(any(".dwelling" in name for name in seat.get("built") or {}) for seat in seats),
        "buildings": mean(sum((seat.get("built") or {}).values()) for seat in seats),
        "economy": mean(developed), "income28": mean(incomes), "growth28": mean(growths), "gold112": mean(golds),
        "piles": mean(sum((seat.get("visits") or {}).get(kind, 0)
                          for kind in ("resource:neutral", "treasure_chest:neutral")) for seat in seats),
        "mines": mean(sum((seat.get("visits") or {}).get(kind, 0) for kind in ("mine:neutral", "mine:opponent"))
                      for seat in seats),
        "pile7": mean((seat.get("first_visit_day") or {}).get("resource:neutral", 366) <= 7 for seat in seats),
        "gathering": mean(gathered),
        "lead": mean(leads), "army_end": mean(ends),
    }
    if update:
        row.update(kl=update.get("approximate_kl"), rate=update.get("learning_rate"),
                   steps=update.get("optimizer_steps"), value_loss=update.get("value_loss"),
                   clip=update.get("clip_fraction"), samples=update.get("samples"),
                   collect_seconds=update.get("collect_seconds"), update_seconds=update.get("update_seconds"))
        for name in ("explained", "explained_to_day_14", "explained_to_day_28", "first_value_sd", "weight_to_day_28",
                     "decisions_to_day_28", "weight_in_wins", "weight_late_in_draws", "decisions_late_in_draws"):
            row[name] = readout.get(name)
        row.update(step_scales(update, limit))
    return row


def settings(start):
    """What must stay the same over an arm's runs: the update's settings, the guard and the rewards."""
    names = ("ppo", "guard", "both_seats", "seat_relative", "stack_sizes", "threat_levels", "parity_bonus",
             "parity_scales",
             "parity_days", "parity_complete", "parity_measure", "parity_weights", "day_lines", "defeat_penalty",
             "defeat_limit", "growth_bonus", "growth_scale", "economy_bonus", "economy_scales",
             "starts_file", "games",
             "games_per_update", "limits", "opponent", "frozen_opponent", "backend")
    return {name: start.get(name) for name in names}


def jobs(games):
    """The job draws of a round's games, in a fixed order."""
    return sorted((game.get("engine_seed"), tuple(game.get("policy_seeds") or ()), game.get("learner"),
                   game.get("start")) for game in games)


def admitted_jobs(games):
    """The job draws of a round's admitted games, and the number of its games that failed."""
    admitted = [game for game in games if game.get("status") != "failed"]
    return set(jobs(admitted)), len(games) - len(admitted)


def check(arm, starts, games, updates, parent, expected_games, failed_allowed=0):
    """The problems of one arm's updates and the notes on them, each as a line; no problem when every update is
    valid. An update with up to ``failed_allowed`` failed games gives a note, with more a problem."""
    problems, notes = [], []
    numbers = sorted(updates)
    if numbers != list(range(parent + 1, parent + 1 + len(numbers))):
        problems.append(f"{arm}: updates {numbers} do not follow {parent} one by one")
    first = {start["progress"]["updates"] + 1: start for start in starts if "progress" in start}
    kinds = {json.dumps(settings(start), sort_keys=True) for start in starts}
    if len(kinds) > 1:
        problems.append(f"{arm}: its runs had {len(kinds)} different settings")
    # A frozen opponent never changes: every admitted game of the arm played the same weights against it, or none.
    opponents = {game.get("opponent_weights") for number in numbers for game in games.get(number, [])
                 if game.get("status") != "failed"}
    if len(opponents) > 1:
        problems.append(f"{arm}: its games played {len(opponents)} different opponents' weights")
    previous = None
    for number in numbers:
        update, batch = updates[number], games.get(number, [])
        admitted = [game for game in batch if game.get("status") != "failed"]
        said = []
        if expected_games and update.get("games") != expected_games:
            said.append(f"{update.get('games')} games for {expected_games} asked")
        if update.get("games") != len(admitted):
            said.append(f"{len(admitted)} admitted game records for {update.get('games')} games")
        if update.get("failed") and update["failed"] <= failed_allowed:
            notes.append(f"{arm} update {number}: {update['failed']} failed games, other draws played in their place")
        elif update.get("failed"):
            said.append(f"{update['failed']} failed games")
        if not update.get("optimizer_steps"):
            said.append("no optimizer step")
        before, after = update.get("adam_steps_before"), update.get("adam_steps_after")
        if before and after and after[0] - before[0] != update.get("optimizer_steps"):
            # The one parameter allowed not to step: the window memory's weight, in an update whose games reopened no
            # empty window (the guard's tour), so that nothing reached it; every other parameter took every step.
            repeats = sum(sum((game.get("window_repeats") or {}).values()) for game in admitted)
            if (update.get("adam_unstepped") == ["window_memory.weight"] and not repeats
                    and after[-1] - before[-1] == update.get("optimizer_steps")
                    and update.get("window_memory_weight_after") == update.get("window_memory_weight_before")):
                notes.append(f"{arm} update {number}: the window memory's weight had no gradient (no game reopened an "
                             f"empty window), and Adam did not count its steps")
            else:
                said.append(f"Adam counted {after[0] - before[0]} steps for {update.get('optimizer_steps')}")
        if update.get("initial_check") is not None and not update["initial_check"].get("passed"):
            said.append("the first-step check did not pass")
        if previous is not None and update.get("weights_before") != previous:
            said.append("the weights do not chain from the update before")
        start = first.get(number)
        if start is None:
            said.append("no start record")
        elif start.get("weights") != update.get("weights_before"):
            said.append("the run started from other weights than it updated")
        if "error" in (update.get("value_readout") or {}):
            said.append(f"value readout failed: {update['value_readout']['error']}")
        previous = update.get("weights_after")
        problems.extend(f"{arm} update {number}: {text}" for text in said)
    return problems, notes


def span(text):
    first, _, last = text.partition("-")
    return range(int(first), int(last or first) + 1)


def over(rows, rounds, name):
    """The mean of a column over the given rounds that have it."""
    return mean(rows[r][name] for r in rounds if r in rows and rows[r].get(name) is not None)


def contrast(arms, pairs, rounds, threshold):
    """Per column the pairs' mean late differences; for Q the journal's reading."""
    result = {"pairs": [], "columns": {}}
    for with_name, without_name in pairs:
        common = [r for r in rounds if r in arms[with_name] and r in arms[without_name]]
        differences = {}
        for name in COLUMNS:
            values = [arms[with_name][r][name] - arms[without_name][r][name] for r in common
                      if arms[with_name][r].get(name) is not None and arms[without_name][r].get(name) is not None]
            differences[name] = mean(values)
        result["pairs"].append({"with": with_name, "without": without_name, "rounds": common,
                                "differences": differences})
    for name in COLUMNS:
        values = [pair["differences"][name] for pair in result["pairs"] if pair["differences"][name] is not None]
        result["columns"][name] = {"mean": mean(values), "positive": sum(value > 0 for value in values),
                                   "negative": sum(value < 0 for value in values), "pairs": len(values)}
    q = result["columns"]["Q"]
    complete = q["pairs"] == len(pairs) and q["pairs"] > 0
    if complete and q["positive"] == q["pairs"] and q["mean"] >= threshold:
        result["reading"] = "raises the paid quantity"
    elif complete and q["negative"] == q["pairs"] and q["mean"] <= -threshold:
        result["reading"] = "lowers the paid quantity"
    elif complete and ((q["positive"] == q["pairs"] and q["mean"] < threshold)
                       or (q["positive"] == q["pairs"] - 1 and q["mean"] >= threshold)):
        result["reading"] = "unclear in its favour: more rounds before a decision"
    else:
        result["reading"] = "no effect shown" if complete else "incomplete"
    return result


def show(value, form):
    return "-" if value is None else format(value, form)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--parent-updates", type=int, required=True)
    parser.add_argument("--games", type=int, default=100, help="games an update must have admitted (0: not checked)")
    parser.add_argument("--early", default="1-2")
    parser.add_argument("--late", default="7-12")
    parser.add_argument("--starts", default="nk-", help="prefix of the starts the game columns are read on")
    parser.add_argument("--contrast", action="append", default=[], metavar="NAME=WITH:WITHOUT,...")
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--yardstick", metavar="WEIGHT:SCALE7,SCALE14,SCALE28[:field]",
                        help="compute Q for every arm from the logged armies of days 7, 14 and 28 instead of from "
                             "what the arm was paid; with :field from the field armies")
    parser.add_argument("--failed-allowed", type=int, default=0, metavar="N",
                        help="an update with up to N failed games, each replaced by another draw, is a note and "
                             "not a problem (default 0)")
    parser.add_argument("--json", type=Path)
    options = parser.parse_args(arguments)
    early, late = span(options.early), span(options.late)
    yardstick = None
    if options.yardstick:
        weight, listed, measure = (options.yardstick.split(":") + ["whole"])[:3]
        try:
            yardstick = (float(weight), tuple(float(item) for item in listed.split(",")), measure)
        except ValueError:
            yardstick = (0.0, (), measure)
        if (len(yardstick[1]) != len(DAYS) or not yardstick[0] > 0 or any(not scale > 0 for scale in yardstick[1])
                or measure not in ("whole", "field") or options.yardstick.count(":") > 2):
            raise SystemExit("--yardstick takes a positive weight, a positive army for each of days 7, 14 and 28, "
                             "and optionally :field")
    arms, problems, notes, seeds, drawn, kinds = {}, [], [], {}, {}, {}
    for folder in sorted(path for path in (options.root / "arms").iterdir() if (path / "log.jsonl").is_file()):
        starts, games, updates, discarded = load(folder / "log.jsonl")
        arm = folder.name
        found, noted = check(arm, starts, games, updates, options.parent_updates, options.games,
                             options.failed_allowed)
        problems.extend(found)
        notes.extend(noted)
        notes.extend(f"{arm} update {number}: {played_again(batch, games.get(number, []))}"
                     for number, batch in sorted(discarded.items(), key=lambda item: item[0] or 0))
        limit = ((starts[-1] if starts else {}).get("ppo") or {}).get("max_grad_norm")
        arms[arm] = {number - options.parent_updates: round_metrics(games.get(number, []), update, options.starts,
                                                                    yardstick, limit)
                     for number, update in sorted(updates.items())}
        seeds[arm] = {start["progress"]["updates"] + 1 - options.parent_updates: start.get("seed") for start in starts
                      if "progress" in start}
        drawn[arm] = {number - options.parent_updates: admitted_jobs(games.get(number, [])) for number in updates}
        kinds[arm] = settings(starts[-1]) if starts else {}
    for arm in arms:  # arms with a round's seed and the start mix in common must have drawn the same jobs
        for other in arms:
            if arm < other and kinds[arm].get("starts_file") == kinds[other].get("starts_file"):
                for r in sorted(drawn[arm].keys() & drawn[other].keys()):
                    (mine, failed), (theirs, others_failed) = drawn[arm][r], drawn[other][r]
                    if seeds[arm].get(r) != seeds[other].get(r) or mine == theirs:
                        continue
                    # A failed game leaves its own draw out and puts another in: two draws apart for each.
                    replaced = failed + others_failed
                    if (max(failed, others_failed) <= options.failed_allowed and replaced
                            and len(mine ^ theirs) <= 2 * replaced):
                        notes.append(f"{arm} and {other} round {r}: the same seed; {len(mine ^ theirs) // 2} of their "
                                     "draws differ, where failed games were replaced")
                    else:
                        problems.append(f"{arm} and {other} round {r}: the same seed and other job draws")
    for arm, rows in arms.items():
        ppo = kinds[arm].get("ppo") or {}
        print(f"{arm}: value_trunk {ppo.get('value_trunk')} day_lambda {ppo.get('day_lambda')} learning_rate "
              f"{ppo.get('learning_rate')} clip_apart {bool(ppo.get('clip_apart'))} | guard {kinds[arm].get('guard')} | seeds "
              f"{min(seeds[arm].values(), default='-')}-{max(seeds[arm].values(), default='-')}")
        print("  round seats      Q   army 7     14     28  never rec. decided  day365   days  saw town       KL"
              "     rate steps v.loss  expl.  w<=28  w late draws")
        for r, row in rows.items():
            print(f"  {r:5d} {row['seats']:5d} {show(row['Q'], '6.3f')} {show(row['army7'], '8.0f')} "
                  f"{show(row['army14'], '6.0f')} {show(row['army28'], '6.0f')} {show(row['never_recruited'], '10.1%')} "
                  f"{show(row['decided'], '7.1%')} {show(row['day_limit'], '7.1%')} {show(row['days'], '6.1f')} "
                  f"{show(row['saw_town'], '9.1%')} {show(row.get('kl'), '8.5f')} {show(row.get('rate'), '8.1e')} "
                  f"{show(row.get('steps'), '5d')} "
                  f"{show(row.get('value_loss'), '6.4f')} {show(row.get('explained'), '6.3f')} "
                  f"{show(row.get('weight_to_day_28'), '6.3f')} {show(row.get('weight_late_in_draws'), '6.3f')}")
        # The last three: the mean factor by which the gradient clip scaled the steps' policy part and their value
        # head's, and the share of steps that scaled the policy's down (``step_scales``).
        print("  round  heroes lost  neutral fights    lost   field 7     14     28  policy step  value step  clipped")
        for r, row in rows.items():
            print(f"  {r:5d} {show(row['heroes_lost'], '12.1f')} {show(row['fights'], '15.1f')} "
                  f"{show(row['fights_lost'], '7.1%')} {show(row['field7'], '9.0f')} {show(row['field14'], '6.0f')} "
                  f"{show(row['field28'], '6.0f')} {show(row.get('policy_step'), '12.2f')} "
                  f"{show(row.get('value_step'), '11.2f')} {show(row.get('policy_clipped'), '8.0%')}")
        print("  round  growth paid  built a dwelling  buildings  economy paid  income 28  growth 28  gold 112")
        for r, row in rows.items():
            print(f"  {r:5d} {show(row['growth'], '12.3f')} {show(row['dwelling'], '17.1%')} {show(row['buildings'], '10.2f')} "
                  f"{show(row['economy'], '13.3f')} {show(row['income28'], '10.0f')} {show(row['growth28'], '10.0f')} "
                  f"{show(row['gold112'], '9.0f')}")
        print("  round  piles and chests  mine visits  a pile by day 7  gathering paid")
        for r, row in rows.items():
            print(f"  {r:5d} {show(row['piles'], '17.2f')} {show(row['mines'], '12.2f')} {show(row['pile7'], '16.1%')} "
                  f"{show(row['gathering'], '15.3f')}")
        # Day-limit games: the mean lead |share - 1/2| of a seat's standing and its whole army on its last measured
        # day (heroes.standing reads the same armies); and the share of seats that took an enemy town.
        print("  round  lead at the day limit  whole army then  took a town")
        for r, row in rows.items():
            print(f"  {r:5d} {show(row['lead'], '22.3f')} {show(row['army_end'], '16.0f')} "
                  f"{show(row['took_town'], '12.1%')}")
        a, b = over(rows, early, "Q"), over(rows, late, "Q")
        print(f"  Q over rounds {options.early}: {show(a, '.3f')}; over rounds {options.late}: {show(b, '.3f')}; rise "
              f"{show(None if a is None or b is None else b - a, '+.3f')}")
    output = {"arms": arms, "problems": problems, "notes": notes, "contrasts": {}}
    for item in options.contrast:
        label, _, listed = item.partition("=")
        pairs = [tuple(pair.split(":")) for pair in listed.split(",")]
        for pair in pairs:
            if len(pair) != 2 or pair[0] not in arms or pair[1] not in arms:
                raise SystemExit(f"--contrast {item}: {':'.join(pair)} is not a pair of the arms read")
        result = contrast(arms, pairs, late, options.threshold)
        output["contrasts"][label] = result
        print(f"{label}: mean difference over rounds {options.late}, with minus without, pair by pair")
        for pair in result["pairs"]:
            print(f"  {pair['with']} - {pair['without']} ({len(pair['rounds'])} rounds): " + ", ".join(
                f"{name} {show(pair['differences'][name], '+.4g')}" for name in COLUMNS))
        print("  all pairs: " + ", ".join(
            f"{name} {show(column['mean'], '+.4g')} ({column['positive']}+/{column['negative']}-)"
            for name, column in result["columns"].items()))
        print(f"  reading for Q (threshold {options.threshold}): {result['reading']}")
    print("validity: " + ("every update passed" if not problems else f"{len(problems)} problems")
          + (f"; {len(notes)} notes" if notes else ""))
    for line in problems + notes:
        print("  " + line)
    if options.json:
        options.json.write_text(json.dumps(output, indent=1) + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
