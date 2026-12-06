"""Whole armies by game day, from the engine's start-of-day record (read-only).

    python tools/experiments/day_curve.py SOURCE [SOURCE ...] [--days 7,14,28,56] [--starts nk-] [--measure field]
        [--json OUT]

A ``SOURCE`` is a finished ``nullkiller.py`` run with ``--trace --battles`` (a folder with ``games.jsonl`` and
``traces.jsonl``) or a training log (``log.jsonl`` of ``heroes train`` with the battle record). The engine writes a
"day" line at the start of days 7, 14 and 28, or of every day when it was asked to (``nullkiller.py --day-lines``,
``heroes train --day-lines`` or bonus days of its own; a training log keeps the bonus days and each week's start).

Per source and day it prints how many games were measured and the quartiles of the whole army (every hero's total
strength and every town's garrison, VCMI's AI values). For an evaluation: the policy's and Nullkiller's, the games in
which the policy has no hero, and each side's mean number of towns. For a training log: the seats' own armies, over
the games whose start name begins with ``--starts`` (default: every game).

With ``--measure field`` the armies are the field armies instead: the heroes' total strengths alone, without the
garrisons (a training log has them from the version that logs ``field``).

The figures at a day are of the games that reached it. Against Nullkiller most games end early, so a later day's
figures describe the games the policy survived in, not all of them.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import statistics
import sys


def whole(totals):
    """A player's whole army in a day line's totals; None without a figure."""
    if not totals or totals.get("hero_total_strength") is None or totals.get("garrison_strength") is None:
        return None
    return totals["hero_total_strength"] + totals["garrison_strength"]


def field(totals):
    """A player's field army in a day line's totals: its heroes' total strengths; None without a figure."""
    if not totals or totals.get("hero_total_strength") is None:
        return None
    return totals["hero_total_strength"]


MEASURES = {"whole": whole, "field": field}


def quartiles(values):
    """(lower quartile, median, upper quartile) of ``values``, rounded to whole numbers; None without any."""
    if not values:
        return None
    if len(values) == 1:
        return (round(values[0]),) * 3
    return tuple(round(cut) for cut in statistics.quantiles(values, n=4, method="inclusive"))


def evaluation(folder, measure="whole"):
    """{policy: {day: {"own": [...], "other": [...], "heroless": n, "towns": [[own, other], ...]}}} of a benchmark run."""
    army = MEASURES[measure]
    policies = collections.defaultdict(lambda: collections.defaultdict(
        lambda: {"own": [], "other": [], "heroless": 0, "towns": []}))
    with (folder / "traces.jsonl").open() as stream:
        for text in stream:
            trace = json.loads(text)
            seen = set()
            for line in trace.get("battles") or ():
                if line.get("kind") != "day" or not line.get("totals") or line.get("day") in seen:
                    continue
                seen.add(line["day"])
                totals = {item.get("player"): item for item in line["totals"]}
                own, other = totals.get(line.get("player")), totals.get(1 - line.get("player", 0))
                if army(own) is None or army(other) is None:
                    continue
                entry = policies[trace["policy"]][line["day"]]
                entry["own"].append(army(own))
                entry["other"].append(army(other))
                entry["heroless"] += own.get("heroes") == 0
                entry["towns"].append((own.get("towns") or 0, other.get("towns") or 0))
    return policies


def training(path, prefix="", measure="whole"):
    """{day: [own army of every seat measured]} of a training log's admitted games from ``prefix`` starts."""
    key = {"whole": "parity", "field": "field"}[measure]
    days = collections.defaultdict(list)
    with path.open() as stream:
        for text in stream:
            if '"event": "game"' not in text:
                continue
            game = json.loads(text)
            if game.get("status") == "failed" or not (game.get("start") or "").startswith(prefix):
                continue
            for seat in (game.get(key) or {}).values():
                for day, pair in (seat or {}).items():
                    if pair and pair[0] is not None:
                        days[int(day)].append(pair[0])
    return days


def chosen(days, wanted):
    return sorted(day for day in days if wanted is None or day in wanted)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--days", help="the days to print, comma separated (default: every day measured)")
    parser.add_argument("--starts", default="", help="for a training log: only games whose start name begins so")
    parser.add_argument("--measure", choices=tuple(MEASURES), default="whole",
                        help="the army read: the whole one, or the field army, the heroes' alone")
    parser.add_argument("--json", type=Path)
    options = parser.parse_args(arguments)
    wanted = {int(item) for item in options.days.split(",")} if options.days else None
    output = {}
    for source in options.sources:
        if source.is_dir() and (source / "traces.jsonl").is_file():
            for policy, days in evaluation(source, options.measure).items():
                print(f"{source.name}: {policy} against Nullkiller, {options.measure} armies")
                print("   day  games   policy q1 / median / q3        Nullkiller q1 / median / q3    no hero   towns")
                rows = output.setdefault(f"{source.name}:{policy}", {})
                for day in chosen(days, wanted):
                    entry = days[day]
                    own, other = quartiles(entry["own"]), quartiles(entry["other"])
                    towns = [statistics.mean(pair[side] for pair in entry["towns"]) for side in (0, 1)]
                    rows[day] = {"games": len(entry["own"]), "policy": own, "nullkiller": other,
                                 "heroless": entry["heroless"], "towns": towns}
                    print(f"  {day:4d}  {len(entry['own']):5d}   {own[0]:7d} / {own[1]:7d} / {own[2]:7d}      "
                          f"{other[0]:7d} / {other[1]:7d} / {other[2]:7d}    {entry['heroless']:5d}   "
                          f"{towns[0]:.2f} / {towns[1]:.2f}")
        else:
            path = source / "log.jsonl" if source.is_dir() else source
            days = training(path, options.starts, options.measure)
            print(f"{path}: seats' own {options.measure} armies" + (f", starts {options.starts}*" if options.starts else ""))
            print("   day  seats   q1 / median / q3")
            rows = output.setdefault(str(path), {})
            for day in chosen(days, wanted):
                found = quartiles(days[day])
                rows[day] = {"seats": len(days[day]), "own": found}
                print(f"  {day:4d}  {len(days[day]):5d}   {found[0]:7d} / {found[1]:7d} / {found[2]:7d}")
    if options.json:
        options.json.write_text(json.dumps(output, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
