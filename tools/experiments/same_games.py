"""Whether arms that should have played the same round did: their games compared one by one (read-only).

    python tools/experiments/same_games.py REFERENCE_LOG LOG [LOG ...] --update N [--days 7,14,28] [--json OUT]

Each log is a training log (``log.jsonl`` of ``heroes train``), read as ``training_readout.py`` reads it. The
admitted games of update N in each LOG are paired with the reference's by their job draws (engine seed, sampling
seeds, learner and start). A pair is the same game when the status, the last day, the outcomes and both seats'
whole armies at the start of ``--days`` agree. Per LOG it prints the draws both logs have, the pairs that are the
same game and, for the others, how many differ in each of those; and for information the pairs that also agree in
the reason the game ended and in the number of trained decisions.

Arms that start from the same weights with the same seed play the same games whatever they are paid, so a round
played before any arm's first update should be the same in all of them. Self-play is not bit-exact across sources
and runtimes; the count says how far two stages can be read as same-seed pairs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from training_readout import SEATS, load


def draw(game):
    return (game.get("engine_seed"), tuple(game.get("policy_seeds") or ()), game.get("learner"), game.get("start"))


def admitted(path, update):
    """{job draw: game record} of the admitted games of ``update`` in a training log."""
    games = load(path)[1].get(update, [])
    return {draw(game): game for game in games if game.get("status") != "failed"}


def armies(game, days):
    """Both seats' whole armies, own and the other's, at the start of ``days``; None where the log has none."""
    parity = game.get("parity") or {}
    return [(parity.get(seat) or {}).get(str(day)) for seat in SEATS for day in days]


def compare(reference, games, days):
    """The pairs of two logs' games of one round: counts of draws, same games and what the others differ in."""
    both = sorted(reference.keys() & games.keys(), key=repr)
    differ = {"status": 0, "day": 0, "outcomes": 0, "armies": 0}
    same = further = 0
    for key in both:
        first, second = reference[key], games[key]
        found = {name: first.get(name) != second.get(name) for name in ("status", "day", "outcomes")}
        found["armies"] = armies(first, days) != armies(second, days)
        for name, value in found.items():
            differ[name] += value
        if not any(found.values()):
            same += 1
            further += all(first.get(name) == second.get(name) for name in ("reason", "samples"))
    return {"reference_games": len(reference), "games": len(games), "both": len(both), "same": same,
            "same_also_in_reason_and_decisions": further, "differ": differ}


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--days", default="7,14,28", help="the days whose whole armies are compared")
    parser.add_argument("--json", type=Path)
    options = parser.parse_args(arguments)
    days = [int(day) for day in options.days.split(",")]
    reference = admitted(options.reference, options.update)
    if not reference:
        raise SystemExit(f"{options.reference} has no admitted game of update {options.update}")
    output = {"update": options.update, "days": days, "reference": str(options.reference), "logs": {}}
    print(f"update {options.update} against {options.reference} ({len(reference)} admitted games); the same game: "
          f"status, last day, outcomes and both seats' whole armies at days {options.days}")
    for path in options.logs:
        row = compare(reference, admitted(path, options.update), days)
        output["logs"][str(path)] = row
        others = ", ".join(f"{name} {count}" for name, count in row["differ"].items() if count)
        print(f"  {path}: {row['games']} admitted games, {row['both']} of the reference's draws; the same game in "
              f"{row['same']} of {row['both']}" + (f" (differing: {others})" if others else "")
              + f"; also the same reason and trained decisions in {row['same_also_in_reason_and_decisions']}")
    if options.json:
        options.json.write_text(json.dumps(output, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
