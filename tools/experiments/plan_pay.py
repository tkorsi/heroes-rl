"""What a bonus plan would have paid the seats of a stage's arms, round by round, from the logged armies (read-only).

    python tools/experiments/plan_pay.py ROOT --parent-updates 2096 --plan-of ARM_OR_LOG [--part NAME=DAY,DAY,...]
        [--early 1-2] [--late 7-12] [--starts nk-] [--json OUT]

``ROOT/arms/<ARM>/log.jsonl`` are the arms' training logs, read as ``training_readout.py`` reads them. The plan is
that of the arm ``--plan-of`` names, or of the training log it gives the path of: the bonus days, their weights and
reference armies and the army read ("whole" or "field"), as that log's last start record has them.

Per arm and round, over the trained seats of the admitted games that began from a start whose name begins with
``--starts``: the mean of what the plan would pay a seat, each bonus day's weight times min(1, own army / reference),
summed over the plan's days. A day the game did not reach gives nothing, and a winner's completion is left out: this
is what armies earn, not what wins earn. ``--part`` names some of the plan's days; each part and the rest of the plan
are then given apart beside the whole. Then each arm's mean over the early and the late rounds and its rise.

An arm paid by another plan is read by this one all the same, as far as its log keeps the plan's days: a log keeps
the arm's own bonus days and days 7, 14 and 28, with a day line every day also each week's start, and the field
armies from the version that logs them. A sum over a day the arm's log does not keep has no figure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from training_readout import SEATS, load, mean, over, show, span

ENGINE_DAYS = (7, 14, 28)  # measured in every game with the battle record
KEYS = {"whole": "parity", "field": "field"}


def plan_of(start):
    """The bonus plan of a start record: its days, their weights and reference armies, and the army it reads."""
    days = [int(day) for day in start.get("parity_days") or ENGINE_DAYS]
    weights = [float(weight) for weight in start.get("parity_weights") or ()]
    weights = weights or [float(start.get("parity_bonus") or 0.0)] * len(days)
    scales = [float(scale) for scale in start.get("parity_scales") or ()]
    if not any(weights) or len(weights) != len(days) or len(scales) != len(days) or any(not scale > 0 for scale in scales):
        raise ValueError("the start record has no bonus plan with a weight and a reference army for each bonus day")
    return {"days": days, "weights": weights, "scales": scales, "measure": start.get("parity_measure") or "whole"}


def kept_days(start):
    """The game days whose armies a run's log keeps, as a test of a day (heroes.parity.Plan.kept)."""
    own = {int(day) for day in start.get("parity_days") or ENGINE_DAYS}
    every = bool(start.get("day_lines"))
    return lambda day: day in own or day in ENGINE_DAYS or (every and day % 7 == 0)


def seat_pay(read, plan, chosen):
    """What the plan pays one seat on its days in ``chosen``, from the seat's logged armies {day: [own, other]}."""
    total = 0.0
    for day, weight, scale in zip(plan["days"], plan["weights"], plan["scales"]):
        pair = read.get(str(day)) if day in chosen else None
        if pair and pair[0] is not None:
            total += weight * min(1.0, max(0.0, pair[0]) / scale)
    return total


def round_pay(games, plan, sums, prefix):
    """One round of one arm: the seats read and, per sum of ``sums`` ({name: days, or None for no figure}), the
    mean pay of a seat."""
    key = KEYS[plan["measure"]]
    reads = []
    for game in games:
        if game.get("status") == "failed" or not (game.get("start") or "").startswith(prefix):
            continue
        for seat in SEATS:
            read = (game.get(key) or {}).get(seat)
            if (game.get("parity_bonuses") or {}).get(seat) is not None and read is not None:
                reads.append(read)
    row = {"seats": len(reads)}
    for name, chosen in sums.items():
        row[name] = None if chosen is None else mean(seat_pay(read, plan, chosen) for read in reads)
    return row


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--parent-updates", type=int, required=True)
    parser.add_argument("--plan-of", required=True, metavar="ARM_OR_LOG",
                        help="the arm under ROOT, or the training log, whose bonus plan is computed for every arm")
    parser.add_argument("--part", action="append", default=[], metavar="NAME=DAY,DAY,...",
                        help="some of the plan's days, given apart; the days in no part are 'rest'")
    parser.add_argument("--early", default="1-2")
    parser.add_argument("--late", default="7-12")
    parser.add_argument("--starts", default="nk-", help="prefix of the starts whose games are read")
    parser.add_argument("--json", type=Path)
    options = parser.parse_args(arguments)
    logs = {folder.name: folder / "log.jsonl" for folder in sorted((options.root / "arms").iterdir())
            if (folder / "log.jsonl").is_file()}
    source = logs.get(options.plan_of) or Path(options.plan_of)
    if not source.is_file():
        raise SystemExit(f"--plan-of {options.plan_of}: neither an arm of {options.root} nor a training log")
    starts = load(source)[0]
    try:
        plan = plan_of(starts[-1] if starts else {})
    except ValueError as error:
        raise SystemExit(f"--plan-of {options.plan_of}: {error}")
    parts = {"whole": set(plan["days"])}
    for item in options.part:
        name, _, listed = item.partition("=")
        try:
            days = {int(day) for day in listed.split(",")}
        except ValueError:
            days = set()
        if not name or name in parts or name == "rest" or not days or not days <= set(plan["days"]):
            raise SystemExit(f"--part {item}: a new name and some of the plan's days, comma separated")
        if any(days & other for label, other in parts.items() if label != "whole"):
            raise SystemExit(f"--part {item}: a day is in another part already")
        parts[name] = days
    if options.part:
        rest = set(plan["days"]).difference(*(days for name, days in parts.items() if name != "whole"))
        if rest:
            parts["rest"] = rest
    early, late = span(options.early), span(options.late)
    most = {name: sum(weight for day, weight in zip(plan["days"], plan["weights"]) if day in days)
            for name, days in parts.items()}
    print(f"the plan of {options.plan_of}: {len(plan['days'])} bonus days, the {plan['measure']} army; at most "
          + ", ".join(f"{name} {most[name]:.4g} ({len(days)} days)" for name, days in parts.items()))
    output = {"plan": plan, "parts": {name: sorted(days) for name, days in parts.items()}, "most": most, "arms": {}}
    for arm, path in logs.items():
        starts, games, updates, _ = load(path)
        keeps = kept_days(starts[-1] if starts else {})
        sums = {name: (days if all(keeps(day) for day in days) else None) for name, days in parts.items()}
        rows = {number - options.parent_updates: round_pay(games.get(number, []), plan, sums, options.starts)
                for number in sorted(updates)}
        lacking = [name for name, days in sums.items() if days is None]
        print(f"{arm}:" + (f" its log does not keep every day of: {', '.join(lacking)}" if lacking else ""))
        print("  round seats " + " ".join(f"{name:>8s}" for name in parts))
        for r, row in rows.items():
            print(f"  {r:5d} {row['seats']:5d} " + " ".join(f"{show(row[name], '.3f'):>8s}" for name in parts))
        rises = {}
        for name in parts:
            a, b = over(rows, early, name), over(rows, late, name)
            rises[name] = {"early": a, "late": b, "rise": None if a is None or b is None else b - a}
            print(f"  {name} over rounds {options.early}: {show(a, '.3f')}; over rounds {options.late}: {show(b, '.3f')}; "
                  f"rise {show(rises[name]['rise'], '+.3f')}")
        output["arms"][arm] = {"rounds": rows, "rises": rises}
    if options.json:
        options.json.write_text(json.dumps(output, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
