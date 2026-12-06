"""The gate quantities of the Nullkiller benchmark, per evaluation, with paired comparisons (read-only).

    python tools/experiments/gates.py EVAL_DIR [EVAL_DIR ...] [--reference POLICY]
        [--contrast NAME=WITH:WITHOUT,WITH:WITHOUT...] [--json OUT]

Each ``EVAL_DIR`` is a finished ``nullkiller.py`` run with ``--trace --battles``, and ``EVAL_DIR-report.json`` beside
it is its ``battle_report.py --json`` output, which holds the army parity of every game. Evaluations with the same
plan are paired by map and side.

Per policy it prints the counts the gates of the experiment tree are stated in (journal, 2026-12-03): wins, losses
and cutoffs; games with a Nullkiller town taken; games at or above Nullkiller's army at the start of days 7, 14 and
28 (a game won before that day counts, as in the battle report); games Nullkiller won before day 14; games with
anything recruited; games without a hero at the start of days 7 and 14 (where the day was reached). Then, for
``--reference``, every other policy against it measure by measure: the map-sides where only one of the two has the
measure, and the exact sign test. ``--contrast`` pools such pairs: for a setting that several pairs of policies
differ in, it sums the map-sides over the pairs and says how many pairs point each way.

A sign test over pooled pairs treats the same map-side in two pairs as two observations; read it with the count of
pairs that agree, not alone.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import sys

PARITY_DAYS = ("7", "14", "28")
AT_OR_ABOVE, BELOW = ("ahead", "won_before"), ("behind", "lost_before")
# Gate thresholds of the tree, as (measure, at least or at most, count); a gate is met when all of its lines are.
GATES = {
    "G1 alive at day 14": (("Nullkiller won before day 14", "<=", 24), ("no hero at day 7", "<=", 12),
                           ("recruited anything", ">=", 212)),
    "G2 keeps pace": (("at or above parity, day 14", ">=", 118), ("at or above parity, day 28", ">=", 118)),
    "G3 wins appear": (("won", ">=", 24), ("took a Nullkiller town", ">=", 60)),
}


def sign_test(first, second):
    """The exact two-sided binomial test of two counts at one half; None without either."""
    total = first + second
    if not total:
        return None
    return min(1.0, 2 * sum(math.comb(total, k) for k in range(min(first, second) + 1)) / 2 ** total)


def heroes_at(trace, day):
    """The focal player's heroes at the start of ``day`` from the engine's day line; None when there is none."""
    for line in trace.get("battles") or ():
        if line.get("kind") == "day" and line.get("day") == day and line.get("totals"):
            return next((total["heroes"] for total in line["totals"] if total["player"] == line["player"]), None)
    return None


def measures(game, trace, parity):
    """One game's gate measures: True, False, or None where the measure does not apply to the game."""
    mechanics = game.get("mechanics") or {}
    result = {
        "won": game["result"] == "win",
        "took a Nullkiller town": bool(game.get("enemy_town_captures")),
        "recruited anything": sum((mechanics.get("recruited_accepted") or {}).values()) > 0,
    }
    for day in PARITY_DAYS:
        state = (parity or {}).get(day, (None,))[0]
        result[f"at or above parity, day {day}"] = (state in AT_OR_ABOVE) if state in AT_OR_ABOVE + BELOW else None
    result["Nullkiller won before day 14"] = (parity or {}).get("14", (None,))[0] == "lost_before"
    for day in (7, 14):
        heroes = heroes_at(trace or {}, day)
        result[f"no hero at day {day}"] = None if heroes is None else heroes == 0
    return result


def load(folder):
    """The games of one evaluation: {(map, side): {"policy", "result", "measures"}} and its policy names."""
    folder = Path(folder)
    report = Path(str(folder).rstrip("/") + "-report.json")
    if not report.is_file():
        raise SystemExit(f"{report} is missing: run battle_report.py --json on {folder} first")
    parity = {row["number"]: row["parity"] for row in json.loads(report.read_text())["parity"]}
    traces = {}
    with (folder / "traces.jsonl").open() as stream:
        for line in stream:
            trace = json.loads(line)
            traces[trace["number"]] = trace
    games = collections.defaultdict(dict)
    with (folder / "games.jsonl").open() as stream:
        for line in stream:
            game = json.loads(line)
            games[game["policy"]][(game["map"], game["focal"])] = {
                "result": game["result"],
                "measures": measures(game, traces.get(game["number"]), parity.get(game["number"]))}
    return games


def totals(games):
    """A policy's counts: results, and for every measure the games that have it."""
    results = collections.Counter(game["result"] for game in games.values())
    counts = {"games": len(games), "wins": results["win"], "losses": results["loss"],
              "cutoffs": len(games) - results["win"] - results["loss"] - results["failed"], "failed": results["failed"]}
    for game in games.values():
        for name, value in game["measures"].items():
            counts[name] = counts.get(name, 0) + bool(value)
    return counts


def gates_met(counts):
    """{gate: True or False} from a policy's counts; G4 is wins against losses by the sign test."""
    met = {gate: all((counts.get(name, 0) >= bound) if way == ">=" else (counts.get(name, 0) <= bound)
                     for name, way, bound in lines) for gate, lines in GATES.items()}
    p = sign_test(counts["wins"], counts["losses"])
    met["G4 more wins than losses"] = counts["wins"] > counts["losses"] and p is not None and p < 0.05
    return met


def paired(first, second):
    """Measure by measure: the map-sides where only ``first`` or only ``second`` has it, among those where both apply."""
    result = {}
    for side in first.keys() & second.keys():
        a, b = first[side]["measures"], second[side]["measures"]
        for name in a:
            if a[name] is None or b.get(name) is None:
                continue
            row = result.setdefault(name, [0, 0])
            row[0] += a[name] and not b[name]
            row[1] += b[name] and not a[name]
    return result


def contrast(policies, pairs):
    """Pooled over ``pairs`` of (with, without): per measure the summed map-sides and the pairs pointing each way."""
    pooled = {}
    for with_name, without_name in pairs:
        for name, (only_with, only_without) in paired(policies[with_name], policies[without_name]).items():
            row = pooled.setdefault(name, {"with": 0, "without": 0, "pairs_with": 0, "pairs_without": 0})
            row["with"] += only_with
            row["without"] += only_without
            row["pairs_with"] += only_with > only_without
            row["pairs_without"] += only_without > only_with
    for row in pooled.values():
        row["p"] = sign_test(row["with"], row["without"])
    return pooled


def text(p):
    return "-" if p is None else f"{p:.3f}"


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("evaluations", nargs="+", type=Path)
    parser.add_argument("--reference", help="a policy every other policy is compared with")
    parser.add_argument("--contrast", action="append", default=[], metavar="NAME=WITH:WITHOUT,...",
                        help="pairs of policies that differ in one setting, pooled")
    parser.add_argument("--json", type=Path)
    options = parser.parse_args(arguments)
    policies = {}
    for folder in options.evaluations:
        for policy, games in load(folder).items():
            if policy in policies:
                raise SystemExit(f"policy {policy} appears in two evaluations")
            policies[policy] = games
    output = {"policies": {}, "against_reference": {}, "contrasts": {}}
    names = [name for name in next(iter(next(iter(policies.values())).values()))["measures"]]
    for policy, games in policies.items():
        counts = totals(games)
        met = gates_met(counts)
        output["policies"][policy] = {"counts": counts, "gates": met}
        print(f"{policy}: {counts['games']} games | wins {counts['wins']} losses {counts['losses']} cutoffs "
              f"{counts['cutoffs']} failed {counts['failed']} | " + ", ".join(f"{name} {counts.get(name, 0)}"
                                                                             for name in names if name != "won"))
        print("   gates met: " + (", ".join(gate for gate, value in met.items() if value) or "none"))
    if options.reference:
        if options.reference not in policies:
            raise SystemExit(f"--reference {options.reference} is not among {sorted(policies)}")
        for policy in policies:
            if policy == options.reference:
                continue
            rows = paired(policies[policy], policies[options.reference])
            output["against_reference"][policy] = {name: {"only_policy": a, "only_reference": b, "p": sign_test(a, b)}
                                                   for name, (a, b) in rows.items()}
            print(f"{policy} vs {options.reference}: " + "; ".join(
                f"{name} {a}/{b} (p {text(sign_test(a, b))})" for name, (a, b) in ((n, rows[n]) for n in names if n in rows)))
    for item in options.contrast:
        label, _, listed = item.partition("=")
        pairs = [tuple(pair.split(":")) for pair in listed.split(",")]
        for pair in pairs:
            if len(pair) != 2 or pair[0] not in policies or pair[1] not in policies:
                raise SystemExit(f"--contrast {item}: {':'.join(pair)} is not a pair of the policies read")
        rows = contrast(policies, pairs)
        output["contrasts"][label] = rows
        print(f"{label}, {len(pairs)} pairs pooled (map-sides with it only / without it only; pairs pointing each way):")
        for name in names:
            if name in rows:
                row = rows[name]
                print(f"   {name}: {row['with']}/{row['without']} (p {text(row['p'])}); pairs {row['pairs_with']}/"
                      f"{row['pairs_without']}")
    if options.json:
        options.json.write_text(json.dumps(output, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
