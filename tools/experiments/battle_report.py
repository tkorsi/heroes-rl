"""The battle-strength reading of traced runs with the engine's battle record (``nullkiller.py --trace --battles``).

    python tools/experiments/battle_report.py RUN [RUN ...] --maps DIR --creature-ids FILE [--json OUT]
    python tools/experiments/battle_report.py --smoke RUN

Fixed in the journal (2026-11-30, "Army strength at the fatal post-clearance battles: the battle record (implemented,
planned)") before any game with the record was played. It reads each run's ``plan.json``, ``games.jsonl`` and
``traces.jsonl``, the map records beside the maps in DIR (the route between the towns) and the ids of those records'
creature names (FILE).

1. *Validity.* Every planned job has its row and the summary was written; at most 2% of each policy's games failed;
   Nullkiller's engine log was read in every finished game, with no request refused as out of turn; every finished
   game's trace carries the engine's record; and the record joins the trace (``nullkiller.join_battles``) in at least
   98% of the finished games. A game whose join has a problem is left out below, and counted.
2. *Calibration* (reported, not judged). The seat's wins by the opposing side's strength over its own (the "local"
   ratio of ``nullkiller.strength_case``), against Nullkiller's heroes in the field, neutrals and at a town's walls.
   Every finished game counts here.
3. *The fatal battles.* In every game that cleared the route (``route_cleared_seq``), each later loss of a hero that
   had advanced, within D/2 of the enemy gate (on the way or at the gate), with the battle that cost it
   (``nullkiller.fatal_battles``). Pooled as before: the two games of a placebo pair are the same setup, so only the
   usual policy's game counts. The primary set is those battles against a Nullkiller hero in the field.
4. *The reading,* on the primary set. A loss on the way or at the gate whose battle the record does not name is
   unresolved and counts in the denominator; above a third, the question is unsettled. With fewer than 10 resolved
   battles there are too few to read. Otherwise the case of more than half names the bottleneck:
   - "outgrown": army growth before advancing (economy and recruitment);
   - "outnumbered_locally": concentration and timing (the seat had the strength, but not in that hero);
   - "not_outmatched": not explained by the engine's strength figures (what they leave out, or BattleAI's play).
   With no majority the reading is mixed.
5. *Army parity at the start of days 7, 14 and 28* (reported, not judged; journal, 2026-11-30, "the daily army-parity
   record"). Per policy and day, every game's ``nullkiller.parity_outcome``, each kind counted apart: measured ahead
   or behind, won, lost or cut off before that day, failed, missing, or measured without a figure. The share at or
   above parity counts a game won before the day as a success and one lost before it as a failure; cut-off, failed
   and missing games and lines without a figure are left out of it. With two or more policies in a run, the policies
   are compared map-side by map-side on the same seeds: better, worse, the same, or left out when either game has no
   success or failure, with an exact two-sided sign test. For a turned policy, its turned games and its games in the
   usual view (the same setup as the other policy's, so a measure of the noise) are compared apart.

The exit code is 0 with a reading and 2 when the output is invalid or incomplete.

``--smoke`` checks a smoke batch before the run instead (``smoke``): exit 0 when it passed, 1 when not.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import statistics
import sys

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPOSITORY / "tools" / "experiments"), str(REPOSITORY)]
import nullkiller  # noqa: E402

BINS = (0.25, 0.5, 1, 2, 4)  # edges of the "local" ratio, the opposing side's strength over the seat's
BIN_NAMES = ("<1/4", "1/4-1/2", "1/2-1", "1-2", "2-4", ">=4")
KINDS = ("hero", "neutral", "siege", "other")
MAX_FAILED = MAX_JOIN_PROBLEMS = 0.02
MAX_UNRESOLVED = 1 / 3
MIN_RESOLVED = 10


def bin_of(ratio):
    return sum(ratio >= edge for edge in BINS)


def route_ids(game_map, maps, ids, cache={}):  # noqa: B006 - one cache per process
    if game_map not in cache:
        record = json.loads((Path(maps) / game_map).with_suffix(".json").read_text())["analysis"]
        cache[game_map] = [ids[stack["creature"]] for stack in record["route_between_towns"]["stacks"]]
    return cache[game_map]


def load(run):
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    rows = [json.loads(line) for line in (run / "games.jsonl").read_text().splitlines() if line.strip()]
    traces = {}
    if (run / "traces.jsonl").is_file():
        for line in (run / "traces.jsonl").read_text().splitlines():
            if line.strip():
                trace = json.loads(line)
                traces[trace["number"]] = trace
    return plan, rows, traces, (run / "summary.json").is_file()


def validity(run, plan, rows, traces, summary, joins):
    """The problems that make a run invalid, each as a line; empty when it is valid."""
    problems = []
    spec = plan["spec"]
    if not (spec.get("trace") and spec.get("battles")):
        problems.append(f"{run}: not run with --trace --battles")
    if not summary:
        problems.append(f"{run}: no summary.json (the run did not finish)")
    if collections.Counter(row.get("number") for row in rows) != collections.Counter(job["number"] for job in plan["jobs"]):
        problems.append(f"{run}: {len(rows)} rows for {len(plan['jobs'])} planned jobs")
    for policy in sorted({job["policy"] for job in plan["jobs"]}):
        games = [row for row in rows if row["policy"] == policy]
        failed = sum(row["result"] == "failed" for row in games)
        if games and failed > MAX_FAILED * len(games):
            problems.append(f"{run}: {failed} of {len(games)} games of {policy} failed")
    finished = [row for row in rows if row["result"] != "failed"]
    unread = sum(not row.get("opponent_turns") for row in finished)
    refused = sum((row.get("opponent_turns") or {}).get("refused", 0) for row in finished)
    if unread or refused:
        problems.append(f"{run}: Nullkiller's log unread in {unread} finished games, {refused} requests refused")
    unrecorded = sum(traces.get(row["number"], {}).get("battles") is None for row in finished)
    if unrecorded:
        problems.append(f"{run}: {unrecorded} finished games without the engine's battle record")
    bad = sum(bool(joins[row["number"]][1]) for row in finished if row["number"] in joins)
    if bad > MAX_JOIN_PROBLEMS * max(1, len(finished)):
        problems.append(f"{run}: the record does not join the trace in {bad} of {len(finished)} finished games")
    return problems


SUCCESS, FAILURE = ("ahead", "won_before"), ("behind", "lost_before")  # parity outcomes that count in the share


def sign_test(better, worse):
    """The exact two-sided binomial test of ``better`` against ``worse`` at one half, or None without either."""
    total = better + worse
    if not total:
        return None
    tail = sum(math.comb(total, k) for k in range(min(better, worse) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def parity_table(games, out):
    """Per policy and day: every kind of outcome apart, the share at or above parity and the median ratio measured."""
    for policy in sorted({game["policy"] for game in games}):
        group = [game for game in games if game["policy"] == policy]
        out(f"  {policy} ({len(group)} games)")
        for day in nullkiller.PARITY_DAYS:
            outcomes = collections.Counter(game["parity"][day][0] for game in group)
            counted = sum(outcomes[kind] for kind in SUCCESS + FAILURE)
            ratios = [game["parity"][day][1] for game in group if game["parity"][day][1] is not None]
            median = f", median ratio measured {statistics.median(ratios):.2f}" if ratios else ""
            kinds = ", ".join(f"{kind.replace('_', ' ')} {outcomes[kind]}" for kind in nullkiller.PARITY_OUTCOMES)
            out(f"    day {day:2}: {kinds} | at or above parity "
                f"{share(sum(outcomes[kind] for kind in SUCCESS), counted)}{median}")


def parity_pairs(games, first, second, day, turned_policies=()):
    """``first`` against ``second`` at the start of ``day``, map-side by map-side within each run: {group: counts}, the
    group being "all", or for a turned ``second`` "turned" and "same setup" (its games in the usual view)."""
    by_side = collections.defaultdict(dict)
    for game in games:
        by_side[(game["run"], game["map"], game["focal"])][game["policy"]] = game
    counts = collections.defaultdict(collections.Counter)
    for pair in by_side.values():
        if first not in pair or second not in pair:
            continue
        group = "all" if second not in turned_policies else ("turned" if pair[second]["turned"] else "same setup")
        a, b = pair[first]["parity"][day][0], pair[second]["parity"][day][0]
        if a not in SUCCESS + FAILURE or b not in SUCCESS + FAILURE:
            counts[group]["left out"] += 1
        elif (a in SUCCESS) == (b in SUCCESS):
            counts[group]["same"] += 1
        else:
            counts[group][f"{first} better" if a in SUCCESS else f"{second} better"] += 1
    return counts


def pooled(row, spec):
    """Whether a game counts in the pooled reading: a turned policy's game shown its usual view (a placebo) does not."""
    return not (row["policy"] in spec.get("turned", ()) and not row.get("turned"))


def share(count, total):
    interval = nullkiller.wilson(count, total)
    return f"{count}/{total}" + (f" ({100 * count / total:.0f}%, 95% {interval[0]:.2f}-{interval[1]:.2f})" if total else "")


def report(runs, maps, ids, out=print):
    invalid, calibration, losses, clearances, excluded, parity = [], {}, [], [], [], []
    policies, turned_policies = [], set()
    for kind in KINDS:
        calibration[kind] = [[0, 0] for _ in BIN_NAMES]
    for index, run in enumerate(runs):
        plan, rows, traces, summary = load(run)
        spec = plan["spec"]
        joins = {number: nullkiller.join_battles(trace) for number, trace in traces.items()}
        invalid += validity(run, plan, rows, traces, summary, joins)
        turned_policies.update(spec.get("turned", ()))
        for job in plan["jobs"]:
            if job["policy"] not in policies:
                policies.append(job["policy"])
        for row in rows:  # parity: every game, a failed one too, which counts as failed
            trace = traces.get(row["number"], {})
            outcomes = {day: list(nullkiller.parity_outcome(row, trace, day)) for day in nullkiller.PARITY_DAYS}
            parity.append({"run": index, "number": row["number"], "map": row["map"], "focal": row["focal"],
                           "policy": row["policy"], "turned": bool(row.get("turned")), "result": row["result"],
                           "day": row.get("day"), "parity": outcomes})
        for row in rows:
            if row["result"] == "failed" or row["number"] not in traces:
                continue
            trace, (battles, problems) = traces[row["number"]], joins[row["number"]]
            if problems:
                excluded.append((row["number"], problems[:3]))
                continue
            for battle in battles:  # calibration: every finished game
                end, record = battle["end"], battle["record"]
                if end is None or end.get("won") is None or record is None:
                    continue
                ratio = nullkiller.strength_case(record)[1]["local"]
                if ratio is not None:
                    cell = calibration[nullkiller.opponent_kind(record)][bin_of(ratio)]
                    cell[0] += 1
                    cell[1] += bool(end["won"])
            if not pooled(row, spec):
                continue
            after = nullkiller.route_cleared_seq(trace, route_ids(row["map"], maps, ids))
            if after is None:
                continue
            clearing = next((b for b in battles if b["complete"] == after and b["record"] is not None), None)
            clearances.append({"number": row["number"], "policy": row["policy"], "turned": bool(row.get("turned")),
                               "players": None if clearing is None else nullkiller.strength_case(clearing["record"])[1]["players"],
                               "day": None if clearing is None else clearing["day"]})
            for item in nullkiller.fatal_battles(trace, after, battles):
                item = {key: value for key, value in item.items() if key != "battle"} | {
                    "number": row["number"], "policy": row["policy"], "turned": bool(row.get("turned")),
                    "side": None if item["battle"] is None else item["battle"]["side"],
                    "start": None if item["battle"] is None else item["battle"]["start"],
                    "clearance_day": next((e[1] for e in trace["events"] if e[0] == after), None)}
                losses.append(item)

    out("== Validity")
    for line in invalid or ["valid: every check passed"]:
        out("  " + line)
    out(f"  games left out for a join problem: {len(excluded)}" + "".join(f"\n    #{n}: {p}" for n, p in excluded[:10]))

    out("\n== Calibration: the seat's wins by the opposing side's strength over its own (every finished game)")
    out("  " + " " * 8 + "".join(f"{name:>14}" for name in BIN_NAMES))
    for kind in KINDS:
        out(f"  {kind:8}" + "".join(f"{f'{wins}/{total}':>14}" for total, wins in calibration[kind]))

    out(f"\n== Clearing games, pooled: {len(clearances)}")
    known = [c["players"] for c in clearances if c["players"] is not None]
    if known:
        out(f"  Nullkiller's whole army over the seat's at the clearing battle: median {statistics.median(known):.2f}, "
            f"quartiles {statistics.quantiles(known, n=4)[0]:.2f}-{statistics.quantiles(known, n=4)[2]:.2f}"
            if len(known) > 1 else f"  Nullkiller's whole army over the seat's at the clearing battle: {known[0]:.2f}")

    advanced = [item for item in losses if item["where"] in ("gate", "way")]
    unresolved = [item for item in advanced if item["case"] is None and item["opponent"] in (None, "hero")]
    primary = [item for item in advanced if item["opponent"] == "hero" and item["case"] is not None]
    out(f"\n== Losses of advanced heroes after the clearance: {len(losses)} "
        f"(on the way or at the gate {len(advanced)}, farther back {len(losses) - len(advanced)})")
    by = collections.Counter((item["where"], item["opponent"] or "no battle named") for item in losses)
    for (where, opponent), count in sorted(by.items()):
        out(f"  {where:5} {opponent:16} {count}")

    out(f"\n== The primary set: against a Nullkiller hero in the field, on the way or at the gate: {len(primary)} resolved, "
        f"{len(unresolved)} unresolved")
    for case in nullkiller.STRENGTH_CASES:
        out(f"  {case:20} {share(sum(item['case'] == case for item in primary), len(primary))}")
    for side in ("defender", "attacker"):
        group = [item for item in primary if item["side"] == side]
        out(f"  {'defended' if side == 'defender' else 'started by the seat'}: {len(group)}; "
            + ", ".join(f"{case} {sum(item['case'] == case for item in group)}" for case in nullkiller.STRENGTH_CASES))
    for name in ("local", "whole", "players", "army"):
        values = [item["ratios"][name] for item in primary if item["ratios"] and item["ratios"][name] is not None]
        if values:
            out(f"  {name:8} ratio: median {statistics.median(values):.2f}, range {min(values):.2f}-{max(values):.2f}")
    out(f"  the opposing hero seen by the seat before the battle: {sum(item['seen_before'] is not None for item in primary)}"
        f" of {len(primary)}")
    days = [item["loss"][1] - item["clearance_day"] for item in primary if item["clearance_day"] is not None]
    if days:
        out(f"  days from the clearance to the loss: median {statistics.median(days)}, range {min(days)}-{max(days)}")

    denominator = len(primary) + len(unresolved)
    if invalid:
        reading, code = "invalid output: no reading", 2
    elif denominator and len(unresolved) > MAX_UNRESOLVED * denominator:
        reading, code = f"unsettled: {len(unresolved)} of {denominator} losses unresolved", 0
    elif len(primary) < MIN_RESOLVED:
        reading, code = f"too few to read: {len(primary)} resolved battles", 0
    else:
        counts = collections.Counter(item["case"] for item in primary)
        case, count = counts.most_common(1)[0]
        names = {"outgrown": "army growth before advancing", "outnumbered_locally": "concentration and timing",
                 "not_outmatched": "not explained by the engine's strength figures"}
        reading = f"{names[case]} ({case} {count}/{len(primary)})" if count > len(primary) / 2 else "mixed: no case above half"
        code = 0
    out("\n== Army parity at the start of days 7, 14 and 28 (reported, not judged)")
    parity_table(parity, out)
    for position, first in enumerate(policies):
        for second in policies[position + 1:]:
            for day in nullkiller.PARITY_DAYS:
                for group, counts in sorted(parity_pairs(parity, first, second, day, turned_policies).items()):
                    better, worse = counts[f"{first} better"], counts[f"{second} better"]
                    test = sign_test(better, worse)
                    out(f"  day {day:2}, {first} against {second}, {group}: {first} better {better}, "
                        f"{second} better {worse}, same {counts['same']}, left out {counts['left out']}"
                        + (f" (sign test p {test:.3f})" if test is not None else ""))
    out(f"\nREADING: {reading}")
    return code, {"invalid": invalid, "excluded": excluded, "calibration": calibration, "clearances": clearances,
                  "losses": losses, "reading": reading, "parity": parity}


def smoke(run, out=print):
    """Whether a smoke batch passed: it finished with every planned game, none failed, Nullkiller had no request
    refused, a turned game was played, every game's trace carries the engine's record, the record joins the trace in
    every game, at least one battle was joined, and the record's contents were read: some start line gives both
    players' totals with a town each, and some gives every figure ``strength_case`` needs. Every game that went on past
    day 7, 14 or 28 has that day's line, with its figures; at least one day was measured; and no day line is irregular:
    each names the seat's own player and one of those days (any day in a run with ``--day-lines``), once per game."""
    plan, rows, traces, summary = load(run)
    failed = [row["number"] for row in rows if row["result"] == "failed"]
    refused = sum((row.get("opponent_turns") or {}).get("refused", 0) for row in rows)
    turned = sum(bool(row.get("turned")) for row in rows)
    unrecorded = [row["number"] for row in rows if traces.get(row["number"], {}).get("battles") is None]
    joins = {number: nullkiller.join_battles(trace) for number, trace in traces.items()}
    problems = {number: found for number, (_, found) in joins.items() if found}
    joined = sum(battle["record"] is not None for battles, _ in joins.values() for battle in battles)
    starts = [line for trace in traces.values() for line in trace.get("battles") or ()
              if line.get("kind") == "start" and not line.get("failure")]
    totals = sum(len(line.get("totals") or ()) == 2 and all((item.get("towns") or 0) >= 1 for item in line["totals"])
                 for line in starts)
    figures = sum(nullkiller.strength_case(line)[0] is not None for line in starts)
    days = collections.Counter(nullkiller.parity_outcome(row, traces.get(row["number"], {}), day)[0]
                               for row in rows for day in nullkiller.PARITY_DAYS)
    irregular = 0
    for row in rows:
        lines = [line for line in traces.get(row["number"], {}).get("battles") or () if line.get("kind") == "day"]
        seat = 0 if row["focal"] == "red" else 1
        counts = collections.Counter(line.get("day") for line in lines)
        every_day = plan["spec"].get("day_lines")  # --day-lines: a line at the start of every day
        irregular += sum(line.get("player") != seat or not (every_day or line.get("day") in nullkiller.PARITY_DAYS)
                         for line in lines)
        irregular += sum(count - 1 for count in counts.values() if count > 1)
    measured = days["ahead"] + days["behind"]
    passed = (summary and len(rows) == len(plan["jobs"]) and not failed and not refused and turned > 0 and not unrecorded
              and not problems and joined > 0 and totals > 0 and figures > 0
              and not days["missing"] and not days["no_figure"] and measured > 0 and not irregular)
    out(f"smoke: {len(rows)} of {len(plan['jobs'])} games, failed {failed}, Nullkiller refused {refused}, turned {turned}, "
        f"without a record {unrecorded}, join problems {problems}, battles joined {joined}, with both players' totals "
        f"{totals}, with every figure {figures}, days measured {measured}, missing {days['missing']}, "
        f"without a figure {days['no_figure']}, irregular day lines {irregular}: " + ("passed" if passed else "NOT passed"))
    return bool(passed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--maps", type=Path, help="the folder of the maps and their rmg.py records")
    parser.add_argument("--creature-ids", type=Path, help="JSON: creature name -> creature id")
    parser.add_argument("--json", type=Path, help="also write the per-loss details and the tables here")
    parser.add_argument("--smoke", action="store_true", help="check one smoke batch instead (exit 0 passed, 1 not)")
    arguments = parser.parse_args(argv)
    if arguments.smoke:
        if len(arguments.runs) != 1:
            parser.error("--smoke checks one batch")
        return 0 if smoke(arguments.runs[0]) else 1
    if arguments.maps is None or arguments.creature_ids is None:
        parser.error("the reading needs --maps and --creature-ids")
    ids = json.loads(arguments.creature_ids.read_text())
    code, data = report(arguments.runs, arguments.maps, ids)
    if arguments.json:
        arguments.json.write_text(json.dumps(data, indent=1, default=str) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
