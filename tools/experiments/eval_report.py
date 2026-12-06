"""Results of the frozen evaluations in an experiment folder: head-to-head matches and passive-opponent games.

    python tools/experiments/eval_report.py ROOT [--base base] [--first-pairs 50] [--json OUT]

``ROOT/evals/match-*/games.jsonl`` come from ``match.py`` and ``ROOT/evals/passive*/games.jsonl`` from
``passive.py``. A match's pair score is the mean over seed pairs of the focal side's two results (win 1, loss -1,
draw or failure 0), also for its first pairs alone (the preregistered plan when a larger plan was played). The
passive games of every policy are paired with the base policy's on the same seed and color.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics


def interval(values, draws=10_000, seed=0):
    """Mean and a 95% bootstrap interval, or None without values."""
    if not values:
        return None
    generator = random.Random(seed)
    means = sorted(sum(generator.choice(values) for _ in values) / len(values) for _ in range(draws))
    return [round(sum(values) / len(values), 4), round(means[int(0.025 * draws)], 4),
            round(means[int(0.975 * draws)], 4)]


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def result(row, name):
    """1, -1 or 0 for ``name`` in a match game."""
    if row.get("status") != "completed":
        return 0
    seat = 0 if row["red"] == name else 1
    return 1 if row["outcomes"][seat] == "win" else -1


def match(folder, base, first_pairs):
    games = rows(folder / "games.jsonl")
    name = next(row["red"] if row["red"] != base else row["blue"] for row in games)
    pairs = {}
    for row in games:
        pairs.setdefault(row["pair"], []).append(row)
    complete = {pair: items for pair, items in pairs.items() if len(items) == 2}
    scores = {pair: sum(result(row, name) for row in items) / 2 for pair, items in complete.items()}
    report = {"arm": name, "games": len(games), "pairs": len(scores),
              "failed": sum(row.get("status") == "failed" for row in games),
              "draws": sum(row.get("status") == "truncated" for row in games),
              "pair_score": interval(list(scores.values())),
              f"pair_score_first_{first_pairs}": interval([score for pair, score in scores.items() if pair < first_pairs])}
    for side in (name, base):
        won = [row for row in games if result(row, side) == 1]
        days = sorted(row["day"] for row in won)
        report[side if side == base else "arm_side"] = {
            "wins": len(won), "wins_as_red": sum(row["red"] == side for row in won),
            "wins_as_blue": sum(row["blue"] == side for row in won),
            "mean_win_day": round(statistics.mean(days), 1) if days else None,
            "median_win_day": days[len(days) // 2] if days else None}
    return report


def passive(folder, base, max_days):
    games = [row for row in rows(folder / "games.jsonl")]
    plan = json.loads((folder / "plan.json").read_text())
    limit = plan["spec"]["max_days"] if max_days is None else max_days

    def capped(row):
        return row["day"] if row.get("focal_won") else limit

    by = {}
    for row in games:
        by.setdefault(row["policy"], {})[(row["seed_index"], row["focal"])] = row
    report = {}
    for name, items in by.items():
        won = sorted(row["day"] for row in items.values() if row.get("focal_won"))
        entry = {"games": len(items), "wins": len(won),
                 "wins_as_red": sum(row.get("focal_won") and row["focal"] == "red" for row in items.values()),
                 "wins_as_blue": sum(row.get("focal_won") and row["focal"] == "blue" for row in items.values()),
                 "failed": sum(row.get("status") == "failed" for row in items.values()),
                 "median_win_day": won[len(won) // 2] if won else None,
                 "mean_capped_day": round(statistics.mean(capped(row) for row in items.values()), 1)}
        if name != base and base in by:
            common = [key for key in items if key in by[base]]
            entry["paired_capped_day_minus_base"] = interval([capped(items[key]) - capped(by[base][key]) for key in common])
            entry["won_where_base_did_not"] = sum(bool(items[key].get("focal_won")) and not by[base][key].get("focal_won")
                                                  for key in common)
            entry["base_won_where_this_did_not"] = sum(not items[key].get("focal_won") and bool(by[base][key].get("focal_won"))
                                                       for key in common)
        report[name] = entry
    return {"limit": limit, "policies": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--base", default="base")
    parser.add_argument("--first-pairs", type=int, default=50)
    parser.add_argument("--json", type=Path)
    arguments = parser.parse_args(argv)
    evals = arguments.root / "evals"
    report = {"matches": [], "passive": {}}
    print(f"Head-to-head against {arguments.base}: pair score of the arm (95% interval), wins as red/blue, "
          f"mean day of wins")
    for folder in sorted(evals.glob("match-*")):
        if not (folder / "games.jsonl").exists():
            continue
        item = match(folder, arguments.base, arguments.first_pairs)
        item["folder"] = folder.name
        report["matches"].append(item)
        score, first = item["pair_score"], item[f"pair_score_first_{arguments.first_pairs}"]
        mine, theirs = item["arm_side"], item[arguments.base]
        print(f"{folder.name:<20} pairs {item['pairs']:>3}  score {score[0]:+.3f} [{score[1]:+.3f},{score[2]:+.3f}]  "
              f"first {arguments.first_pairs}: {first[0]:+.3f} [{first[1]:+.3f},{first[2]:+.3f}]  "
              f"arm {mine['wins']:>3} ({mine['wins_as_red']}/{mine['wins_as_blue']}) day {mine['mean_win_day']}  "
              f"{arguments.base} {theirs['wins']:>3} ({theirs['wins_as_red']}/{theirs['wins_as_blue']}) "
              f"day {theirs['mean_win_day']}  draws {item['draws']} failed {item['failed']}")
    for folder in sorted(evals.glob("passive*")):
        if not (folder / "games.jsonl").exists():
            continue
        item = passive(folder, arguments.base, None)
        report["passive"][folder.name] = item
        print(f"\n{folder.name}: against a passive opponent, day limit {item['limit']} (capped day: a game without "
              f"a win counts at the limit)")
        for name, entry in item["policies"].items():
            paired = entry.get("paired_capped_day_minus_base")
            text = (f"  vs {arguments.base}: capped day {paired[0]:+.1f} [{paired[1]:+.1f},{paired[2]:+.1f}], won "
                    f"{entry['won_where_base_did_not']} where it did not, lost {entry['base_won_where_this_did_not']} "
                    f"it won") if paired else ""
            print(f"  {name:<6} wins {entry['wins']:>2}/{entry['games']} (red {entry['wins_as_red']}, blue "
                  f"{entry['wins_as_blue']})  median win day {entry['median_win_day']}  mean capped day "
                  f"{entry['mean_capped_day']}{text}")
    if arguments.json:
        arguments.json.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
