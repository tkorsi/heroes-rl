"""Learning curves of training arms that ran round-robin on the same seeds, and their differences from a control.

    python tools/experiments/arms_report.py ROOT [--control A] [--last 3] [--json OUT]

``ROOT/arms/<ARM>/log.jsonl`` are the arms' training logs. Round ``r`` of an arm is its ``r``-th update after the
common parent; its games are the ones logged for that update. Games with the same number in two arms had the same
engine and sampling seeds, so the difference of their days is paired.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random


def read(path):
    starts, games, updates = [], {}, []
    with path.open() as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record["event"] == "start":
                starts.append(record)
            elif record["event"] == "game":
                games.setdefault(record["update"], []).append(record)
            elif record["event"] == "update":
                updates.append(record)
    return starts, games, updates


def usable(rows):
    """The games an update was trained on: completed or truncated, with a trajectory (as the trainer counts them)."""
    return [row for row in rows if row["status"] in ("completed", "truncated") and row.get("training_rewards")]


def capped_day(row):
    return min(row["day"], row.get("max_days") or 365)


def interval(values, draws=4000, seed=0):
    if not values:
        return None
    generator = random.Random(seed)
    means = sorted(sum(generator.choice(values) for _ in values) / len(values) for _ in range(draws))
    return [round(sum(values) / len(values), 2), round(means[int(0.025 * draws)], 2), round(means[int(0.975 * draws)], 2)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--control", default="A")
    parser.add_argument("--last", type=int, default=3, help="rounds pooled for the final comparison")
    parser.add_argument("--parent", type=int, default=2046)
    parser.add_argument("--json", type=Path)
    arguments = parser.parse_args(argv)
    arms = {}
    for folder in sorted((arguments.root / "arms").iterdir()):
        log = folder / "log.jsonl"
        if log.exists():
            arms[folder.name] = read(log)
    report = {"arms": {}, "paired": {}}
    print(f"{'arm':<3} {'rd':>2} {'games':>5} {'mean day':>22} {'med':>4} {'<=30':>4} {'<=60':>4} {'R':>3} {'B':>3} "
          f"{'cut':>3} {'fail':>4} {'steps':>5} {'KL':>9} {'vloss':>6} {'samples':>10} {'coll s':>7} {'ppo s':>6}")
    for arm, (starts, games, updates) in arms.items():
        rows = []
        for update in updates:
            round_ = update["update"] - arguments.parent
            played = games.get(update["update"], [])
            kept = usable(played)
            days = [capped_day(row) for row in kept]
            failed = sum(row["status"] == "failed" for row in played)
            item = {"round": round_, "update": update["update"], "games": len(kept), "failed": failed,
                    "mean_day": interval(days), "median_day": sorted(days)[len(days) // 2] if days else None,
                    "by_30": sum(day <= 30 for day in days), "by_60": sum(day <= 60 for day in days),
                    "red": update["red"], "blue": update["blue"], "cutoffs": update["truncated"],
                    "steps": update["optimizer_steps"], "kl": update["approximate_kl"],
                    "value_loss": update["value_loss"], "samples": update["samples"],
                    "collect_seconds": update["collect_seconds"], "update_seconds": update["update_seconds"],
                    "step_kl_last": update["steps"][-1][3] if update.get("steps") else None}
            rows.append(item)
            mean = item["mean_day"]
            print(f"{arm:<3} {round_:>2} {item['games']:>5} {mean[0]:>8.1f} [{mean[1]:>5.1f},{mean[2]:>6.1f}] "
                  f"{item['median_day']:>4} {item['by_30']:>4} {item['by_60']:>4} {item['red']:>3} {item['blue']:>3} "
                  f"{item['cutoffs']:>3} {failed:>4} {item['steps']:>5} {item['kl']:>9.2e} {item['value_loss']:>6.3f} "
                  f"{item['samples']:>10,} {item['collect_seconds']:>7.0f} {item['update_seconds']:>6.0f}")
        report["arms"][arm] = {"settings": starts[0]["ppo"] if starts else None,
                               "both_seats": starts[0]["both_seats"] if starts else None,
                               "guard": starts[0]["guard"] if starts else None, "rounds": rows}
    control = arms.get(arguments.control)
    if control is None:
        print(f"No control arm {arguments.control}")
        return
    control_games = {round_: {row["number"]: row for row in usable(rows)}
                     for round_, rows in ((update - arguments.parent, rows) for update, rows in control[1].items())}
    print(f"\nPaired difference of game days against {arguments.control} (same game numbers = same seeds); "
          f"negative = shorter games")
    for arm, (_, games, updates) in arms.items():
        if arm == arguments.control:
            continue
        rounds = sorted(update["update"] - arguments.parent for update in updates)
        per_round, pooled = {}, []
        for round_ in rounds:
            theirs = {row["number"]: row for row in usable(games.get(arguments.parent + round_, []))}
            ours = control_games.get(round_, {})
            differences = [capped_day(theirs[number]) - capped_day(ours[number]) for number in theirs if number in ours]
            per_round[round_] = interval(differences)
            if round_ > max(rounds) - arguments.last:
                pooled.extend(differences)
        report["paired"][arm] = {"per_round": per_round, f"last_{arguments.last}_rounds": interval(pooled),
                                 "pairs_pooled": len(pooled)}
        text = "  ".join(f"r{round_}: {value[0]:+.1f} [{value[1]:+.1f},{value[2]:+.1f}]" for round_, value in per_round.items()
                         if value)
        last = interval(pooled)
        print(f"{arm}: {text}")
        if last:
            print(f"   last {arguments.last} rounds pooled ({len(pooled)} pairs): {last[0]:+.1f} [{last[1]:+.1f},{last[2]:+.1f}]")
    if arguments.json:
        arguments.json.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
