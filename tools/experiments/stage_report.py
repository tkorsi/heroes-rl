"""A curriculum stage's evaluations with what the seats did on the map: wins, cutoffs, enemy-town captures, the days
of victory and of first sight of the enemy town, battles and visits, and example routes.

    python tools/experiments/stage_report.py STAGE_ROOT [--base base] [--examples 3] [--json OUT]

``STAGE_ROOT/evals/passive-*`` come from ``passive.py`` and ``STAGE_ROOT/evals/match-*`` from ``match.py``, both run
with the mechanics report (``heroes.mechanics``). Paired figures compare each policy with ``--base`` on the same seed
and color (passive) or report the arm's pair score against it (matches); intervals are 95% bootstrap intervals.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_report import interval, match, rows  # noqa: E402


def median(values):
    values = sorted(value for value in values if value is not None)
    return values[len(values) // 2] if values else None


def merged(counters):
    total = Counter()
    for counter in counters:
        total.update(counter or {})
    return dict(sorted(total.items()))


CREATURES = {0: "pikeman", 1: "halberdier", 4: "griffin", 6: "swordsman", 10: "cavalier"}


def neutral_by_creature(seats):
    """{creature: {"won": n, "lost": n}} over the seats' battles with neutral stacks."""
    table = {}
    for seat in seats:
        for _, creature, result in seat.get("neutral_battles") or ():
            entry = table.setdefault(CREATURES.get(creature, f"creature_{creature}"), {"won": 0, "lost": 0, "unknown": 0})
            entry[result] += 1
    return dict(sorted(table.items()))


def _first_route(route):
    """The route of the seat's first hero: a list (older captures) or the longest entry of a by-handle route."""
    if isinstance(route, dict):
        return max(route.values(), key=len) if route else None
    return route


def passive(folder, base, examples):
    games = rows(folder / "games.jsonl")
    plan = json.loads((folder / "plan.json").read_text())
    limit = plan["spec"]["max_days"]
    capped = lambda row: row["day"] if row.get("focal_won") else limit  # noqa: E731
    by = {}
    for row in games:
        by.setdefault(row["policy"], {})[(row["seed_index"], row["focal"])] = row
    report = {"limit": limit, "policies": {}}
    for name, items in by.items():
        entry = {}
        for color in ("red", "blue", "both"):
            chosen = [row for key, row in items.items() if color in ("both", key[1])]
            seats = [(row.get("mechanics") or {}).get(row["focal"], {}) for row in chosen]
            wins = [row["day"] for row in chosen if row.get("focal_won")]
            part = {"games": len(chosen), "wins": len(wins), "cutoffs": sum(row.get("status") == "truncated" for row in chosen),
                    "failed": sum(row.get("status") == "failed" for row in chosen), "median_win_day": median(wins),
                    "mean_capped_day": round(statistics.mean(capped(row) for row in chosen), 1) if chosen else None,
                    "games_with_enemy_town_capture": sum(seat.get("enemy_town_taken_day") is not None for seat in seats),
                    "median_first_capture_day": median(seat.get("enemy_town_taken_day") for seat in seats),
                    "median_enemy_town_seen_day": median(seat.get("enemy_town_seen_day") for seat in seats),
                    "enemy_town_never_seen": sum(seat.get("enemy_town_seen_day") is None for seat in seats),
                    "battles": merged(seat.get("battles") for seat in seats),
                    "neutral_by_creature": neutral_by_creature(seats),
                    "visits": merged(seat.get("visits") for seat in seats),
                    "built": merged(seat.get("built") for seat in seats),
                    "recruited": merged(seat.get("recruited") for seat in seats)}
            if name != base and base in by:
                common = [key for key in items if key in by[base] and color in ("both", key[1])]
                part["paired_capped_day_minus_base"] = interval([capped(items[key]) - capped(by[base][key]) for key in common])
            entry[color] = part
        won = sorted((row for row in items.values() if row.get("focal_won")), key=lambda row: (row["day"], row["number"]))
        entry["examples"] = [{"start": row.get("start"), "focal": row["focal"], "day": row["day"],
                              "town_seen_at": row.get("focal_town_seen_at"),
                              "enemy_town_seen_day": ((row.get("mechanics") or {}).get(row["focal"]) or {}).get("enemy_town_seen_day"),
                              "route": _first_route(row.get("route")),
                              # a seat shown the map mirrored (--seat-relative) sees every x as width - 1 - x
                              "mirrored": ("red", "blue").index(row["focal"]) in (row.get("mirrored") or ())}
                             for row in won[len(won) // 2: len(won) // 2 + examples]]
        report["policies"][name] = entry
    return report


def match_mechanics(folder, base):
    games = rows(folder / "games.jsonl")
    report = match(folder, base, 50)
    name = report["arm"]
    for side in (name, base):
        seats = []
        for row in games:
            mechanics = row.get("mechanics") or {}
            color = "red" if row["red"] == side else "blue"
            if mechanics.get(color):
                seats.append(mechanics[color])
        key = side if side == base else "arm_side"
        report[key].update(
            games_with_enemy_town_capture=sum(seat.get("enemy_town_taken_day") is not None for seat in seats),
            median_first_capture_day=median(seat.get("enemy_town_taken_day") for seat in seats),
            median_enemy_town_seen_day=median(seat.get("enemy_town_seen_day") for seat in seats),
            battles=merged(seat.get("battles") for seat in seats), visits=merged(seat.get("visits") for seat in seats),
            neutral_by_creature=neutral_by_creature(seats), built=merged(seat.get("built") for seat in seats),
            recruited=merged(seat.get("recruited") for seat in seats))
    report["cutoffs"] = sum(row.get("status") == "truncated" for row in games)
    report["mean_day"] = round(statistics.mean(row["day"] for row in games if row.get("status") != "failed"), 1)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--base", default="base")
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--json", type=Path)
    arguments = parser.parse_args(argv)
    evals = arguments.root / "evals"
    report = {"matches": {}, "passive": {}}
    for folder in sorted(evals.glob("match-*")):
        if (folder / "games.jsonl").exists():
            item = report["matches"][folder.name] = match_mechanics(folder, arguments.base)
            score, arm, theirs = item["pair_score"], item["arm_side"], item[arguments.base]
            print(f"{folder.name}: {item['arm']} vs {arguments.base}, {item['pairs']} pairs, score {score[0]:+.3f} "
                  f"[{score[1]:+.3f},{score[2]:+.3f}], cutoffs {item['cutoffs']}, failed {item['failed']}, mean day "
                  f"{item['mean_day']}")
            for label, side in ((item["arm"], arm), (arguments.base, theirs)):
                print(f"  {label:<6} wins {side['wins']} (red {side['wins_as_red']}, blue {side['wins_as_blue']}), "
                      f"median win day {side['median_win_day']}, games with an enemy-town capture "
                      f"{side['games_with_enemy_town_capture']} (median first {side['median_first_capture_day']}), "
                      f"enemy town seen day {side['median_enemy_town_seen_day']}")
                print(f"         neutral battles by creature {side['neutral_by_creature']}")
    for folder in sorted(evals.glob("passive*")):
        if (folder / "games.jsonl").exists():
            item = report["passive"][folder.name] = passive(folder, arguments.base, arguments.examples)
            print(f"\n{folder.name}: passive opponent, limit {item['limit']}")
            for name, entry in item["policies"].items():
                for color in ("red", "blue", "both"):
                    part = entry[color]
                    paired = part.get("paired_capped_day_minus_base")
                    text = f" vs {arguments.base} {paired[0]:+.1f} [{paired[1]:+.1f},{paired[2]:+.1f}]" if paired else ""
                    print(f"  {name:<6} {color:<5} wins {part['wins']}/{part['games']} cutoffs {part['cutoffs']} "
                          f"failed {part['failed']} median win day {part['median_win_day']} capped "
                          f"{part['mean_capped_day']}{text}; enemy town seen day {part['median_enemy_town_seen_day']} "
                          f"(never {part['enemy_town_never_seen']}), captures {part['games_with_enemy_town_capture']} "
                          f"(median day {part['median_first_capture_day']})")
                print(f"         neutral battles by creature {entry['both']['neutral_by_creature']}; "
                      f"pickups {entry['both']['visits'].get('resource:neutral', 0)}")
                for example in entry["examples"]:
                    print(f"         example {example['start']} as {example['focal']}"
                          f"{' (mirrored view)' if example.get('mirrored') else ''}: won day {example['day']}, "
                          f"enemy town seen day {example['enemy_town_seen_day']}, route {example['route']}")
    if arguments.json:
        arguments.json.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
