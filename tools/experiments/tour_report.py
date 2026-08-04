"""What the guard's tour changed in a check's games: two arms' training logs paired by job draw (read-only).

    python tools/experiments/tour_report.py TOUR_LOG CONTROL_LOG --update N [--kept DIR] [--json OUT]

Both logs are training logs (``log.jsonl`` of ``heroes train``). Over the admitted games of update N, per arm: each
seat's decisions, those that were a step of the walk (``tour_steps``), the buildings it built, the creatures it
recruited and its hero hires (``mechanics``), and the seconds per game. Per draw both arms played, the tour arm's
decisions per seat as a share of the control's. With ``--kept``, the tour arm's ``kept-games`` folder: the result
status of every action each seat resolved and the windows it was shown, counted from each game's
``engine/contextual-replay.jsonl``.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import statistics
import sys

from same_games import admitted

COLORS = ("red", "blue")


def _median(values):
    return statistics.median(values) if values else None


def seats(games):
    """One row per seat of each game: decisions, walk steps, buildings, recruits, hires."""
    rows = []
    for game in games.values():
        mechanics = game.get("mechanics") or {}
        steps = game.get("tour_steps") or {}
        for index, color in enumerate(COLORS):
            tally = mechanics.get(color) or {}
            rows.append({"decisions": game["choices"][index], "tour_steps": steps.get(color),
                         "built": sum((tally.get("built") or {}).values()),
                         "recruited": sum((tally.get("recruited") or {}).values()),
                         "hired": (tally.get("events") or {}).get("hire_hero", 0)})
    return rows


def summary(games):
    rows = seats(games)
    walked = [row["tour_steps"] for row in rows if row["tour_steps"] is not None]
    shares = [row["tour_steps"] / row["decisions"] for row in rows if row["tour_steps"] is not None and row["decisions"]]
    return {"games": len(games), "seats": len(rows),
            "decisions": _median([row["decisions"] for row in rows]),
            "tour_steps": _median(walked), "tour_share": _median(shares),
            "built": _median([row["built"] for row in rows]),
            "built_mean": statistics.mean(row["built"] for row in rows) if rows else None,
            "recruited": _median([row["recruited"] for row in rows]),
            "recruited_none": sum(1 for row in rows if not row["recruited"]),
            "hired": _median([row["hired"] for row in rows]),
            "seconds": _median([game["seconds"] for game in games.values()]),
            "days": _median([game["day"] for game in games.values()]),
            "failed": None}


def paired(tour, control):
    """Per draw both played: each seat's decisions in the tour arm as a share of the control's."""
    shares = []
    for draw in sorted(set(tour) & set(control), key=str):
        for index in range(2):
            if control[draw]["choices"][index]:
                shares.append(tour[draw]["choices"][index] / control[draw]["choices"][index])
    return {"draws": len(set(tour) & set(control)), "decision_share": _median(shares),
            "seconds_share": _median([tour[draw]["seconds"] / control[draw]["seconds"]
                                      for draw in set(tour) & set(control) if control[draw]["seconds"]])}


def kept(folder):
    """Per seat, over the kept games: result statuses of resolved actions and the windows shown (kind/panel)."""
    statuses, windows = [collections.Counter(), collections.Counter()], [collections.Counter(), collections.Counter()]
    games = 0
    for replay in sorted(Path(folder).glob("game-*/engine/contextual-replay.jsonl")):
        games += 1
        with replay.open() as lines:
            for line in lines:
                if '"contextual"' not in line:
                    continue
                record = json.loads(line)
                message = record.get("message") or {}
                if record.get("kind") != "message" or message.get("type") != "contextual":
                    continue
                player = record.get("player")
                if player not in (0, 1):
                    continue
                for item in message.get("records") or ():
                    if item.get("kind") == "result":
                        statuses[player][(item.get("result") or {}).get("status")] += 1
                    elif item.get("kind") == "context":
                        context = item.get("context") or {}
                        windows[player]["/".join(filter(None, (context.get("kind"), context.get("panel"))))] += 1
    return {"games": games, "statuses": [dict(counter.most_common()) for counter in statuses],
            "windows": [dict(counter.most_common()) for counter in windows]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tour", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("--update", type=int, required=True)
    parser.add_argument("--kept", type=Path)
    parser.add_argument("--json", type=Path)
    arguments = parser.parse_args(argv)
    tour, control = admitted(arguments.tour, arguments.update), admitted(arguments.control, arguments.update)
    report = {"update": arguments.update, "tour": summary(tour), "control": summary(control),
              "paired": paired(tour, control)}
    if arguments.kept:
        report["kept"] = kept(arguments.kept)
    for name in ("tour", "control"):
        row = report[name]
        print(f"{name}: {row['games']} admitted games, {row['seats']} seats; per seat, medians: decisions "
              f"{row['decisions']}, walk steps {row['tour_steps']} (share {row['tour_share']}), buildings {row['built']} "
              f"(mean {row['built_mean']}), creatures recruited {row['recruited']} (none in {row['recruited_none']}), "
              f"hires {row['hired']}; seconds per game {row['seconds']}, last day {row['days']}")
    pairs = report["paired"]
    print(f"paired: {pairs['draws']} draws; a seat's decisions with the tour as a share of without, median "
          f"{pairs['decision_share']}; seconds per game, median share {pairs['seconds_share']}")
    if arguments.kept:
        for player in (0, 1):
            print(f"kept, player {player}: results {report['kept']['statuses'][player]}")
            print(f"kept, player {player}: windows {report['kept']['windows'][player]}")
    if arguments.json:
        arguments.json.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
