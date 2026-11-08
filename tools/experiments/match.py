"""Frozen matches between checkpoints: every seed pair is played twice with the colors swapped. No PPO.

    python tools/experiments/match.py --a NAME=PATH --b NAME=PATH --pairs 50 --seed 7 --out DIR

Game ``2i`` puts A on red and B on blue, game ``2i + 1`` the other way round, with the same engine seed and the
same sampling seed for each color. Both seats play the frozen policies as the actors of training do (native seats
where they can be had), under the training map, guard and limits unless told otherwise. With ``--starts MIX`` (a
``heroes.starts`` file) pair ``i`` is played on the mix's ``i mod n``-th position, whatever its weight; a position
without a file is ``--map``. ``games.jsonl`` gets one row per game, with what each seat met and did on the map
(``heroes.mechanics``), and ``summary.json`` the pair scores, wins by color and the days of the wins.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))


def _play(task):
    """One game in a fresh process: ``task`` names the checkpoints of each color and the seeds."""
    import gc
    import torch
    torch.set_num_threads(1)
    gc.disable()
    from heroes import actor, checkpoint
    from heroes.config import Config
    from heroes.engine.env import Env, NativeEnv
    from heroes.game import guard as interaction_guard

    spec, job = task
    config = Config()
    config = replace(config, game_map=Path(spec["map"]), vcmi=Path(spec["vcmi"]) if spec.get("vcmi") else config.vcmi,
                     limits=replace(config.limits, max_days=spec["max_days"]), mirror_blue=spec.get("mirror_blue", False),
                     seat_relative=spec.get("seat_relative", False))
    guard = spec.get("guard") or interaction_guard.VERSION
    engine = config.engine()
    native = NativeEnv.usable(engine) and not interaction_guard.python_only(guard)  # tour, targets: Python seats only
    env = (NativeEnv if native else Env)(engine, config.limits)
    directory = Path(spec["work"]) / f"game-{job['number']:07d}"
    shutil.rmtree(directory, ignore_errors=True)
    started = time.monotonic()
    row = dict(job)
    if spec.get("seat_relative"):  # the players shown this game's map mirrored
        from heroes.engine.process import own_start_on_right
        row["mirrored"] = list(own_start_on_right(job.get("game_map") or spec["map"]))
    try:
        models = tuple(checkpoint.load_model(spec["checkpoints"][job[color]]).freeze() for color in ("red", "blue"))
        game = actor.play(env, models, actor.Job(job["number"], job["engine_seed"], None, tuple(job["policy_seeds"]),
                                                 game_map=job.get("game_map")),
                          directory, guard=guard, record="arrays" if native else False)
        row.update(status=game.status, reason=game.reason, outcomes=game.outcomes, day=game.day,
                   choices=list(game.choices), gold_mine_captures=game.gold_mine_captures, detail=game.detail,
                   native=native, mechanics=dict(zip(("red", "blue"), game.mechanics)) if game.mechanics else None)
    except Exception:
        row.update(status="failed", reason="evaluation_error", detail=traceback.format_exc(limit=8))
    finally:
        env.close()
        shutil.rmtree(directory, ignore_errors=True)
    row["seconds"] = round(time.monotonic() - started, 1)
    return row


def _interval(values, draws=10_000, seed=0):
    """Mean and a 95% bootstrap interval."""
    if not values:
        return None
    generator = random.Random(seed)
    means = sorted(sum(generator.choice(values) for _ in values) / len(values) for _ in range(draws))
    return {"mean": round(sum(values) / len(values), 4), "low": round(means[int(0.025 * draws)], 4),
            "high": round(means[int(0.975 * draws)], 4), "n": len(values)}


def summarize(rows, a, b):
    """Pair scores and per-checkpoint results of a finished series."""
    def result(row, name):
        if row.get("status") != "completed":
            return 0  # a day-limit draw or a failure scores nothing for either side
        color = "red" if row["red"] == name else "blue"
        return 1 if row["outcomes"][0 if color == "red" else 1] == "win" else -1

    pairs = {}
    for row in rows:
        pairs.setdefault(row["pair"], []).append(row)
    scores = [sum(result(row, a) for row in games) / 2 for games in pairs.values() if len(games) == 2]
    summary = {"a": a, "b": b, "games": len(rows), "pairs_complete": len(scores),
               "failed": sum(row.get("status") == "failed" for row in rows),
               "day_limit": sum(row.get("reason") == "game_day_limit" for row in rows),
               "action_limit": sum(row.get("reason") == "agent_action_limit" for row in rows),
               "pair_score_a": _interval(scores)}
    for name in (a, b):
        wins = [row for row in rows if result(row, name) == 1]
        days = sorted(row["day"] for row in wins)
        summary[name] = {
            "wins": len(wins), "losses": sum(result(row, name) == -1 for row in rows),
            "wins_as_red": sum(row["red"] == name for row in wins), "wins_as_blue": sum(row["blue"] == name for row in wins),
            "mean_day_of_wins": round(sum(days) / len(days), 1) if days else None,
            "median_day_of_wins": days[len(days) // 2] if days else None,
            "wins_by_day": {str(cut): sum(day <= cut for day in days) for cut in (15, 30, 45, 60, 90, 120)}}
    days = [row["day"] for row in rows if row.get("status") in ("completed", "truncated")]
    summary["mean_day"] = round(sum(days) / len(days), 1) if days else None
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="NAME=CHECKPOINT of the first side")
    parser.add_argument("--b", required=True, help="NAME=CHECKPOINT of the second side")
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--seed", type=int, required=True, help="draws the engine and sampling seeds of the pairs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--map", type=Path, default=REPOSITORY / "maps" / "hero-management-v6-36x36-gold.vmap")
    parser.add_argument("--starts", type=Path, help="a heroes.starts mix: pair i is played on its (i mod n)-th position")
    parser.add_argument("--vcmi", type=Path)
    parser.add_argument("--max-days", type=int, default=365)
    parser.add_argument("--guard", help="interaction guard name (default: the standard guard)")
    parser.add_argument("--mirror-blue", action="store_true", help="show blue the map mirrored left to right")
    parser.add_argument("--seat-relative", action="store_true",
                        help="in each game, mirror the seats whose main town stands right of the map's middle")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--first-number", type=int, default=9_000_001, help="episode id of the first game")
    arguments = parser.parse_args(argv)
    (a, a_path), (b, b_path) = (item.split("=", 1) for item in (arguments.a, arguments.b))
    if a == b:
        parser.error("the two sides need different names")
    if arguments.mirror_blue and arguments.seat_relative:
        parser.error("choose --mirror-blue or --seat-relative, not both")
    if arguments.mirror_blue or arguments.seat_relative:
        from heroes.config import Config
        config = Config()
        replace(config, game_map=arguments.map.expanduser().resolve(), mirror_blue=arguments.mirror_blue,
                seat_relative=arguments.seat_relative,
                vcmi=Path(arguments.vcmi) if arguments.vcmi else config.vcmi).engine().check()
    out = arguments.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = {"map": str(arguments.map.expanduser().resolve()), "vcmi": str(arguments.vcmi) if arguments.vcmi else None,
            "max_days": arguments.max_days, "guard": arguments.guard, "work": str(out / "work"),
            "mirror_blue": arguments.mirror_blue, "seat_relative": arguments.seat_relative,
            "checkpoints": {a: str(Path(a_path).expanduser().resolve()), b: str(Path(b_path).expanduser().resolve())}}
    positions = [(None, None)]
    if arguments.starts is not None:
        from heroes import starts as start_mix
        mix = start_mix.load(arguments.starts)
        positions = list(zip(mix.names, mix.files))
        spec["starts"] = str(arguments.starts.expanduser().resolve())
    generator = random.Random(arguments.seed)
    jobs = []
    for pair in range(arguments.pairs):
        engine_seed = generator.randrange(1, 2**31 - 1)
        seeds = [generator.getrandbits(62), generator.getrandbits(62)]
        start, game_map = positions[pair % len(positions)]
        for swap in (0, 1):
            red, blue = (a, b) if swap == 0 else (b, a)
            jobs.append({"pair": pair, "number": arguments.first_number + 2 * pair + swap, "engine_seed": engine_seed,
                         "policy_seeds": seeds, "red": red, "blue": blue,
                         **({} if start is None else {"start": start, "game_map": game_map})})
    (out / "plan.json").write_text(json.dumps({"spec": spec, "seed": arguments.seed, "jobs": jobs,
                                               "argv": sys.argv}, indent=1) + "\n")
    rows, started = [], time.monotonic()
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=min(arguments.workers, len(jobs)), maxtasksperchild=1) as pool, \
            (out / "games.jsonl").open("w") as stream:
        # The longest games are not known in advance; jobs go out in pair order.
        for row in pool.imap_unordered(_play, [(spec, job) for job in jobs]):
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            done = len(rows)
            print(f"{done}/{len(jobs)} game {row['number']} {row['red']} vs {row['blue']}: {row.get('status')} "
                  f"{row.get('outcomes')} day {row.get('day')} ({row['seconds']} s)", flush=True)
    summary = summarize(rows, a, b)
    summary["seconds"] = round(time.monotonic() - started, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    shutil.rmtree(out / "work", ignore_errors=True)


if __name__ == "__main__":
    main()
