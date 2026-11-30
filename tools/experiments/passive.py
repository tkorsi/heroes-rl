"""How fast a frozen policy takes the enemy town when the enemy does nothing. No PPO.

    python tools/experiments/passive.py --policy NAME=PATH [--policy NAME=PATH ...] --seeds 10 --seed 7 --out DIR

The focal seat plays the frozen policy; the other seat only ends its turn and answers what it must (its hero
stays where it starts, it never recruits or builds). Each seed is played with the focal policy on red and on blue,
with the same engine and sampling seeds for every policy. A game ends when the focal side wins (the passive side
has lost its town and hero), at the day limit, or at the decision limit. With ``--starts MIX`` (a ``heroes.starts``
file) seed ``i`` is played on the mix's ``i mod n``-th position, whatever its weight; a position without a file is
``--map``. ``games.jsonl`` gets a row per game, with what each seat met and did on the map (``heroes.mechanics``) and
where each focal hero began each day as the focal seat is shown it (``route``, by hero handle), and ``summary.json``
the wins and their days for each policy.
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


def _passive(offers):
    """End the turn on the map; otherwise close what is open and accept what must be answered."""
    from heroes.game import contract
    context = offers.context

    def act(kind, **args):
        return contract.Action(kind, schema=offers.schema, **args)
    if context.kind == "map":
        return act("end_turn")
    if context.kind == "dialog":
        choice = next((c for c in offers.dialog_panel.choices if c.kind in ("accept", "yes")), offers.dialog_panel.choices[0])
        return act("choose_dialog", subject=context.subject, selection=choice.ref)
    if context.kind == "capability":
        panel = offers.capability_panel
        if panel.mandatory:
            choice = panel.choices[0]
            return act(choice.kind, subject=context.subject, selection=choice.ref,
                       **({"count": 1} if choice.kind == "trade_resource" else {}))
        return act("close_capability", subject=context.subject)
    if context.kind == "stack" or context.kind == "town" and context.panel != "overview":
        return act("back", subject=context.subject)
    return act("close")


def _play(task):
    import gc
    import torch
    torch.set_num_threads(1)
    gc.disable()
    from heroes import actor, checkpoint
    from heroes.config import Config
    from heroes.engine.env import Env, Request
    from heroes.game import guard as interaction_guard

    spec, job = task
    config = Config()
    config = replace(config, game_map=Path(spec["map"]), vcmi=Path(spec["vcmi"]) if spec.get("vcmi") else config.vcmi,
                     limits=replace(config.limits, max_days=spec["max_days"], max_actions=spec["max_actions"]),
                     mirror_blue=spec.get("mirror_blue", False),
                     seat_relative=spec.get("seat_relative", False))
    guard = spec.get("guard") or interaction_guard.VERSION
    directory = Path(spec["work"]) / f"game-{job['number']:07d}"
    shutil.rmtree(directory, ignore_errors=True)
    env = Env(config.engine(), config.limits)
    focal = 0 if job["focal"] == "red" else 1
    row, started, counts, town, route, marked = dict(job), time.monotonic(), [0, 0], None, {}, None
    if spec.get("seat_relative"):  # the players shown this game's map mirrored
        from heroes.engine.process import own_start_on_right
        row["mirrored"] = list(own_start_on_right(job.get("game_map") or spec["map"]))
    try:
        model = checkpoint.load_model(spec["checkpoints"][job["policy"]]).freeze()
        seat = actor.Seat(model, job["policy_seed"], guard=guard)
        state = env.reset(directory, job["number"], job["engine_seed"], game_map=job.get("game_map"))
        while isinstance(state, Request):
            player = state.player
            if state.limit is not None:
                if player == focal:
                    seat.observe(env.received(player), state.frames[-1].seq + 1)
                state = env.stop(state.limit)
                break
            if player == focal:
                observation = state.frames[-1].observation
                if town is None and observation is not None and observation.towns:
                    town = list(observation.towns[0].position)  # as the focal seat is shown it
                if observation is not None and observation.heroes and marked != env.day:
                    marked = env.day  # where each of the focal seat's heroes began the day, by its handle
                    for hero in observation.heroes:
                        route.setdefault(hero.handle, []).append([env.day, *hero.position[:2]])
                seat.observe(env.received(player), state.frames[-1].seq + 1)
                seat.forget(env, player)
                action = seat.act()
            else:
                frame = state.frames[-1]
                action = _passive(frame.offers)
                env.forget(player, frame.seq)
            counts[player] += 1
            state = env.step(action)
        row.update(status=state.status, reason=state.reason, outcomes=state.outcomes, day=env.day,
                   choices=counts, detail=state.detail, focal_town_seen_at=town, route=route,
                   mechanics=dict(zip(("red", "blue"), env.mechanics())),
                   focal_won=bool(state.status == "completed" and state.outcomes[focal] == "win"))
    except Exception:
        row.update(status="failed", reason="evaluation_error", detail=traceback.format_exc(limit=8), focal_won=False)
    finally:
        env.close()
        shutil.rmtree(directory, ignore_errors=True)
    row["seconds"] = round(time.monotonic() - started, 1)
    return row


def summarize(rows, names, max_days):
    summary = {}
    for name in names:
        games = [row for row in rows if row["policy"] == name]
        wins = sorted(row["day"] for row in games if row.get("focal_won"))
        # Days to the win, a game without one counted at the day limit (a lower bound on its true day).
        censored = [row["day"] if row.get("focal_won") else max_days for row in games]
        summary[name] = {
            "games": len(games), "wins": len(wins), "failed": sum(row.get("status") == "failed" for row in games),
            "wins_as_red": sum(row.get("focal_won") and row["focal"] == "red" for row in games),
            "wins_as_blue": sum(row.get("focal_won") and row["focal"] == "blue" for row in games),
            "median_day_of_wins": wins[len(wins) // 2] if wins else None,
            "mean_day_capped": round(sum(censored) / len(censored), 1) if censored else None,
            "wins_by_day": {str(cut): sum(day <= cut for day in wins) for cut in (5, 10, 15, 20, 30, 45, 60, 90)}}
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", required=True, help="NAME=CHECKPOINT; repeat for each policy")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--map", type=Path, default=REPOSITORY / "maps" / "hero-management-v6-36x36-gold.vmap")
    parser.add_argument("--starts", type=Path, help="a heroes.starts mix: seed i is played on its (i mod n)-th position")
    parser.add_argument("--vcmi", type=Path)
    parser.add_argument("--max-days", type=int, default=90)
    parser.add_argument("--max-actions", type=int, default=327_680)
    parser.add_argument("--guard")
    parser.add_argument("--mirror-blue", action="store_true", help="show blue the map mirrored left to right")
    parser.add_argument("--seat-relative", action="store_true",
                        help="in each game, mirror the seats whose main town stands right of the map's middle")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--first-number", type=int, default=8_000_001)
    arguments = parser.parse_args(argv)
    policies = dict(item.split("=", 1) for item in arguments.policy)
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
            "max_days": arguments.max_days, "max_actions": arguments.max_actions, "guard": arguments.guard,
            "mirror_blue": arguments.mirror_blue, "seat_relative": arguments.seat_relative,
            "work": str(out / "work"),
            "checkpoints": {name: str(Path(path).expanduser().resolve()) for name, path in policies.items()}}
    positions = [(None, None)]
    if arguments.starts is not None:
        from heroes import starts as start_mix
        mix = start_mix.load(arguments.starts)
        positions = list(zip(mix.names, mix.files))
        spec["starts"] = str(arguments.starts.expanduser().resolve())
    generator = random.Random(arguments.seed)
    jobs, number = [], arguments.first_number
    for index in range(arguments.seeds):
        engine_seed, policy_seed = generator.randrange(1, 2**31 - 1), generator.getrandbits(62)
        start, game_map = positions[index % len(positions)]
        for focal in ("red", "blue"):
            for name in policies:
                jobs.append({"seed_index": index, "number": number, "engine_seed": engine_seed,
                             "policy_seed": policy_seed, "focal": focal, "policy": name,
                             **({} if start is None else {"start": start, "game_map": game_map})})
                number += 1
    (out / "plan.json").write_text(json.dumps({"spec": spec, "seed": arguments.seed, "jobs": jobs,
                                               "argv": sys.argv}, indent=1) + "\n")
    rows, started = [], time.monotonic()
    context = multiprocessing.get_context("spawn")
    with context.Pool(processes=min(arguments.workers, len(jobs)), maxtasksperchild=1) as pool, \
            (out / "games.jsonl").open("w") as stream:
        for row in pool.imap_unordered(_play, [(spec, job) for job in jobs]):
            rows.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            print(f"{len(rows)}/{len(jobs)} {row['policy']} as {row['focal']}: {row.get('status')} {row.get('reason')} "
                  f"day {row.get('day')} ({row['seconds']} s)", flush=True)
    summary = {"policies": summarize(rows, list(policies), arguments.max_days), "games": len(rows),
               "max_days": arguments.max_days, "seconds": round(time.monotonic() - started, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    shutil.rmtree(out / "work", ignore_errors=True)


if __name__ == "__main__":
    main()
