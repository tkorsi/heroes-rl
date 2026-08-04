"""Seeded training games played as an actor plays them, with the processor time of the actor and of the engine.

    python tools/perf/one_game.py STATE --jobs LOG:NUMBER[,NUMBER...] --starts MIX [--copies K] [--max-days N]
        [--vcmi PATH] [--seat-relative] [--both-seats] [--stack-sizes] [--parity-bonus W --parity-scales A,B,C]
        [--defeat-penalty W] [--label TEXT] [--out FILE.jsonl]

It starts the real engine, so the launch rule of AGENTS.md applies. It trains nothing and writes only under STATE
(the games' folders, removed again) and to ``--out``.

Each job is a game of a training log (``LOG`` is a state folder's ``log.jsonl``): its engine seed, the seats' seeds,
the learner's seat and its start position, looked up in the mix ``--starts``. A game played alone is determined by
those, so a change that is meant to be exact must leave every game's ``digest`` as it was: the digest covers what
the update reads of both trajectories (decisions, log-probabilities, values, days, rewards and the arrays).
``--copies K`` plays K copies of each job at once, each in a process of its own, as K actors would: the copies must
agree, and their processor time per decision is the cost under that load. ``--max-days`` stops the games early.

Per game it prints one JSON line: status, day, decisions of each seat, wall seconds, the actor's processor seconds
(this process) and the engine's (its child), both per decision in microseconds, and the digest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _digest(game):
    import numpy as np
    sha = hashlib.sha256()

    def feed(value):
        if isinstance(value, np.ndarray):
            sha.update(str(value.dtype).encode() + str(value.shape).encode())
            sha.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, dict):
            for key in sorted(value):
                sha.update(repr(key).encode())
                feed(value[key])
        elif isinstance(value, (list, tuple)):
            sha.update(f"[{len(value)}".encode())
            for item in value:
                feed(item)
        elif hasattr(value, "__dict__") and not isinstance(value, type):
            feed({key: item for key, item in vars(value).items() if not key.startswith("_")})
        else:
            sha.update(repr(value).encode())

    for trajectory in game.trajectories:
        for name in ("decisions", "log_probs", "values", "reward", "bootstrap", "window_repeat_indices", "days",
                     "bonuses", "penalties", "guard"):
            sha.update(name.encode())
            feed(getattr(trajectory, name))
        feed(trajectory.compact)
    feed((game.status, game.reason, game.outcomes, game.day, tuple(game.choices)))
    return sha.hexdigest()[:16]


def play(arguments, job_fields, copy, queue):
    import gc
    from dataclasses import replace
    import torch
    torch.set_num_threads(1)
    gc.disable()
    from heroes import checkpoint
    from heroes.__main__ import _config
    from heroes.actor import Job
    from heroes.engine.env import Env, NativeEnv
    from heroes.train import _play_job
    config = _config(arguments)
    config = replace(config, state=Path(arguments.state) / f"one-game-{os.getpid()}", backend="mlx")
    engine = config.engine()
    from heroes.game import guard as interaction_guard
    native = (config.ppo.games_per_minibatch is not None and NativeEnv.usable(engine)
              and not interaction_guard.tour(config.guard))  # the tour: Python seats only
    env = (NativeEnv if native else Env)(engine, config.limits)
    model = checkpoint.load_model(checkpoint.latest(Path(arguments.state))).freeze()
    job = Job(**job_fields)
    before_self, before_children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    game = _play_job(env, model, job, config, lambda *_: None)
    env.close()
    wall = time.monotonic() - started
    after_self, after_children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = lambda a, b: (b.ru_utime - a.ru_utime) + (b.ru_stime - a.ru_stime)  # noqa: E731
    system = lambda a, b: b.ru_stime - a.ru_stime  # noqa: E731
    decisions = sum(game.choices)
    actor, engine_cpu = cpu(before_self, after_self), cpu(before_children, after_children)
    queue.put({"number": job.number, "copy": copy, "native_seats": native, "status": game.status, "reason": game.reason,
               "day": game.day, "choices": list(game.choices), "decisions": decisions, "seconds": round(wall, 2),
               "actor_cpu": round(actor, 2), "engine_cpu": round(engine_cpu, 2),
               "actor_system": round(system(before_self, after_self), 2),
               "engine_system": round(system(before_children, after_children), 2),
               "actor_us": round(1e6 * actor / decisions, 1) if decisions else None,
               "engine_us": round(1e6 * engine_cpu / decisions, 1) if decisions else None,
               "peak_mb": round(after_self.ru_maxrss / 2**20),
               "digest": _digest(game) if game.trajectories else None, "detail": game.detail})
    try:
        import shutil
        shutil.rmtree(config.state, ignore_errors=True)
    except OSError:
        pass
    if os.environ.get("HEROES_PROFILE_DUMP"):
        # Builds made with -fprofile-instr-generate write their counters when the process ends in the usual way;
        # a multiprocessing child does not end that way, so each instrumented library is asked to write now.
        import ctypes
        from heroes.model import fast, native as native_module
        for path in (getattr(native_module.module(), "__file__", None), getattr(fast.library(), "_name", None)):
            try:
                ctypes.CDLL(path).__llvm_profile_write_file()
            except (AttributeError, OSError, TypeError):
                pass


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("state", type=lambda text: str(Path(text).expanduser().resolve()))
    parser.add_argument("--jobs", required=True, help="LOG:NUMBER[,NUMBER...]: games of a training log")
    parser.add_argument("--starts", type=lambda text: Path(text).expanduser().resolve())
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--max-days", type=int)
    parser.add_argument("--vcmi", type=lambda text: Path(text).expanduser().resolve())
    for flag in ("--seat-relative", "--both-seats", "--stack-sizes", "--mirror-blue"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--parity-bonus", type=float)
    parser.add_argument("--parity-scales")
    parser.add_argument("--defeat-penalty", type=float)
    parser.add_argument("--games-per-minibatch", type=int, default=20)
    for name in ("--stack-moves", "--windows", "--decisions", "--reorders"):
        parser.add_argument(name, type=int)
    parser.add_argument("--useful-windows", action="store_true")
    parser.add_argument("--label")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args(arguments)
    log, _, numbers = options.jobs.rpartition(":")
    wanted = {int(number) for number in numbers.split(",") if number.strip()}
    records = {}
    with open(log) as stream:
        for line in stream:
            if line.startswith('{"event": "game"'):
                record = json.loads(line)
                if record["number"] in wanted:
                    records[record["number"]] = record
    missing = wanted - set(records)
    if missing:
        raise SystemExit(f"not in {log}: {sorted(missing)}")
    files = {}
    if options.starts is not None:
        from heroes.starts import load
        mix = load(options.starts)
        files = {name: (file, days) for name, file, days in zip(mix.names, mix.files, mix.days or [None] * len(mix.names))}
    learner_of = {"red": 0, "blue": 1}
    jobs = []
    for number in sorted(wanted):
        record = records[number]
        file, days = files.get(record.get("start"), (None, None))
        if record.get("start") is not None and record["start"] not in files:
            raise SystemExit(f"game {number} began from {record['start']}, which --starts does not list")
        limit = options.max_days if options.max_days is not None else days
        jobs.append({"number": number, "engine_seed": record["engine_seed"], "learner": learner_of[record["learner"]],
                     "policy_seeds": tuple(record["policy_seeds"]), "game_map": file, "max_days": limit})
    options.starts = None  # the jobs name their maps; the run's own mix is not drawn from
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    workers = [context.Process(target=play, args=(options, job, copy, queue))
               for job in jobs for copy in range(options.copies)]
    started = time.monotonic()
    for worker in workers:
        worker.start()
    results = [queue.get() for _ in workers]
    for worker in workers:
        worker.join()
    wall = time.monotonic() - started
    results.sort(key=lambda result: (result["number"], result["copy"]))
    out = options.out.open("a") if options.out else None
    for result in results:
        result["label"] = options.label
        line = json.dumps(result)
        print(line)
        if out:
            out.write(line + "\n")
    decisions = sum(result["decisions"] for result in results)
    actor = sum(result["actor_cpu"] for result in results)
    engine = sum(result["engine_cpu"] for result in results)
    by_job = {}
    for result in results:
        by_job.setdefault(result["number"], set()).add(result["digest"])
    summary = {"label": options.label, "games": len(results), "copies": options.copies, "wall": round(wall, 1),
               "decisions": decisions, "actor_us": round(1e6 * actor / decisions, 1) if decisions else None,
               "engine_us": round(1e6 * engine / decisions, 1) if decisions else None,
               "decisions_per_second": round(decisions / wall) if wall else None,
               "copies_agree": all(len(digests) == 1 for digests in by_job.values()),
               "digests": {number: sorted(digests, key=str) for number, digests in by_job.items()}}
    print(json.dumps({"summary": summary}))
    if out:
        out.write(json.dumps({"summary": summary}) + "\n")
        out.close()
    return 0 if all(result["status"] != "failed" for result in results) else 1


if __name__ == "__main__":
    sys.exit(main())
