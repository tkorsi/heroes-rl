"""Time the update by whole games on a saved batch of real games; nothing is saved.

    python tools/perf/bench_update_games.py STATE BATCH.pkl [--epochs 2] [--games-per-minibatch 20]
        [--learning-rate 3e-3] [--target-kl 0.02] [--win-discount 0.97] [--label TEXT] [--out FILE.jsonl]

It runs the GPU update, so the launch rule of AGENTS.md applies. STATE holds the checkpoint the batch was played
with (its ``latest.json``); BATCH.pkl is what a training run wrote with ``HEROES_SAVE_BATCH=FOLDER`` just before its
update: the trajectories the update is given. The update runs once, exactly as training runs it, on a copy of the
model in memory; no checkpoint and no log is written, so every run starts from the same weights.

It prints one JSON line: the update's seconds and its own timings, steps, samples, losses, the first minibatch's
check against the recorded games, this process's processor seconds and its largest resident memory. Settings that
are meant to leave the update as it is (``HEROES_SEGMENT_WINDOWS``, ``HEROES_HOST_PLAN_GB``, ``HEROES_UPDATE_QOS``)
are read from the environment as in training and copied into the line.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("state", type=lambda text: Path(text).expanduser().resolve())
    parser.add_argument("batch", type=lambda text: Path(text).expanduser().resolve())
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--games-per-minibatch", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--target-kl", type=float, default=0.02)
    parser.add_argument("--win-discount", type=float, default=0.97)
    parser.add_argument("--label")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args(arguments)

    from dataclasses import replace
    from heroes import checkpoint, priority
    from heroes.__main__ import _config
    from heroes.train import update_function
    config = _config(argparse.Namespace(state=options.state, epochs=options.epochs,
                                        games_per_minibatch=options.games_per_minibatch,
                                        learning_rate=options.learning_rate, target_kl=options.target_kl,
                                        win_discount=options.win_discount))
    config = replace(config, backend="mlx")
    update = update_function(config)
    state = checkpoint.load(checkpoint.latest(options.state), learning_rate=config.ppo.learning_rate)
    loading = time.monotonic()
    with options.batch.open("rb") as stream:
        trajectories = pickle.load(stream)
    loaded = time.monotonic() - loading
    before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.monotonic()
    steps = []
    priority.update_thread()
    report = update(state.model, state.optimizer, trajectories, config=config.ppo, generator=state.generator,
                    progress=lambda step, total: steps.append(round(time.monotonic() - started, 1)))
    seconds = time.monotonic() - started
    after = resource.getrusage(resource.RUSAGE_SELF)
    line = {"label": options.label, "batch": options.batch.name, "trajectories": len(trajectories),
            "samples": report.samples, "optimizer_steps": report.optimizer_steps, "seconds": round(seconds, 1),
            "seconds_per_million": round(seconds / (report.samples / 1e6), 2),
            "timings": {key: round(value, 1) for key, value in report.timings_seconds.items()},
            "step_times": steps,
            "cpu_user": round(after.ru_utime - before.ru_utime, 1), "cpu_system": round(after.ru_stime - before.ru_stime, 1),
            "peak_rss_gb": round(after.ru_maxrss / 2**30, 1), "load_seconds": round(loaded, 1),
            "policy_loss": report.policy_loss, "value_loss": report.value_loss, "approximate_kl": report.approximate_kl,
            "clip_fraction": report.clip_fraction, "initial_check": report.initial_check,
            "environment": {name: os.environ.get(name) for name in (
                "HEROES_SEGMENT_WINDOWS", "HEROES_HOST_PLAN_GB", "HEROES_UPDATE_QOS", "HEROES_SCAN_FRAMES")}}
    text = json.dumps(line)
    print(text)
    if options.out:
        with options.out.open("a") as stream:
            stream.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
