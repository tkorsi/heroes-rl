"""Training arms round-robin, one arm's PPO update running while the next arm plays its games.

    python tools/experiments/pipeline.py ROOT --arms A B --first 1 --last 6 --seed-base 2026130300 \
        --parent-updates 2096 --common "--seat-relative --both-seats ..." --arm A="--defeat-penalty 0.25" [--sequential]

An update needs the GPU and little else; a batch of games needs the CPUs. ``heroes train`` does one after the other,
so with one run at a time the GPU waits during the games and the CPUs during the update. Here every (round, arm)
is still its own ``heroes train GAMES`` run from ``ROOT/arms/ARM`` with seed ``seed-base + round``, exactly as
``run_stage.sh`` starts it, but the next run starts as soon as the run before it has played its games. Each arm stays
on-policy: its next run starts only after its own update was saved. ``--sequential`` starts each run when the one
before has exited, which is the old schedule under the same driver.

A run's games are played when its ``log.jsonl`` holds ``GAMES`` game records of the update that gave a trajectory
(or its "collected" record, from trainers that write one). The driver writes ``ROOT/pipeline.jsonl``: one record per
start, per batch played and per exit, with the seconds each took. A file ``ROOT/STOP`` ends the driver after the runs
in flight. It starts nothing itself beyond ``heroes train``; the caller answers for that under the launch rule.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def updates(state):
    return json.loads((state / "latest.json").read_text())["updates"]


class Run:
    """One ``heroes train`` process: an arm's round."""

    def __init__(self, arm, round_number, state, update, games, command, cwd, log, niceness=0):
        self.arm, self.round, self.state, self.update, self.games = arm, round_number, state, update, games
        self.started = time.monotonic()
        self.collected = self.exited = None
        self.offset = (state / "log.jsonl").stat().st_size if (state / "log.jsonl").exists() else 0
        self.played = 0
        self.stream = log.open("a")
        prefix = ["nice", "-n", str(niceness)] if niceness else []
        self.process = subprocess.Popen(prefix + command, cwd=cwd, stdout=self.stream, stderr=subprocess.STDOUT)

    def poll(self):
        """Read what the trainer logged since the last look; note when its games were played and when it exited."""
        path = self.state / "log.jsonl"
        if self.collected is None and path.exists():
            with path.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
            end = data.rfind(b"\n") + 1  # whole lines only
            self.offset += end
            for line in data[:end].splitlines():
                if b'"event": "collected"' in line:
                    self.played = self.games
                elif line.startswith(b'{"event": "game"') and b'"status": "failed"' not in line:
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    self.played += record.get("update") == self.update
            if self.played >= self.games:
                self.collected = time.monotonic()
        if self.exited is None and self.process.poll() is not None:
            self.exited = time.monotonic()
            self.stream.close()
            if self.collected is None:
                self.collected = self.exited
        return self


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--seed-base", type=int, required=True)
    parser.add_argument("--parent-updates", type=int, required=True)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--common", default="", help="settings of every arm, as one string")
    parser.add_argument("--arm", action="append", default=[], metavar="NAME=SETTINGS", help="an arm's own settings")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--source", type=Path, default=Path.cwd(), help="the source folder the trainers run from")
    parser.add_argument("--sequential", action="store_true", help="start a run when the one before has exited")
    parser.add_argument("--nice", type=int, default=0, help="niceness of the trainers and their actors")
    parser.add_argument("--poll", type=float, default=0.5)
    options = parser.parse_args(arguments)
    own = dict(item.split("=", 1) for item in options.arm)
    root = options.root
    (root / "logs").mkdir(parents=True, exist_ok=True)
    record = (root / "pipeline.jsonl").open("a")

    def note(event, **fields):
        record.write(json.dumps({"event": event, "time": now(), **fields}) + "\n")
        record.flush()
        print(f"{datetime.now():%F %T} {event} " + " ".join(f"{key}={value}" for key, value in fields.items()), flush=True)

    note("pipeline", arms=options.arms, first=options.first, last=options.last, seed_base=options.seed_base,
         sequential=options.sequential, source=str(options.source), common=options.common, own=own, nice=options.nice)
    last_of = {}  # arm -> its latest run
    before = None  # the run started just before
    running = []
    stopped = False

    def watch():
        for run in list(running):
            was_collected, was_exited = run.collected, run.exited
            run.poll()
            if was_collected is None and run.collected is not None and run.exited is None:
                note("collected", arm=run.arm, round=run.round, update=run.update,
                     seconds=round(run.collected - run.started, 1))
            if was_exited is None and run.exited is not None:
                note("exit", arm=run.arm, round=run.round, update=run.update, status=run.process.returncode,
                     seconds=round(run.exited - run.started, 1),
                     after_games=round(run.exited - run.collected, 1))
                running.remove(run)

    try:
        for round_number in range(options.first, options.last + 1):
            for arm in options.arms:
                state = root / "arms" / arm
                # The gate: the run before has played its games (or exited, in the old schedule), and this arm's own
                # previous run has saved its update.
                while True:
                    watch()
                    mine = last_of.get(arm)
                    gate = before is None or (before.exited is not None if options.sequential
                                              else before.collected is not None)
                    if gate and (mine is None or mine.exited is not None):
                        break
                    time.sleep(options.poll)
                if (root / "STOP").exists():
                    stopped = True
                    break
                failed = [run for run in last_of.values() if run.exited is not None and run.process.returncode]
                if failed:
                    note("stopped", reason=f"arm {failed[0].arm} round {failed[0].round} exited with "
                                           f"{failed[0].process.returncode}")
                    stopped = True
                    break
                expected = options.parent_updates + round_number - 1
                at = updates(state)
                if at != expected:
                    note("skipped", arm=arm, round=round_number, at=at, expected=expected)
                    continue
                seed = options.seed_base + round_number
                command = [options.python, "-m", "heroes", "train", str(options.games), "--state", str(state),
                           "--seed", str(seed), *shlex.split(options.common), *shlex.split(own.get(arm, ""))]
                run = Run(arm, round_number, state, expected + 1, options.games, command, options.source,
                          root / "logs" / f"{arm}.log", options.nice)
                note("start", arm=arm, round=round_number, update=expected + 1, seed=seed, pid=run.process.pid)
                running.append(run)
                last_of[arm] = before = run
            if stopped:
                break
        while running:
            watch()
            time.sleep(options.poll)
    finally:
        for run in running:  # the driver was interrupted: its trainers stop with it
            run.process.terminate()
    note("done" if not stopped else "ended early")
    return 0


if __name__ == "__main__":
    sys.exit(main())
