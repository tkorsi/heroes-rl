"""Training arms round-robin, one arm's PPO update running while the next arm plays its games.

    python tools/experiments/pipeline.py ROOT --arms A B --first 1 --last 6 --seed-base 2026130300 \
        --parent-updates 2096 --common "--seat-relative --both-seats ..." --arm A="--defeat-penalty 0.25" [--sequential]
        [--seed-offset B=20]

An update needs the GPU and little else; a batch of games needs the CPUs. ``heroes train`` does one after the other,
so with one run at a time the GPU waits during the games and the CPUs during the update. Here every (round, arm)
is still its own ``heroes train GAMES`` run from ``ROOT/arms/ARM`` with seed ``seed-base + round``, exactly as
``run_stage.sh`` starts it, but the next run starts as soon as the run before it has played its games.
``--seed-offset ARM=N`` adds N to that arm's seeds: arms with the same offset play the same job draws, and replicate
runs get other ones. Each arm stays
on-policy: its next run starts only after its own update was saved. ``--sequential`` starts each run when the one
before has exited, which is the old schedule under the same driver.

A run's games are played when its ``log.jsonl`` holds ``GAMES`` game records of the update that gave a trajectory
(or its "collected" record, from trainers that write one). ``--start-on handed`` starts the next run earlier still,
when the run before has handed its last game to an actor: its actors then only finish what they play, and the
processors they leave idle go to the next run's games. That needs ``--slots N``, which lets all runs together play
at most N games at once (``HEROES_PLAY_SLOTS``), so the machine is never asked for more games than one run plays.

The trainers also get ``HEROES_UPDATE_LOCK`` (one update at a time on the GPU). ``--update-qos`` sets
``HEROES_UPDATE_QOS``: the update's threads go ahead of the other run's games, since the update needs little of a
processor but needs a fast one at once (``heroes/priority.py``). ``--actor-nice N`` sets ``HEROES_ACTOR_NICE``.

A run that fails stops the driver: it starts no run after it and lets the runs in flight end. One failure is not the
trainer's: a run killed by a signal after the GPU failed a command buffer (MLX's "[METAL] Command buffer execution
failed", for instance when macOS ends a long command buffer to keep the display responsive; journal, 2026-12-13)
before its update was saved. Such a run is started again at once with the same command and seed, which plays the
same games, up to ``GPU_RETRIES`` times; the training readout leaves the first run's game records apart as a round
played again. Any other failure stops the driver as before.

The driver writes ``ROOT/pipeline.jsonl``: one record per start, per batch handed out and played, per exit and per
run started again, with the seconds each took. A file ``ROOT/STOP`` ends the driver after the runs in flight. It
starts nothing itself beyond ``heroes train``; the caller answers for that under the launch rule.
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


GPU_RETRIES = 2  # times a run the GPU failed is started again
GPU_FAILURE = b"[METAL] Command buffer execution failed"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def updates(state):
    return json.loads((state / "latest.json").read_text())["updates"]


class Run:
    """One ``heroes train`` process: an arm's round."""

    def __init__(self, arm, round_number, state, update, games, command, cwd, log, environment, attempt=1):
        self.arm, self.round, self.state, self.update, self.games = arm, round_number, state, update, games
        self.arguments = (arm, round_number, state, update, games, command, cwd, log, environment)
        self.attempt = attempt
        self.started = time.monotonic()
        self.handed = self.collected = self.exited = None
        self.offset = (state / "log.jsonl").stat().st_size if (state / "log.jsonl").exists() else 0
        self.played = 0
        self.log, self.log_offset = log, log.stat().st_size if log.exists() else 0
        self.stream = log.open("a")
        self.process = subprocess.Popen(command, cwd=cwd, stdout=self.stream, stderr=subprocess.STDOUT,
                                        env=environment)

    def gpu_failed(self):
        """Whether the run was killed by a signal after the GPU failed a command buffer, before its update was saved
        (the module's description)."""
        if self.exited is None or self.process.returncode >= 0:
            return False
        try:
            if updates(self.state) != self.update - 1:
                return False
            with self.log.open("rb") as stream:
                stream.seek(self.log_offset)
                return GPU_FAILURE in stream.read()
        except (OSError, ValueError, KeyError):  # an unreadable record: not a run to start again
            return False

    def again(self):
        """The same run started again: the same command, seed and log."""
        return Run(*self.arguments, attempt=self.attempt + 1)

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
                if b'"event": "handed"' in line:
                    self.handed = self.handed or time.monotonic()
                elif b'"event": "collected"' in line:
                    self.played = self.games
                elif line.startswith(b'{"event": "game"') and b'"status": "failed"' not in line:
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    self.played += record.get("update") == self.update
            if self.played >= self.games:
                self.collected = time.monotonic()
                self.handed = self.handed or self.collected
        if self.exited is None and self.process.poll() is not None:
            self.exited = time.monotonic()
            self.stream.close()
            if self.collected is None:
                self.collected = self.exited
            self.handed = self.handed or self.collected
        return self


def seed_offsets(items, arms):
    """``NAME=N`` items as a dict; every name must be one of the arms."""
    offsets = {}
    for item in items:
        name, _, number = item.partition("=")
        if name not in arms:
            raise SystemExit(f"--seed-offset {item}: {name} is not one of the arms")
        offsets[name] = int(number)
    return offsets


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
    parser.add_argument("--seed-offset", action="append", default=[], metavar="NAME=N",
                        help="added to the seeds of that arm (default 0): replicate runs get draws of their own")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--source", type=Path, default=Path.cwd(), help="the source folder the trainers run from")
    parser.add_argument("--start-on", choices=("handed", "collected", "exit"), default="collected",
                        help="what the run before must have done: handed out its last game, played its games, exited")
    parser.add_argument("--sequential", action="store_true", help="the old schedule: the same as --start-on exit")
    parser.add_argument("--slots", type=int, default=0, help="games in play at once over all runs (0: no limit)")
    parser.add_argument("--actor-nice", type=int, default=0, help="niceness the actors add to their trainer's")
    parser.add_argument("--updates-at-once", type=int, default=1,
                        help="updates that may run on the GPU at the same time (default 1)")
    parser.add_argument("--update-qos", action="store_true",
                        help="the update's threads go ahead of other runs' games (HEROES_UPDATE_QOS)")
    parser.add_argument("--poll", type=float, default=0.5)
    options = parser.parse_args(arguments)
    if options.sequential:
        options.start_on = "exit"
    if options.start_on == "handed" and not options.slots:
        parser.error("--start-on handed needs --slots: two runs' actors would otherwise all play at once")
    own = dict(item.split("=", 1) for item in options.arm)
    offsets = seed_offsets(options.seed_offset, options.arms)
    root = options.root
    (root / "logs").mkdir(parents=True, exist_ok=True)
    record = (root / "pipeline.jsonl").open("a")
    lock = str(root / "update.lock") + (f":{options.updates_at_once}" if options.updates_at_once > 1 else "")
    environment = dict(os.environ, HEROES_UPDATE_LOCK=lock)
    if options.slots:
        environment["HEROES_PLAY_SLOTS"] = f"{root / 'slots'}:{options.slots}"
    if options.actor_nice:
        environment["HEROES_ACTOR_NICE"] = str(options.actor_nice)
    if options.update_qos:
        environment["HEROES_UPDATE_QOS"] = "1"

    def note(event, **fields):
        record.write(json.dumps({"event": event, "time": now(), **fields}) + "\n")
        record.flush()
        print(f"{datetime.now():%F %T} {event} " + " ".join(f"{key}={value}" for key, value in fields.items()), flush=True)

    note("pipeline", arms=options.arms, first=options.first, last=options.last, seed_base=options.seed_base,
         start_on=options.start_on, slots=options.slots, actor_nice=options.actor_nice,
         update_qos=options.update_qos, updates_at_once=options.updates_at_once,
         source=str(options.source), common=options.common, own=own, seed_offsets=offsets)
    last_of = {}  # arm -> its latest run
    before = None  # the run started just before
    running = []
    stopped = False

    def watch():
        nonlocal before
        for run in list(running):
            was_handed, was_collected, was_exited = run.handed, run.collected, run.exited
            run.poll()
            if was_handed is None and run.handed is not None and run.collected is None:
                note("handed", arm=run.arm, round=run.round, update=run.update,
                     seconds=round(run.handed - run.started, 1))
            if was_collected is None and run.collected is not None and run.exited is None:
                note("collected", arm=run.arm, round=run.round, update=run.update,
                     seconds=round(run.collected - run.started, 1))
            if was_exited is None and run.exited is not None:
                note("exit", arm=run.arm, round=run.round, update=run.update, status=run.process.returncode,
                     seconds=round(run.exited - run.started, 1),
                     after_games=round(run.exited - run.collected, 1))
                running.remove(run)
                if run.attempt <= GPU_RETRIES and not stopped and run.gpu_failed():
                    again = run.again()
                    note("again", arm=again.arm, round=again.round, update=again.update, attempt=again.attempt,
                         reason="the GPU failed a command buffer", pid=again.process.pid)
                    running.append(again)
                    if last_of.get(run.arm) is run:
                        last_of[run.arm] = again
                    if before is run:
                        before = again

    try:
        for round_number in range(options.first, options.last + 1):
            for arm in options.arms:
                state = root / "arms" / arm
                # The gate: the run before has played its games (or exited, in the old schedule), and this arm's own
                # previous run has saved its update.
                while True:
                    watch()
                    mine = last_of.get(arm)
                    gate = before is None or getattr(before, {"exit": "exited"}.get(options.start_on,
                                                                                  options.start_on)) is not None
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
                seed = options.seed_base + offsets.get(arm, 0) + round_number
                command = [options.python, "-m", "heroes", "train", str(options.games), "--state", str(state),
                           "--seed", str(seed), *shlex.split(options.common), *shlex.split(own.get(arm, ""))]
                run = Run(arm, round_number, state, expected + 1, options.games, command, options.source,
                          root / "logs" / f"{arm}.log", environment)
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
