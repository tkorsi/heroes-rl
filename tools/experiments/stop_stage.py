"""Stop a stage's training job and its follow-up, with every process they started, at a set time.

    python tools/experiments/stop_stage.py STAGE_FOLDER [--at 2026-12-06T11:00] [--every 30] [--note TEXT]

The two jobs are the launchd jobs that ``stage.py`` prints and ``resume`` starts: ``local.heroes.NAME`` with the log
``job.log`` and ``local.heroes.NAMEev`` with ``after.log``, where NAME is the folder's name. Until ``--at`` (local
time; at once without it) the tool only reads the two logs, every ``--every`` seconds by the wall clock. It ends
without touching anything once both logs have a line that begins with ``LAUNCHD-RUN-EXIT ``: a stage that ends in
time is left alone. At ``--at``, for each job whose log has no such line, the follow-up first, it

1. records the job's process tree: the pid that ``launchctl list`` gives for the exact label, and every process below
   it by the parent pids from ``ps``, each with its command line;
2. removes the job by its exact label (``launchctl bootout``);
3. sends TERM to every recorded process that still runs with its recorded command line, and KILL to those that still
   run eight seconds later.

It never picks a label or a process by a pattern (journal, 2026-12-03). Afterwards it lists, and does not touch,
the processes whose command line names the stage's folder or its frozen source. It writes what it did to
``stop.json`` in the stage folder. Start it through ``launchd_run.sh``, so that it does not depend on the session
that started it. It ends training and evaluation games and starts none.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import time

MARK = "LAUNCHD-RUN-EXIT "
JOBS = (("ev", "after.log"), ("", "job.log"))  # the follow-up first


def stamp() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def ended(log: Path) -> bool:
    """Whether the log has the launcher's last line: a line that begins with the mark, not one that quotes it."""
    try:
        with log.open(errors="replace") as handle:
            return any(line.startswith(MARK) for line in handle)
    except FileNotFoundError:
        return False


def processes() -> dict[int, tuple[int, str]]:
    """Every process: pid -> (parent pid, command line)."""
    listing = subprocess.run(["ps", "-axww", "-o", "pid=,ppid=,command="],
                             capture_output=True, text=True, check=True).stdout
    table = {}
    for line in listing.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            table[int(parts[0])] = (int(parts[1]), parts[2] if len(parts) == 3 else "")
    return table


def tree(root: int, table: dict[int, tuple[int, str]]) -> dict[int, str]:
    """The root and every process below it, each with its command line."""
    children: dict[int, list[int]] = {}
    for pid, (parent, _) in table.items():
        children.setdefault(parent, []).append(pid)
    found: dict[int, str] = {}
    queue = [root]
    while queue:
        pid = queue.pop()
        if pid in table and pid not in found:
            found[pid] = table[pid][1]
            queue.extend(children.get(pid, ()))
    return found


def job_pid(label: str) -> int | None:
    """The pid that launchd lists for exactly this label; None when it is not loaded or has no process."""
    listing = subprocess.run(["launchctl", "list"], capture_output=True, text=True, check=True).stdout
    for line in listing.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[2] == label:
            return int(parts[0]) if parts[0].strip().isdigit() else None
    return None


def signal_recorded(recorded: dict[int, str], signum: int) -> list[int]:
    """Send the signal to each recorded process that still runs with its recorded command line."""
    table = processes()
    sent = []
    for pid, command in sorted(recorded.items()):
        if pid in table and table[pid][1] == command:
            try:
                os.kill(pid, signum)
                sent.append(pid)
            except ProcessLookupError:
                pass
    return sent


def stop(stage: Path, uid: int, grace: float = 8.0) -> dict:
    """Stop the stage's jobs that have not ended, as the module's docstring says, and report what was done."""
    report: dict = {"time": stamp(), "jobs": []}
    for suffix, log in JOBS:
        label = f"local.heroes.{stage.name}{suffix}"
        entry: dict = {"label": label, "log": log}
        if ended(stage / log):
            entry["state"] = "ended by itself"
        else:
            pid = job_pid(label)
            recorded = tree(pid, processes()) if pid else {}
            removed = subprocess.run(["launchctl", "bootout", f"gui/{uid}/{label}"], capture_output=True, text=True)
            term = signal_recorded(recorded, signal.SIGTERM)
            if term:
                time.sleep(grace)
            kill = signal_recorded(recorded, signal.SIGKILL)
            entry.update(state="stopped", pid=pid, recorded=len(recorded), bootout=removed.returncode,
                         term=len(term), kill=len(kill))
        report["jobs"].append(entry)
    names = (str(stage), str(stage.parent.parent / f"src-{stage.name}"))
    report["left"] = sorted([pid, command[:300]] for pid, (_, command) in processes().items()
                            if pid != os.getpid() and any(name in command for name in names))
    return report


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", type=Path)
    parser.add_argument("--at", type=dt.datetime.fromisoformat,
                        help="local time to stop at, for example 2026-12-06T11:00 (default: at once)")
    parser.add_argument("--every", type=float, default=30.0, help="seconds between two readings of the logs")
    parser.add_argument("--note", default="", help="why the stage is stopped, for stop.json")
    args = parser.parse_args(arguments)
    stage = args.stage.resolve()
    if not (stage / "spec.json").is_file():
        parser.error(f"not a stage folder (no spec.json): {stage}")
    deadline = args.at.timestamp() if args.at else time.time()
    print(f"{stamp()} {stage.name}: stop at {args.at or 'once'} unless both jobs end first", flush=True)
    while time.time() < deadline:
        if all(ended(stage / log) for _, log in JOBS):
            print(f"{stamp()} {stage.name}: both jobs ended by themselves; nothing stopped", flush=True)
            return 0
        time.sleep(max(0.0, min(args.every, deadline - time.time())))
    report = stop(stage, os.getuid())
    report["note"] = args.note
    (stage / "stop.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{stamp()} {stage.name}: {json.dumps(report)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
