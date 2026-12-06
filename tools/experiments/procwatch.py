"""CPU time and memory of running training processes, sampled from ``ps`` (read-only; it starts no workload).

    python tools/experiments/procwatch.py OUT.jsonl [--every 2] [--until-idle 60]
    python tools/experiments/procwatch.py --summary OUT.jsonl [--from ISO] [--to ISO]

Every sample finds the ``heroes train`` and ``nullkiller.py`` processes, their actor processes (Python children) and
the engines those run (``vcmiclient``), and writes for each run (named by its ``--state`` or ``--out`` folder) and
kind of process: how many there are, the CPU seconds they used since the sample before and their resident memory.
A process that ended between two samples loses what it used since the last one, so short intervals undercount less.
Each record also has the machine's free memory and swap in megabytes. ``--until-idle N`` ends the watch after N
seconds without any such process. ``--summary`` adds a file up: CPU seconds by run and kind, the cores they used on
average, and the largest memory seen.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import re
import subprocess
import sys
import time


def _seconds(text):
    days, _, rest = text.rpartition("-")
    total = 0.0
    for part in rest.split(":"):
        total = total * 60 + float(part)
    return total + (int(days) * 86400 if days else 0)


def processes():
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,time=,command="], capture_output=True, text=True).stdout
    table = {}
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) == 5:
            table[int(parts[0])] = (int(parts[1]), int(parts[2]), _seconds(parts[3]), parts[4])
    return table


def _run_name(command):
    match = re.search(r"--(?:state|out) (\S+)", command)
    return match[1].rstrip("/").rsplit("/", 1)[-1] if match else "?"


def classify(table):
    """pid -> (run, kind) for the trainers and evaluators, their actors and the actors' engines."""
    kinds = {}
    for pid, (_, _, _, command) in table.items():
        if "-m heroes train" in command or "nullkiller.py" in command:
            kinds[pid] = (_run_name(command), "trainer")
    changed = True
    while changed:  # children of what is known, level by level
        changed = False
        for pid, (parent, _, _, command) in table.items():
            if pid in kinds or parent not in kinds:
                continue
            run, kind = kinds[parent]
            if "vcmiclient" in command or "vcmiserver" in command:
                kinds[pid] = (run, "engine")
            elif kind == "trainer":
                kinds[pid] = (run, "tracker" if "resource_tracker" in command else "actor")
            else:
                kinds[pid] = (run, "engine" if kind == "engine" else "actor-child")
            changed = True
    return kinds


def memory():
    pages = {}
    for line in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
        match = re.match(r"(.+?):\s+(\d+)\.", line)
        if match:
            pages[match[1]] = int(match[2])
    size = 16384
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    used = re.search(r"used = ([\d.]+)M", swap)
    return {"free_mb": round((pages.get("Pages free", 0) + pages.get("Pages inactive", 0)
                              + pages.get("Pages speculative", 0)) * size / 2**20),
            "compressed_mb": round(pages.get("Pages occupied by compressor", 0) * size / 2**20),
            "swap_used_mb": float(used[1]) if used else None}


def watch(path, every, until_idle):
    previous, quiet, first = {}, None, True
    with open(path, "a") as out:
        while True:
            stamp = time.monotonic()
            table = processes()
            kinds = classify(table)
            groups = defaultdict(lambda: {"count": 0, "cpu": 0.0, "rss_mb": 0.0})
            for pid, (run, kind) in kinds.items():
                _, rss, cpu, _ = table[pid]
                group = groups[f"{run}/{kind}"]
                group["count"] += 1
                group["rss_mb"] += rss / 1024
                # A process first seen after the watch began was born since the last sample: all its time counts.
                # What the processes of the first sample used before the watch does not.
                group["cpu"] += max(0.0, cpu - previous.get(pid, cpu if first else 0.0))
            previous, first = {pid: table[pid][2] for pid in kinds}, False
            record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **memory(),
                      "groups": {name: {"count": g["count"], "cpu": round(g["cpu"], 2), "rss_mb": round(g["rss_mb"])}
                                 for name, g in sorted(groups.items())}}
            out.write(json.dumps(record) + "\n")
            out.flush()
            if kinds:
                quiet = None
            else:
                quiet = quiet or stamp
                if until_idle is not None and stamp - quiet >= until_idle:
                    return
            time.sleep(max(0.0, every - (time.monotonic() - stamp)))


def summary(path, start, end):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows = [row for row in rows if (start is None or row["time"] >= start) and (end is None or row["time"] <= end)]
    if not rows:
        print("no samples")
        return
    stamp = lambda row: datetime.fromisoformat(row["time"]).timestamp()  # noqa: E731
    span = stamp(rows[-1]) - stamp(rows[0])
    cpu, rss, count = defaultdict(float), defaultdict(float), defaultdict(int)
    for row in rows:
        for name, group in row["groups"].items():
            cpu[name] += group["cpu"]
            rss[name] = max(rss[name], group["rss_mb"])
            count[name] = max(count[name], group["count"])
    print(f"{rows[0]['time']} to {rows[-1]['time']}: {span:.0f} s, {len(rows)} samples; least free memory "
          f"{min(row['free_mb'] for row in rows)} MB, most compressed {max(row['compressed_mb'] for row in rows)} MB, "
          f"most swap {max(row['swap_used_mb'] or 0 for row in rows)} MB")
    for name in sorted(cpu):
        print(f"  {name:<28} CPU {cpu[name]:>9.0f} s ({cpu[name] / span if span else 0:5.2f} cores)  "
              f"most processes {count[name]:>3}  most memory {rss[name]:>7.0f} MB")
    print(f"  {'all':<28} CPU {sum(cpu.values()):>9.0f} s ({sum(cpu.values()) / span if span else 0:5.2f} cores)")


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path")
    parser.add_argument("--every", type=float, default=2.0)
    parser.add_argument("--until-idle", type=float)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--from", dest="start")
    parser.add_argument("--to", dest="end")
    options = parser.parse_args(arguments)
    if options.summary:
        summary(options.path, options.start, options.end)
    else:
        watch(options.path, options.every, options.until_idle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
