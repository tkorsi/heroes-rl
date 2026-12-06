"""Where a sampled process spent its time, from the text report of macOS ``sample`` (read-only).

    python tools/experiments/sample_report.py REPORT.txt [--top 40] [--thread N] [--under SYMBOL]

``sample PID SECONDS -file REPORT.txt`` writes a call graph per thread with the samples under every frame. This prints,
per thread, the samples and how many of them ended in a wait (a blocked system call), and for the chosen thread (by
default the one that waited least) the frames with the most samples under them. A frame that calls itself is counted
once per stack. ``--under`` keeps only the stacks below the first frame whose symbol contains the text.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import re
import sys

WAITS = ("__psynch_cvwait", "kevent", "poll", "__wait4", "__semwait_signal", "__select", "mach_msg2_trap",
         "__psynch_mutexwait", "__ulock_wait", "read", "__workq_kernreturn", "__recvfrom", "semaphore_wait_trap")
LINE = re.compile(r"^([ +!:|]*)(\d+) (.+?)(?:  \(in ([^)]+)\))?(?:  ?\+ \d+.*|  \[0x[0-9a-f]+\].*)?$")


def threads(path):
    """[(name, total samples, [(depth, samples, symbol, library)])] for each thread of the call graph."""
    result, current = [], None
    with open(path, errors="replace") as stream:
        inside = False
        for raw in stream:
            line = raw.rstrip("\n")
            if line.startswith("Call graph:"):
                inside = True
                continue
            if not inside:
                continue
            if line.startswith("Total number in stack") or line.startswith("Sort by top of stack"):
                break
            match = LINE.match(line)
            if not match:
                continue
            depth, samples, symbol, library = len(match[1]), int(match[2]), match[3].strip(), match[4] or ""
            if symbol.startswith("Thread_"):
                current = (symbol, samples, [])
                result.append(current)
            elif current is not None:
                current[2].append((depth, samples, symbol, library))
    return result


def analyse(frames, under=None):
    """(inclusive samples by symbol, self samples by symbol, samples that ended in a wait, samples counted)."""
    inclusive, own, waiting = defaultdict(int), defaultdict(int), 0
    stack = []  # (depth, symbol, samples, samples of its children)
    counted = [0]
    inside_under = [under is None]

    def close(entry):
        nonlocal waiting
        depth, symbol, samples, below, active = entry
        if not active:
            return
        leaf = samples - below
        if leaf > 0:
            own[symbol] += leaf
            if symbol.startswith(WAITS):
                waiting += leaf

    for depth, samples, symbol, library in frames:
        while stack and stack[-1][0] >= depth:
            close(stack.pop())
        active = under is None or any(under in entry[1] for entry in stack) or under in symbol
        if stack:
            stack[-1][3] += samples
        if active:
            if under is not None and not any(under in entry[1] for entry in stack):
                counted[0] += samples
            if not any(entry[1] == symbol and entry[4] for entry in stack):
                inclusive[symbol] += samples
        stack.append([depth, symbol, samples, 0, active])
    while stack:
        close(stack.pop())
    return inclusive, own, waiting, counted[0]


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("report")
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--thread", type=int)
    parser.add_argument("--under")
    options = parser.parse_args(arguments)
    found = threads(options.report)
    if not found:
        print("no call graph found")
        return 1
    rows = []
    for index, (name, total, frames) in enumerate(found):
        _, _, waiting, _ = analyse(frames)
        rows.append((index, name, total, waiting))
        print(f"thread {index}: {name[:60]:<60} samples {total:>6}  waiting {waiting:>6} ({waiting / total:.0%})")
    chosen = options.thread if options.thread is not None else min(rows, key=lambda row: row[3] / row[2])[0]
    name, total, frames = found[chosen]
    inclusive, own, waiting, counted = analyse(frames, options.under)
    base = counted if options.under else total
    print(f"\nthread {chosen}: {total} samples, {waiting} waiting, {total - waiting} busy"
          + (f"; {counted} under '{options.under}'" if options.under else ""))
    print("  samples under a frame (share of the thread" + (" under the frame" if options.under else "") + "):")
    for symbol, samples in sorted(inclusive.items(), key=lambda item: -item[1])[:options.top]:
        print(f"    {samples:>6} {samples / base:6.1%}  {symbol[:150]}")
    print("  samples in the frame itself:")
    for symbol, samples in sorted(own.items(), key=lambda item: -item[1])[:options.top // 2]:
        print(f"    {samples:>6} {samples / base:6.1%}  {symbol[:150]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
