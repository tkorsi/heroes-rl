"""Train a prepared stage on in segments, each made from the one before by ``stage.py extend``, with a rule registered
before the first game read on every segment's benchmark before the next segment starts.

    python tools/experiments/segments.py FIRST_STAGE --segments N --contrast LABEL --primary "MEASURE:+" ...
        [--pairs ARM:CONTROL,...] [--helps-p 0.017] [--harms-p 0.05] [--repository PATH] [--poll 60] [--dry]

FIRST_STAGE is a prepared stage folder whose name ends in ``-1`` (``stages/big1-1``); the segments are NAME-1 to
NAME-N. For each in turn:

1. It waits for the segment's follow-up (``stage.py after``) to end. A follow-up that stopped on a problem ends the
   chain: nothing more is started.
2. It reads the benchmark at the segment's last update: the contrast LABEL of ``analysis/gates_UPDATE.json``, for each
   primary measure (``+``: having it is good, ``-``: bad). A measure *helps* when p < helps-p, more map-sides are in
   favour than against and enough pairs are in favour; it *harms* when p < harms-p, more are against and enough pairs
   are against. Enough is three pairs of four or more, and every pair when there are fewer.
3. For the first segment, with ``--pairs``, it compares round 1 of each arm with its control's (``same_games.py``).
4. It writes ``analysis/segment.json`` in the segment's folder.
5. If a primary measure harms at this segment and at the one before, the chain stops: not adopted.
6. Otherwise, before the last segment, it prepares the next (``stage.py extend`` from the repository, with the first
   segment's frozen tools), adds it to the campaign's ``chain/active.txt`` so that the resume agent brings it back
   after a restart, and starts its training job and follow-up (``stage.py resume``).
7. After the last segment it writes the verdict: adopted when a primary measure helps there and none harms.

Notes go to ``segments.status`` in the first segment's folder; the last line says how the chain ended. It can run
again from its beginning: a segment's reading is made again from its files, and a segment that exists is not
prepared again. Its jobs are then started only if neither has been started yet (``job.log`` and ``after.status``
missing); otherwise they are left to the resume agent, so that the two never start one job twice. ``--dry`` reads
and notes only, prepares and starts nothing, and does not wait. Starting this starts training and evaluation games,
so the launch rule of AGENTS.md applies to whoever runs it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

HELPS_P, HARMS_P = 0.017, 0.05


def pairs_needed(count):
    """Pairs that must point one way: three of four or more, and with fewer pairs all of them."""
    return 3 if count >= 4 else count


def verdict(row, sign, pairs, helps_p=HELPS_P, harms_p=HARMS_P):
    """One primary measure of a ``gates.py`` contrast row: whether it helps or harms, with the counts."""
    favour, against = (row["with"], row["without"]) if sign > 0 else (row["without"], row["with"])
    pairs_favour, pairs_against = ((row["pairs_with"], row["pairs_without"]) if sign > 0
                                   else (row["pairs_without"], row["pairs_with"]))
    p, need = row["p"], pairs_needed(pairs)
    return {"helps": p is not None and p < helps_p and favour > against and pairs_favour >= need,
            "harms": p is not None and p < harms_p and against > favour and pairs_against >= need,
            "favour": favour, "against": against, "p": p, "pairs_favour": pairs_favour, "pairs_against": pairs_against}


def follow_up(stage):
    """"done", "stopped" or None (not ended) for the last run of a stage's follow-up."""
    status = (stage / "after.status").read_text() if (stage / "after.status").is_file() else ""
    last_run = status.rsplit("the follow-up started", 1)[-1]
    if "stopped:" in last_run:
        return "stopped"
    if "the follow-up is done" in last_run:
        return "done"
    return None


def read_segment(stage, label, primary, helps_p=HELPS_P, harms_p=HARMS_P):
    """The registered reading of one segment's benchmark: the verdict of every primary measure and the counts."""
    spec = json.loads((stage / "spec.json").read_text())
    update = spec["evaluate"]["updates"][-1]
    gates = json.loads((stage / "analysis" / f"gates_{update}.json").read_text())
    pairs = len(spec["contrasts"][label])
    rows = gates["contrasts"][label]
    verdicts = {measure: verdict(rows[measure], sign, pairs, helps_p, harms_p) for measure, sign in primary.items()}
    counts = {name: policy.get("counts", {}) for name, policy in (gates.get("policies") or {}).items()}
    return {"stage": spec["name"], "update": update, "contrast": label, "pairs": pairs, "verdicts": verdicts,
            "helps": [measure for measure, row in verdicts.items() if row["helps"]],
            "harms": [measure for measure, row in verdicts.items() if row["harms"]], "counts": counts}


def round1(stage, tools, python, pairs):
    """Round 1 of each arm against its control's (``same_games.py``): {arm: the tool's row for the arm's log}."""
    spec = json.loads((stage / "spec.json").read_text())
    first = spec["parent"]["updates"] + 1
    found = {}
    for arm, control in pairs:
        out = stage / "analysis" / f"round1_{arm}.json"
        with open(stage / "analysis" / f"round1_{arm}.txt", "w") as handle:
            code = subprocess.run([python, str(tools / "tools/experiments/same_games.py"),
                                   str(stage / "arms" / control / "log.jsonl"), str(stage / "arms" / arm / "log.jsonl"),
                                   "--update", str(first), "--json", str(out)], stdout=handle,
                                  stderr=subprocess.STDOUT).returncode
        found[arm] = ({"control": control, **json.loads(out.read_text())["logs"][str(stage / "arms" / arm / "log.jsonl")]}
                      if code == 0 and out.is_file() else {"control": control, "error": f"same_games.py exit {code}"})
    return found


def segment_name(first, number):
    match = re.fullmatch(r"(.+)-1", first.name)
    if not match:
        raise SystemExit(f"{first}: the first segment's name must end in -1")
    return f"{match.group(1)}-{number}"


def add_active(curriculum, name):
    """Add a stage to the campaign's ``chain/active.txt`` (the resume agent's list) unless it is there."""
    path = curriculum / "chain" / "active.txt"
    names = path.read_text().splitlines() if path.is_file() else []
    if name not in (line.strip() for line in names):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(name + "\n")


def run(first, segments, label, primary, pairs=(), helps_p=HELPS_P, harms_p=HARMS_P, repository=None, poll=60.0,
        dry=False, command=subprocess.run, sleep=time.sleep):
    """The chain; returns 0 when it ended by its rule, 1 when a follow-up or a step failed. ``command`` and ``sleep``
    are ``subprocess.run`` and ``time.sleep`` unless a test gives its own."""
    first = Path(first).resolve()
    curriculum = first.parent.parent
    spec = json.loads((first / "spec.json").read_text())
    tools, python = Path(spec["source"]), spec["python"]
    status = first / "segments.status"

    def note(text):
        line = f"{time.strftime('%F %T')} {'dry run: ' if dry else ''}{text}"
        if not dry:
            with status.open("a") as stream:
                stream.write(line + "\n")
        print(line, flush=True)

    note(f"the chain of {segments} segments from {first.name} started; contrast {label}, primary "
         + ", ".join(f"{measure} ({'+' if sign > 0 else '-'})" for measure, sign in primary.items()))
    harmed_before = []
    for number in range(1, segments + 1):
        stage = curriculum / "stages" / segment_name(first, number)
        while follow_up(stage) is None:
            if dry:
                note(f"{stage.name}: the follow-up has not ended")
                return 0
            sleep(poll)
        if follow_up(stage) == "stopped":
            note(f"{stage.name}: the follow-up stopped on a problem; the chain ended without a launch")
            return 1
        reading = read_segment(stage, label, primary, helps_p, harms_p)
        if number == 1 and pairs:
            reading["round1"] = round1(stage, tools, python, pairs)
        if not dry:
            (stage / "analysis" / "segment.json").write_text(json.dumps(reading, indent=1) + "\n")
        cells = "; ".join(f"{measure} {row['favour']}/{row['against']} p {row['p']} pairs {row['pairs_favour']}/"
                          f"{row['pairs_against']}" for measure, row in reading["verdicts"].items())
        note(f"{stage.name} read at {reading['update']}: helps {reading['helps']}, harms {reading['harms']} ({cells})")
        for arm, row in reading.get("round1", {}).items():
            note(f"{stage.name} round 1, {arm} against {row['control']}: "
                 + (row["error"] if "error" in row else f"{row['same']} of {row['both']} draws the same game"))
        twice = sorted(set(reading["harms"]) & set(harmed_before))
        if twice:
            note(f"the chain ended: {', '.join(twice)} harmed at {stage.name} and at the segment before; not adopted")
            return 0
        harmed_before = reading["harms"]
        if number == segments:
            adopted = bool(reading["helps"]) and not reading["harms"]
            note(f"the chain ended after {stage.name}: {'adopted' if adopted else 'not adopted'} "
                 f"(helps {reading['helps']}, harms {reading['harms']})")
            return 0
        following = curriculum / "stages" / segment_name(first, number + 1)
        if dry:
            note(f"would prepare {following.name} from {stage.name} and start it")
            return 0
        prepared_now = False
        if not (following / "spec.json").is_file():
            made = command([python, str(tools / "tools/experiments/stage.py"), "extend", str(stage), following.name],
                           cwd=repository, capture_output=True, text=True)
            said = (made.stdout + made.stderr).strip().splitlines()
            note(f"stage.py extend {stage.name} {following.name}: exit {made.returncode}; {said[0] if said else ''}")
            if made.returncode:
                return 1
            prepared_now = True
        add_active(curriculum, following.name)
        never_started = not (following / "job.log").exists() and not (following / "after.status").exists()
        if prepared_now or never_started:
            source = json.loads((following / "spec.json").read_text())["source"]
            started = command([python, "tools/experiments/stage.py", "resume", str(following)], cwd=source,
                              capture_output=True, text=True)
            note(f"stage.py resume {following.name}: exit {started.returncode}; "
                 + " | ".join((started.stdout + started.stderr).strip().splitlines()[-2:]))
            if started.returncode:
                return 1
        else:
            note(f"{following.name} exists and was started before; the resume agent brings back what does not run")
    return 0


def parse_primary(values):
    primary = {}
    for value in values:
        measure, _, sign = value.rpartition(":")
        if not measure or sign not in ("+", "-"):
            raise SystemExit(f"--primary takes MEASURE:+ or MEASURE:-, not {value!r}")
        primary[measure] = 1 if sign == "+" else -1
    return primary


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("first", type=Path, help="the first segment's stage folder (its name ends in -1)")
    parser.add_argument("--segments", type=int, required=True)
    parser.add_argument("--contrast", required=True, help="the contrast of the stage's specification to read")
    parser.add_argument("--primary", action="append", required=True, metavar="MEASURE:SIGN")
    parser.add_argument("--pairs", default="", help="ARM:CONTROL,... compared in the first segment's round 1")
    parser.add_argument("--helps-p", type=float, default=HELPS_P)
    parser.add_argument("--harms-p", type=float, default=HARMS_P)
    parser.add_argument("--repository", type=Path, default=Path.home() / "Projects/Heroes-claude",
                        help="the Git repository that holds the stage's commit (stage.py extend archives it)")
    parser.add_argument("--poll", type=float, default=60.0)
    parser.add_argument("--dry", action="store_true")
    options = parser.parse_args(arguments)
    if options.segments < 1:
        raise SystemExit("--segments must be at least 1")
    pairs = [tuple(item.split(":", 1)) for item in options.pairs.split(",") if item]
    return run(options.first, options.segments, options.contrast, parse_primary(options.primary), pairs,
               options.helps_p, options.harms_p, options.repository, options.poll, options.dry)


if __name__ == "__main__":
    sys.exit(main())
