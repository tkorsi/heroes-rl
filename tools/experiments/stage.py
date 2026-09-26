"""A stage of the experiment tree from one specification: frozen source, arms, training job, and what follows it.

    python tools/experiments/stage.py prepare SPEC.json [--commit HEAD] [--name NAME] [--arms ARM ...]
    python tools/experiments/stage.py extend STAGE_FOLDER NAME [--rounds N] [--arms ARM ...] [--commit COMMIT]
    python tools/experiments/stage.py after STAGE_FOLDER
    python tools/experiments/stage.py resume STAGE_FOLDER [--dry]

``prepare`` (run from the repository) makes, under ``$HEROES_ARTIFACTS/claude-curriculum`` (default
``~/Projects/Heroes-artifacts``): the frozen source ``src-NAME`` of the given commit with ``SOURCE.commit`` and
``SOURCE.sha256``; ``stages/NAME/arms/ARM`` for every arm, each with its parent's checkpoint and ``latest.json``;
``stages/NAME/spec.json``, the specification with every path resolved; and ``stages/NAME/job.sh``, the training job:
``pipeline.py`` over the arms from the frozen source. It refuses to overwrite a stage or a source, starts nothing,
and prints the two commands that start the training job and the follow-up through ``launchd_run.sh``. With
``--arms`` the stage has only those arms of the specification, and of each contrast the pairs among them; with
``--name`` it has another name. ``spec.json`` then says in ``of`` which specification it was made of.

``extend`` prepares the stage NAME that trains a prepared stage's arms on: each arm from its own state at that
stage's last update, with its own settings and seeds that go on where the stage's ended (round r of the new stage
has the seed of round ``rounds + r`` of the old one), for as many rounds again or ``--rounds``. If the stage
evaluated an update, the new one evaluates its last. The frozen source is of the stage's own commit unless
``--commit`` names another. ``spec.json`` says in ``extends`` what it goes on from. Like ``prepare`` it starts
nothing.

``after`` is the follow-up job. It waits for the training job's log to end, then: ``training_readout.py`` (validity
of every update, the paid quantity, the contrasts); for every update listed under ``evaluate``, each arm's checkpoint
against Nullkiller on the fixed plan (``nullkiller.py``, one at a time) with its battle report; and ``gates.py`` over
those evaluations and the reference. It writes ``after.status`` and stops at the first step that fails. It plays
evaluation games, so the launch rule of AGENTS.md applies to whoever starts it.

``resume`` is for after a restart of the machine, which ends both jobs and brings neither back. It starts again,
through ``launchd_run.sh`` from the frozen source, whichever of the two has neither ended nor is running: the
training job when ``job.log`` has no line that begins with ``LAUNCHD-RUN-EXIT`` (the driver skips every arm's
finished rounds, and the trainer plays an unfinished round again from its seed), and the follow-up when the last
run in ``after.status`` neither stopped nor finished. Only a line that begins with the mark is the launcher's: a
job may quote another job's last line in a note. What the interrupted training job wrote is kept as ``job.log.N``,
since the launcher empties the log it is given, and an evaluation folder without a summary is moved aside as
``evals/interrupted-TIME-NAME``, since the follow-up refuses one. A job that ended by itself, with whatever status,
and a follow-up that stopped on a problem are left alone: those are for a person to read. ``--dry`` says what it
would do and changes nothing. It starts training and evaluation games, so the launch rule applies to its caller too.

The specification (JSON; ``{curriculum}`` and ``{artifacts}`` in strings stand for the two folders):

    name            the stage's name: letters, digits, "-" and "_"
    parent          {"state": FOLDER, "updates": N}: the training state every arm starts from, at that update
    arms            [{"name": .., "settings": "..", "seed_offset": 0, "parent": {..}}]: own settings, added to
                    ``common``; arms with the same seed offset play the same job draws; an arm may name its own
                    parent, at the same update number as the others
    common          the settings of every arm, as one string
    rounds, games   rounds of the pipeline and games per update (default 100)
    seed_base       round r of an arm uses seed_base + seed_offset + r
    pipeline        the driver's own options (default: --start-on handed --slots 24 --update-qos --updates-at-once 2)
    environment     variables of both jobs, for example PYTHONPATH and HEROES_SEGMENT_WINDOWS
    python, vcmi    the interpreter and the engine (defaults under ``{artifacts}``)
    evaluate        {"updates": [..], "guard": {"reorders": 2, "useful_windows": true} or null for the standard
                    guard, "plan": PLAN.json, "seed": N, "maps": FOLDER, "creature_ids": FILE, "reference": EVAL_DIR,
                    "reference_policy": NAME, "workers": 24, "day_lines": false (true: the engine's day line
                    every day, on a ``vcmi`` that can)}
    readout         {"early": "1-2", "late": "7-12", "starts": "nk-", "threshold": 0.02,
                     "yardstick": "0.5:4400,5100,15500" (optional: Q from the logged armies, for arms paid differently),
                     "failed_allowed": 0 (failed games an update may have had replaced by other draws: with more,
                     the follow-up stops as for any other problem of an update)}
    contrasts       {LABEL: [[WITH, WITHOUT], ..]}: pairs of arms that differ in one setting
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

DEFAULT_PIPELINE = "--start-on handed --slots 24 --update-qos --updates-at-once 2"


def folders():
    artifacts = Path(os.environ.get("HEROES_ARTIFACTS") or Path.home() / "Projects/Heroes-artifacts")
    return artifacts, artifacts / "claude-curriculum"


def resolve(value, artifacts, curriculum):
    """Every string of a specification with the two folder names filled in."""
    if isinstance(value, str):
        return value.replace("{curriculum}", str(curriculum)).replace("{artifacts}", str(artifacts))
    if isinstance(value, list):
        return [resolve(item, artifacts, curriculum) for item in value]
    if isinstance(value, dict):
        return {key: resolve(item, artifacts, curriculum) for key, item in value.items()}
    return value


def read_spec(path, artifacts, curriculum):
    """A specification file with defaults filled in and checked; raises ValueError with what is wrong."""
    return complete(json.loads(Path(path).read_text()), artifacts, curriculum)


def complete(spec, artifacts, curriculum):
    """A specification with the folder names and defaults filled in, checked; raises ValueError with what is wrong."""
    spec = resolve(spec, artifacts, curriculum)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(spec.get("name", ""))):
        raise ValueError("a stage needs a name of letters, digits, - and _")
    spec.setdefault("games", 100)
    spec.setdefault("pipeline", DEFAULT_PIPELINE)
    spec.setdefault("environment", {})
    spec.setdefault("python", str(artifacts / "python/mlx-v1/venv/bin/python"))
    spec.setdefault("vcmi", str(artifacts / "runtime/claude-nk-bands-v1/bin/vcmiclient"))
    spec.setdefault("contrasts", {})
    spec["readout"] = {"early": "1-2", "late": "7-12", "starts": "nk-", "threshold": 0.02, **spec.get("readout", {})}
    evaluate = spec.setdefault("evaluate", {})
    evaluate.setdefault("updates", [])
    evaluate.setdefault("guard", None)
    evaluate.setdefault("plan", str(curriculum / "stages/parity1/evals/nk-2026130201-P5/plan.json"))
    evaluate.setdefault("seed", 2026130201)
    evaluate.setdefault("maps", str(artifacts / "claude-nk-orient/maps/fresh"))
    evaluate.setdefault("creature_ids", str(artifacts / "claude-nk-orient/creature_ids.json"))
    evaluate.setdefault("workers", 24)
    evaluate.setdefault("day_lines", False)
    for name in ("parent", "arms", "common", "rounds", "seed_base"):
        if name not in spec:
            raise ValueError(f"the specification has no {name}")
    names = [arm.get("name") for arm in spec["arms"]]
    if len(set(names)) != len(names) or not all(re.fullmatch(r"[A-Za-z0-9_-]+", str(name)) for name in names):
        raise ValueError("arms need distinct names of letters, digits, - and _")
    for arm in spec["arms"]:
        arm.setdefault("settings", "")
        arm.setdefault("seed_offset", 0)
        arm.setdefault("parent", spec["parent"])
        if arm["parent"]["updates"] != spec["parent"]["updates"]:
            raise ValueError(f"arm {arm['name']} starts at another update than the others")
        shlex.split(arm["settings"])
    shlex.split(spec["common"])
    last = spec["parent"]["updates"] + spec["rounds"]
    if any(not spec["parent"]["updates"] < update <= last for update in evaluate["updates"]):
        raise ValueError(f"an evaluated update is not one the stage trains (up to {last})")
    for label, pairs in spec["contrasts"].items():
        if any(len(pair) != 2 or pair[0] not in names or pair[1] not in names for pair in pairs):
            raise ValueError(f"contrast {label} names a pair that is not two of the arms")
    return spec


def narrowed(spec, name=None, arms=None):
    """``spec`` under another name, or with only ``arms`` of its arms (in its own order) and of each contrast the
    pairs among them. What it was made of stays in ``of``."""
    spec = dict(spec)
    if arms:
        names = [arm["name"] for arm in spec["arms"]]
        if len(set(arms)) != len(arms) or any(arm not in names for arm in arms):
            raise ValueError(f"--arms {' '.join(arms)}: not distinct arms among {' '.join(names)}")
        spec["arms"] = [arm for arm in spec["arms"] if arm["name"] in arms]
        spec["contrasts"] = {label: pairs for label, found in spec["contrasts"].items()
                             if (pairs := [pair for pair in found if pair[0] in arms and pair[1] in arms])}
    if name and not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("a stage needs a name of letters, digits, - and _")
    if arms or (name and name != spec["name"]):
        spec.update(of=spec.get("of") or spec["name"], name=name or spec["name"])
    return spec


def extended(old, name, rounds=None, arms=None):
    """The specification of the stage that trains a prepared stage's arms on; ``old`` is that stage's spec.json."""
    last = old["parent"]["updates"] + old["rounds"]
    rounds = rounds or old["rounds"]
    spec = {key: value for key, value in old.items() if key not in ("commit", "source", "stage", "of", "extends")}
    if arms:
        spec = {key: value for key, value in narrowed(spec, arms=arms).items() if key != "of"}
    spec.update(
        name=name, rounds=rounds, seed_base=old["seed_base"] + old["rounds"],
        note=f"{old['name']} trained on from update {last}, each arm from its own state, for {rounds} rounds.",
        parent={"state": old["stage"], "updates": last},  # every arm names its own state
        arms=[{**arm, "parent": {"state": str(Path(old["stage"]) / "arms" / arm["name"]), "updates": last}}
              for arm in spec["arms"]],
        evaluate={**old["evaluate"], "updates": [last + rounds] if old["evaluate"]["updates"] else []},
        extends={"stage": old["name"], "updates": last})
    return spec


def parent_state(parent, curriculum):
    """A parent's checkpoint file and the ``latest.json`` an arm starts with, read from the parent's own records."""
    state = Path(parent["state"])
    state = state if state.is_absolute() else curriculum / state
    updates = parent["updates"]
    checkpoint = state / "checkpoints" / f"update-{updates:06d}.pt"
    if not checkpoint.is_file():
        raise ValueError(f"{checkpoint} does not exist")
    latest = json.loads((state / "latest.json").read_text())
    if latest["updates"] != updates:  # the parent trained on: take its record of that update from its log
        latest = None
        with (state / "log.jsonl").open() as stream:
            for line in stream:
                if line.startswith('{"event": "update"') and f'"update": {updates},' in line:
                    record = json.loads(line)
                    latest = {"checkpoint": f"checkpoints/{checkpoint.name}", "weights_sha256": record["weights_after"],
                              **record["progress"]}
        if latest is None or latest.get("updates") != updates:
            raise ValueError(f"{state} has no record of update {updates}")
    return checkpoint, latest


def pipeline_command(spec, stage, source):
    """The training job's command line as a list; ``$FIRST`` and ``$LAST`` stay for the shell."""
    command = [spec["python"], "tools/experiments/pipeline.py", str(stage), "--arms", *(arm["name"] for arm in spec["arms"]),
               "--first", "$FIRST", "--last", "$LAST", "--seed-base", str(spec["seed_base"]),
               "--parent-updates", str(spec["parent"]["updates"]), "--games", str(spec["games"]),
               "--python", spec["python"], "--source", str(source), *shlex.split(spec["pipeline"]),
               "--common", spec["common"]]
    for arm in spec["arms"]:
        if arm["settings"]:
            command += ["--arm", f"{arm['name']}={arm['settings']}"]
    for arm in spec["arms"]:
        if arm["seed_offset"]:
            command += ["--seed-offset", f"{arm['name']}={arm['seed_offset']}"]
    return command


def job_script(spec, stage, source):
    words = " ".join(word if word in ("$FIRST", "$LAST") else shlex.quote(word)
                     for word in pipeline_command(spec, stage, source))
    return "\n".join([
        "#!/bin/sh",
        f"# {spec['name']}: the training job, written by tools/experiments/stage.py prepare from spec.json.",
        f"#   job.sh [FIRST [LAST]]   rounds to run (default 1 to {spec['rounds']})",
        f"FIRST=${{1:-1}}; LAST=${{2:-{spec['rounds']}}}",
        f"cd {shlex.quote(str(source))} || exit 1",
        f"shasum -a 256 -c --quiet SOURCE.sha256 || {{ echo '{spec['name']}: the frozen source does not verify'; exit 1; }}",
        f"{shlex.quote(spec['python'])} tools/experiments/procwatch.py {shlex.quote(str(stage / 'procwatch.jsonl'))} "
        "--every 5 --until-idle 120 > /dev/null 2>&1 &",
        f"exec {words}", ""])


def prepare(path, commit, name=None, arms=None):
    artifacts, curriculum = folders()
    return build(narrowed(read_spec(path, artifacts, curriculum), name, arms), commit, curriculum)


def extend(folder, name, rounds=None, arms=None, commit=None):
    artifacts, curriculum = folders()
    old = json.loads((Path(folder).resolve() / "spec.json").read_text())
    return build(complete(extended(old, name, rounds, arms), artifacts, curriculum), commit or old["commit"], curriculum)


def build(spec, commit, curriculum):
    """The frozen source, the arms, ``spec.json`` and the job script of a checked specification."""
    stage, source = curriculum / "stages" / spec["name"], curriculum / f"src-{spec['name']}"
    if stage.exists() or source.exists():
        raise SystemExit(f"{stage} or {source} exists already; nothing was changed")
    parents = {arm["name"]: parent_state(arm["parent"], curriculum) for arm in spec["arms"]}
    resolved = subprocess.run(["git", "rev-parse", commit], check=True, capture_output=True, text=True).stdout.strip()
    source.mkdir(parents=True)
    archive = subprocess.Popen(["git", "archive", resolved, "heroes", "maps", "tools", "pyproject.toml"],
                               stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(source)], stdin=archive.stdout, check=True)
    if archive.wait():
        raise SystemExit("git archive failed")
    (source / "SOURCE.commit").write_text(resolved + "\n")
    files = sorted(str(item.relative_to(source)) for item in source.rglob("*")
                   if item.is_file() and not item.name.startswith("SOURCE."))
    (source / "SOURCE.sha256").write_text("".join(
        f"{hashlib.sha256((source / name).read_bytes()).hexdigest()}  {name}\n" for name in files))
    for arm, (checkpoint, latest) in parents.items():
        folder = stage / "arms" / arm / "checkpoints"
        folder.mkdir(parents=True)
        (folder / checkpoint.name).write_bytes(checkpoint.read_bytes())
        (folder.parent / "latest.json").write_text(json.dumps(latest, indent=2) + "\n")
    (stage / "analysis").mkdir()
    (stage / "evals").mkdir()
    (stage / "logs").mkdir()
    spec["commit"], spec["source"], spec["stage"] = resolved, str(source), str(stage)
    (stage / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    job = stage / "job.sh"
    job.write_text(job_script(spec, stage, source))
    job.chmod(0o755)
    variables = " ".join(f"{key}={shlex.quote(str(value))}" for key, value in spec["environment"].items())
    runner = "tools/experiments/launchd_run.sh"
    print(f"prepared {spec['name']}: source {resolved[:12]} ({len(files)} files), arms {' '.join(parents)}")
    print("start the training job and the follow-up (each returns at once):")
    print(f"  cd {shlex.quote(str(source))} && {variables} {runner} {spec['name']} {shlex.quote(str(stage / 'job.log'))} "
          f"/bin/sh {shlex.quote(str(job))}")
    print(f"  cd {shlex.quote(str(source))} && {variables} {runner} {spec['name']}ev "
          f"{shlex.quote(str(stage / 'after.log'))} {shlex.quote(spec['python'])} tools/experiments/stage.py after "
          f"{shlex.quote(str(stage))}")
    return 0


def benchmark_command(spec, arm, update, guard_name, maps):
    """One arm's checkpoint against Nullkiller on the plan's maps: the label, the output folder and the command.

    An arm trained with the threat levels (``--threat-levels`` in its settings or the common ones) is shown them
    against Nullkiller too, as it is shown the size bands."""
    stage, evaluate = Path(spec["stage"]), spec["evaluate"]
    label = f"{arm}-{update}"
    out = stage / "evals" / f"nk-{evaluate['seed']}-{label}"
    checkpoint = stage / "arms" / arm / "checkpoints" / f"update-{update:06d}.pt"
    settings = next((item.get("settings", "") for item in spec.get("arms", ()) if item["name"] == arm), "")
    threats = "--threat-levels" in shlex.split(spec.get("common", "")) + shlex.split(settings)
    command = [spec["python"], "tools/experiments/nullkiller.py", "--policy", f"{label}={checkpoint}", "--maps", *maps,
               "--seed", str(evaluate["seed"]), "--seat-relative", "--idle-seconds", "120", "--vcmi", spec["vcmi"],
               "--workers", str(evaluate["workers"]), "--trace", "--battles", "--stack-sizes",
               *(["--threat-levels"] if threats else []),
               *(["--day-lines"] if evaluate.get("day_lines") else []),
               *(["--guard", guard_name] if guard_name else []), "--out", str(out)]
    return label, out, checkpoint, command


def plan_maps(path):
    maps = []
    for job in json.loads(Path(path).read_text())["jobs"]:
        if job["map_path"] not in maps:
            maps.append(job["map_path"])
    return maps


def end_mark(log):
    """The launcher's last line in a job's log (``LAUNCHD-RUN-EXIT <status>``), or None while the job has not ended.

    Only a line that begins with the mark counts: a job may quote another job's last line in a note of its own."""
    lines = log.read_text(errors="replace").splitlines() if log.is_file() else ()
    marks = [line.strip() for line in lines if line.startswith("LAUNCHD-RUN-EXIT ")]
    return marks[-1] if marks else None


def after(stage, poll=20.0):
    stage = Path(stage).resolve()
    spec = json.loads((stage / "spec.json").read_text())
    source, python, analysis = Path(spec["source"]), spec["python"], stage / "analysis"
    arms = [arm["name"] for arm in spec["arms"]]

    def note(text):
        line = f"{time.strftime('%F %T')} {text}"
        with (stage / "after.status").open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def stop(text):
        note(f"stopped: {text}")
        return 1

    note(f"{spec['name']}: the follow-up started; waiting for the training job")
    log = stage / "job.log"
    while not (ending := end_mark(log)):
        time.sleep(poll)
    note(f"the training job ended: {ending}")
    readout = spec["readout"]
    command = [python, "tools/experiments/training_readout.py", str(stage), "--parent-updates",
               str(spec["parent"]["updates"]), "--games", str(spec["games"]), "--early", readout["early"],
               "--late", readout["late"], "--starts", readout["starts"], "--threshold", str(readout["threshold"]),
               "--json", str(analysis / "training_readout.json")]
    if readout.get("yardstick"):
        command += ["--yardstick", readout["yardstick"]]
    if readout.get("failed_allowed"):
        command += ["--failed-allowed", str(readout["failed_allowed"])]
    for label, pairs in spec["contrasts"].items():
        command += ["--contrast", f"{label}=" + ",".join(f"{a}:{b}" for a, b in pairs)]
    with (analysis / "training_readout.txt").open("w") as handle:
        valid = subprocess.run(command, cwd=source, stdout=handle, stderr=subprocess.STDOUT).returncode
    verdict = [line for line in (analysis / "training_readout.txt").read_text().splitlines() if line.startswith("validity")]
    note(f"training readout: exit {valid}; {verdict[-1] if verdict else 'no validity line'}")
    last = spec["parent"]["updates"] + spec["rounds"]
    behind = {arm: at for arm in arms
              if (at := json.loads((stage / "arms" / arm / "latest.json").read_text())["updates"]) != last}
    if behind:
        return stop(f"arms not at update {last}: {behind}")
    if valid:
        return stop("the training readout found problems (analysis/training_readout.txt)")
    if ending != "LAUNCHD-RUN-EXIT 0":
        return stop("the training job did not exit with 0")
    evaluate = spec["evaluate"]
    if not evaluate["updates"]:
        note(f"{spec['name']}: the follow-up is done (no evaluation asked for)")
        return 0
    if subprocess.run(["shasum", "-a", "256", "-c", "--quiet", "SOURCE.sha256"], cwd=source).returncode:
        return stop("the frozen source does not verify")
    guard_name = None
    if evaluate["guard"]:
        sys.path.insert(0, str(source))
        from heroes.game import guard
        guard_name = guard.version(**evaluate["guard"])
    maps = plan_maps(evaluate["plan"])
    for update in evaluate["updates"]:
        folders_of = []
        for arm in arms:
            label, out, checkpoint, command = benchmark_command(spec, arm, update, guard_name, maps)
            folders_of.append(out)
            if not checkpoint.is_file():
                return stop(f"{label}: no checkpoint {checkpoint}")
            if not (out / "summary.json").is_file():
                if out.exists():
                    return stop(f"{label}: {out} exists without a summary; not touched")
                started = time.time()
                with (stage / "logs" / f"eval-{label}.log").open("w") as handle:
                    status = subprocess.run(command, cwd=source, stdout=handle, stderr=subprocess.STDOUT).returncode
                summary = (json.loads((out / "summary.json").read_text())["policies"][label]
                           if (out / "summary.json").is_file() else {})
                note(f"{label}: guard {guard_name or 'standard'}, exit {status} in {time.time() - started:.0f} s: " + " ".join(
                    f"{key} {summary.get(key)}" for key in ("games", "wins", "losses", "cutoffs", "failed",
                                                             "enemy_town_captured_games")))
                if status or summary.get("games") != len(maps) * 2:
                    return stop(f"the evaluation of {label} failed (logs/eval-{label}.log)")
            report = Path(f"{out}-report.json")
            if not report.is_file():
                with Path(f"{out}-report.txt").open("w") as handle:
                    status = subprocess.run(
                        [python, "tools/experiments/battle_report.py", str(out), "--maps", evaluate["maps"],
                         "--creature-ids", evaluate["creature_ids"], "--json", str(report)],
                        cwd=source, stdout=handle, stderr=subprocess.STDOUT).returncode
                if status or "valid: every check passed" not in Path(f"{out}-report.txt").read_text():
                    return stop(f"the battle report of {label} failed or is not valid ({out}-report.txt)")
        command = [python, "tools/experiments/gates.py", *([evaluate["reference"]] if evaluate.get("reference") else []),
                   *map(str, folders_of), "--json", str(analysis / f"gates_{update}.json")]
        if evaluate.get("reference"):
            policy = evaluate.get("reference_policy") or Path(evaluate["reference"]).name.split("-", 2)[-1]
            command += ["--reference", policy]
        for label, pairs in spec["contrasts"].items():
            command += ["--contrast", f"{label}=" + ",".join(f"{a}-{update}:{b}-{update}" for a, b in pairs)]
        with (analysis / f"gates_{update}.txt").open("w") as handle:
            if subprocess.run(command, cwd=source, stdout=handle, stderr=subprocess.STDOUT).returncode:
                return stop(f"gates.py failed (analysis/gates_{update}.txt)")
        note(f"update {update}: evaluated and read (analysis/gates_{update}.txt)")
    note(f"{spec['name']}: the follow-up is done")
    return 0


def job_running(label):
    """Whether launchd runs a job of exactly this label for the user now (an ended job stays listed, without a pid)."""
    listed = subprocess.run(["launchctl", "list"], capture_output=True, text=True).stdout
    return any(line.split("\t")[2:] == [f"local.heroes.{label}"] and line.split("\t")[0] != "-"
               for line in listed.splitlines())


def start_job(spec, label, log, command):
    """Start a job of the stage through the launcher, from the frozen source; the launcher's exit status and text."""
    environment = {"HOME": str(Path.home()), "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
                   **({"HEROES_ARTIFACTS": os.environ["HEROES_ARTIFACTS"]} if os.environ.get("HEROES_ARTIFACTS") else {}),
                   **{key: str(value) for key, value in spec["environment"].items()}}
    started = subprocess.run(["/bin/sh", "tools/experiments/launchd_run.sh", label, str(log), *command],
                             cwd=spec["source"], env=environment, capture_output=True, text=True)
    return started.returncode, (started.stdout + started.stderr).strip()


def resume(stage, dry=False, running=job_running, start=start_job):
    """Start again the stage's jobs that neither ended nor are running; the labels started (with ``dry``: that
    would be). ``running`` and ``start`` are ``job_running`` and ``start_job`` unless a test gives its own."""
    stage = Path(stage).resolve()
    spec = json.loads((stage / "spec.json").read_text())
    name = spec["name"]

    def note(text):
        line = f"{time.strftime('%F %T')} {'dry run: ' if dry else ''}{text}"
        if not dry:
            with (stage / "resume.status").open("a") as stream:
                stream.write(line + "\n")
        print(line, flush=True)

    started = []
    log = stage / "job.log"
    if end_mark(log):
        note(f"{name}: the training job ended by itself ({end_mark(log)})")
    elif running(name):
        note(f"{name}: the training job is running")
    else:
        if log.is_file() and log.stat().st_size:  # the launcher empties the log it is given
            kept = next(path for number in itertools.count(1) if not (path := stage / f"job.log.{number}").exists())
            note(f"{name}: the interrupted training job's log is kept as {kept.name}")
            if not dry:
                log.rename(kept)
        started.append((name, log, ["/bin/sh", str(stage / "job.sh")]))
    status = (stage / "after.status").read_text() if (stage / "after.status").is_file() else ""
    last_run = status.rsplit("the follow-up started", 1)[-1]
    if "stopped:" in last_run or "the follow-up is done" in last_run:
        note(f"{name}: the follow-up ended by itself ({last_run.strip().splitlines()[-1]})")
    elif running(name + "ev"):
        note(f"{name}: the follow-up is running")
    else:
        for folder in sorted((stage / "evals").glob("nk-*")):
            if folder.is_dir() and not (folder / "summary.json").is_file():  # the follow-up refuses such a folder
                aside = folder.with_name(f"interrupted-{time.strftime('%Y%m%d-%H%M%S')}-{folder.name}")
                note(f"{name}: an evaluation without a summary is moved aside: {folder.name} -> {aside.name}")
                if not dry:
                    folder.rename(aside)
        started.append((name + "ev", stage / "after.log", [spec["python"], "tools/experiments/stage.py", "after",
                                                          str(stage)]))
    for label, path, command in started:
        if dry:
            note(f"would start local.heroes.{label} (log {path.name})")
            continue
        code, said = start(spec, label, path, command)
        note(f"launchd job local.heroes.{label}: exit {code}; {said}")
        if code:
            raise SystemExit(f"{name}: local.heroes.{label} could not be started")
    if not started:
        note(f"{name}: nothing to start")
    return [label for label, _, _ in started]


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("prepare", help="make the frozen source, the arms and the job script")
    first.add_argument("spec", type=Path)
    first.add_argument("--commit", default="HEAD")
    first.add_argument("--name", help="the stage's name, if not the specification's")
    first.add_argument("--arms", nargs="+", metavar="ARM", help="only these arms of the specification")
    further = commands.add_parser("extend", help="prepare the stage that trains a prepared stage's arms on")
    further.add_argument("stage", type=Path)
    further.add_argument("name")
    further.add_argument("--rounds", type=int, help="rounds of the new stage (default: as many again)")
    further.add_argument("--arms", nargs="+", metavar="ARM", help="only these arms of the stage")
    further.add_argument("--commit", help="the source's commit (default: the stage's own)")
    second = commands.add_parser("after", help="the follow-up job: readout, evaluations, gate quantities")
    second.add_argument("stage", type=Path)
    third = commands.add_parser("resume", help="after a restart: start again the jobs that neither ended nor run")
    third.add_argument("stage", type=Path)
    third.add_argument("--dry", action="store_true", help="say what would be done; change and start nothing")
    options = parser.parse_args(arguments)
    if options.command == "prepare":
        try:
            return prepare(options.spec, options.commit, options.name, options.arms)
        except ValueError as error:
            raise SystemExit(f"{options.spec}: {error}")
    if options.command == "extend":
        try:
            return extend(options.stage, options.name, options.rounds, options.arms, options.commit)
        except ValueError as error:
            raise SystemExit(f"{options.stage}: {error}")
    if options.command == "resume":
        resume(options.stage, options.dry)
        return 0
    return after(options.stage)


if __name__ == "__main__":
    sys.exit(main())
