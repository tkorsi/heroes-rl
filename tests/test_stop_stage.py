"""The stage stop: it ends only what a stage's own jobs started, and leaves a stage that ended in time alone."""
import json
from pathlib import Path
import signal
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))

import stop_stage  # noqa: E402

MARK = "LAUNCHD-RUN-EXIT 0\n"


def stage_folder(tmp_path, job="", after=""):
    stage = tmp_path / "stages" / "demo"
    stage.mkdir(parents=True)
    (stage / "spec.json").write_text("{}")
    (stage / "job.log").write_text(job)
    (stage / "after.log").write_text(after)
    return stage


def test_ended_needs_the_mark_at_the_start_of_a_line(tmp_path):
    log = tmp_path / "job.log"
    assert not stop_stage.ended(log)
    log.write_text("note: the other job wrote LAUNCHD-RUN-EXIT 0\n")
    assert not stop_stage.ended(log)
    log.write_text("2026-12-06 round 1\n" + MARK)
    assert stop_stage.ended(log)


def test_tree_is_the_root_and_everything_below_it_only():
    table = {1: (0, "launchd"), 10: (1, "/bin/sh job.sh"), 11: (10, "python pipeline.py"),
             12: (11, "python -m heroes train"), 13: (12, "vcmiclient"), 14: (11, "procwatch.py"),
             20: (1, "another job"), 21: (20, "its child")}
    assert stop_stage.tree(10, table) == {10: "/bin/sh job.sh", 11: "python pipeline.py",
                                          12: "python -m heroes train", 13: "vcmiclient", 14: "procwatch.py"}
    assert stop_stage.tree(99, table) == {}


def test_a_stage_that_ended_in_time_is_left_alone(tmp_path, monkeypatch):
    stage = stage_folder(tmp_path, job="round 12\n" + MARK, after="gates\n" + MARK)

    def refuse(*arguments, **options):
        raise AssertionError("nothing may be run for a stage that ended")

    monkeypatch.setattr(stop_stage.subprocess, "run", refuse)
    assert stop_stage.main([str(stage), "--at", "2999-01-01T00:00", "--every", "0.01"]) == 0
    assert not (stage / "stop.json").exists()


def test_stop_ends_the_recorded_tree_by_exact_label_and_pid(tmp_path, monkeypatch):
    stage = stage_folder(tmp_path, job="round 3\n", after="waiting\n")
    running = {1: (0, "launchd"), 100: (1, "/bin/sh job.sh"), 101: (100, "python pipeline.py"),
               102: (101, "vcmiclient"), 200: (1, "python stage.py after"), 300: (1, "unrelated"),
               301: (1, f"tail -f {stage}/job.log")}
    labels = {"local.heroes.demo": 100, "local.heroes.demoev": 200, "local.heroes.demo-other": 300}
    calls, signals = [], []

    def run(command, **options):
        calls.append(command)

        class Done:
            returncode = 0
            stdout = ""
        if command[:2] == ["launchctl", "bootout"]:
            label = command[2].rsplit("/", 1)[1]
            running.pop(labels[label], None)
        return Done()

    monkeypatch.setattr(stop_stage.subprocess, "run", run)
    monkeypatch.setattr(stop_stage, "processes", lambda: dict(running))
    monkeypatch.setattr(stop_stage, "job_pid", lambda label: labels.get(label))
    monkeypatch.setattr(stop_stage.time, "sleep", lambda seconds: None)

    def kill(pid, signum):
        signals.append((pid, signum))
        if signum == signal.SIGKILL or pid != 102:
            running.pop(pid, None)

    monkeypatch.setattr(stop_stage.os, "kill", kill)
    report = stop_stage.stop(stage, uid=501)
    assert [command[2] for command in calls if command[:2] == ["launchctl", "bootout"]] == \
        ["gui/501/local.heroes.demoev", "gui/501/local.heroes.demo"]
    assert {pid for pid, _ in signals} == {101, 102}
    assert (102, signal.SIGKILL) in signals
    assert 300 in running and all(pid != 300 for pid, _ in signals)
    assert [job["state"] for job in report["jobs"]] == ["stopped", "stopped"]
    assert report["left"] == [[301, f"tail -f {stage}/job.log"]]


def test_main_writes_the_report_when_the_time_has_come(tmp_path, monkeypatch):
    stage = stage_folder(tmp_path, job="round 3\n", after="waiting\n")
    monkeypatch.setattr(stop_stage, "stop", lambda folder, uid: {"time": "now", "jobs": [], "left": []})
    assert stop_stage.main([str(stage), "--note", "the time limit"]) == 0
    assert json.loads((stage / "stop.json").read_text())["note"] == "the time limit"


def test_main_refuses_a_folder_that_is_not_a_stage(tmp_path):
    with pytest.raises(SystemExit):
        stop_stage.main([str(tmp_path)])
