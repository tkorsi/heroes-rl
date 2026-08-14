"""A line trained on in segments (tools/experiments/line_chain.sh), against fake stage folders and a fake interpreter
that only records its calls: nothing is prepared, started or played."""
import os
from pathlib import Path
import subprocess

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "experiments" / "line_chain.sh"
DONE = "LAUNCHD-RUN-EXIT 0\n"
PASSED = "2026-12-14 12:00:00 stand2-1: training readout: exit 0; validity: every update passed; 24 notes\n"
FAKE = """#!/bin/sh
# "stage.py extend S N --commit C" prepares N; "stage.py resume STAGE" starts it, and with FAKE_ENDS it ends at once.
echo "$*" >> "$LINE_CHAIN_CUR/calls.txt"
case "$2" in
  extend) mkdir -p "$LINE_CHAIN_CUR/stages/$4" "$LINE_CHAIN_CUR/src-$4"; echo '{}' > "$LINE_CHAIN_CUR/stages/$4/spec.json" ;;
  resume) echo started > "$3/job.log"
          if [ -n "${FAKE_ENDS:-}" ]; then echo "LAUNCHD-RUN-EXIT 0" >> "$3/job.log"; echo "$FAKE_ENDS" > "$3/after.log"; fi ;;
esac
"""


def curriculum(tmp_path, job=DONE, after=PASSED):
    """A curriculum with segment 1 of the line "ln" prepared, and its training job and readout as given."""
    cur = tmp_path / "cur"
    stage = cur / "stages" / "ln-1"
    stage.mkdir(parents=True)
    (cur / "src-ln-1").mkdir()
    (cur / "chain").mkdir()
    (cur / "chain" / "active.txt").write_text("")
    (stage / "spec.json").write_text("{}")
    (stage / "job.log").write_text("round 12\n" + job)
    (stage / "after.log").write_text(after)
    fake = tmp_path / "fakepy"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    (tmp_path / "repo").mkdir()
    return cur


def chain(cur, last=3, ends=PASSED.strip()):
    env = dict(os.environ, LINE_CHAIN_CUR=str(cur), LINE_CHAIN_PY=str(cur.parent / "fakepy"),
               LINE_CHAIN_REPO=str(cur.parent / "repo"), FAKE_ENDS=ends)
    done = subprocess.run(["/bin/sh", str(SCRIPT), "ln", str(last), "abc123"], env=env, capture_output=True,
                          text=True, timeout=30)
    calls = (cur / "calls.txt").read_text().splitlines() if (cur / "calls.txt").exists() else []
    return done, calls


def test_each_segment_that_trained_and_passed_its_readout_brings_the_next_from_the_commit(tmp_path):
    cur = curriculum(tmp_path)
    done, calls = chain(cur)
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls == [
        f"{cur}/src-ln-1/tools/experiments/stage.py extend {cur}/stages/ln-1 ln-2 --commit abc123",
        f"tools/experiments/stage.py resume {cur}/stages/ln-2",
        f"{cur}/src-ln-1/tools/experiments/stage.py extend {cur}/stages/ln-2 ln-3 --commit abc123",
        f"tools/experiments/stage.py resume {cur}/stages/ln-3"]
    assert (cur / "chain" / "active.txt").read_text() == "ln-2\nln-3\n"
    assert "segment 3 was started" in done.stdout


def test_a_training_job_that_ended_otherwise_or_a_readout_with_a_problem_ends_the_chain(tmp_path):
    cur = curriculum(tmp_path / "job", job="LAUNCHD-RUN-EXIT 1\n")
    done, calls = chain(cur)
    assert done.returncode == 1 and calls == [] and "LAUNCHD-RUN-EXIT 1" in done.stdout
    cur = curriculum(tmp_path / "readout", after="x: training readout: exit 1; validity: problems at 2169\n")
    done, calls = chain(cur)
    assert done.returncode == 1 and calls == [] and "problems at 2169" in done.stdout
    cur = curriculum(tmp_path / "later")
    done, calls = chain(cur, ends="x: training readout: exit 1; validity: problems at 2181")
    assert done.returncode == 1 and len(calls) == 2 and "ln-2: x: training readout: exit 1" in done.stdout
    assert not (cur / "stages" / "ln-3").exists()


def test_the_stop_file_ends_the_chain_before_the_next_segment(tmp_path):
    cur = curriculum(tmp_path)
    (cur / "chain" / "ln.stop").write_text("")
    done, calls = chain(cur)
    assert done.returncode == 0 and calls == [] and "the chain ends before ln-2" in done.stdout


def test_run_again_it_prepares_and_starts_only_what_does_not_exist(tmp_path):
    cur = curriculum(tmp_path)
    chain(cur, last=2)
    (cur / "calls.txt").unlink()
    done, calls = chain(cur, last=2)
    assert done.returncode == 0 and calls == [] and "ln-2 was started before" in done.stdout
    assert (cur / "chain" / "active.txt").read_text() == "ln-2\n"
