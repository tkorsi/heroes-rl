"""A stage trained on in segments with a registered rule read between them (tools/experiments/segments.py), against
fake stage folders: nothing is prepared, started or played."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))
import segments  # noqa: E402

PRIMARY = {"at or above parity, day 14": 1, "Nullkiller won before day 14": -1}
NEUTRAL = {"with": 30, "without": 28, "pairs_with": 1, "pairs_without": 1, "p": 0.9}
BETTER = {"with": 60, "without": 30, "pairs_with": 2, "pairs_without": 0, "p": 0.002}
WORSE = {"with": 30, "without": 60, "pairs_with": 0, "pairs_without": 2, "p": 0.002}


def make_segment(curriculum, name, update, rows, done=True):
    """A prepared segment whose follow-up is done, with its benchmark's contrast rows."""
    stage = curriculum / "stages" / name
    (stage / "analysis").mkdir(parents=True)
    (stage / "spec.json").write_text(json.dumps({
        "name": name, "source": str(curriculum / f"src-{name}"), "python": "python", "parent": {"updates": update - 12},
        "evaluate": {"updates": [update]}, "contrasts": {"standing": [["SGa", "Ga"], ["SGb", "Gb"]]}}))
    (stage / "after.status").write_text(f"x {name}: the follow-up started; waiting\n"
                                        + (f"y {name}: the follow-up is done\n" if done else ""))
    gates = {"policies": {"Ga-%d" % update: {"counts": {"games": 236, "wins": 0}}},
             "contrasts": {"standing": {"at or above parity, day 14": rows[0], "Nullkiller won before day 14": rows[1]}}}
    (stage / "analysis" / f"gates_{update}.json").write_text(json.dumps(gates))
    return stage


class Fake:
    """``stage.py extend`` makes the next segment with the rows queued for it; ``resume`` records the start."""

    def __init__(self, curriculum, queued):
        self.curriculum, self.queued, self.calls = curriculum, list(queued), []

    def __call__(self, command, cwd=None, capture_output=None, text=None):
        name = command[4] if command[2] == "extend" else Path(command[3]).name
        self.calls.append((command[2], command[3], name, cwd))
        if command[2] == "extend":
            previous = json.loads((Path(command[3]) / "spec.json").read_text())
            make_segment(self.curriculum, command[4], previous["evaluate"]["updates"][-1] + 12, self.queued.pop(0))
        return SimpleNamespace(returncode=0, stdout=f"{command[2]} ok\n", stderr="")


def test_a_measure_helps_or_harms_only_with_its_p_and_enough_pairs():
    assert segments.verdict(BETTER, 1, 2)["helps"] and not segments.verdict(BETTER, 1, 2)["harms"]
    assert segments.verdict(BETTER, -1, 2)["harms"] and not segments.verdict(BETTER, -1, 2)["helps"]
    assert not segments.verdict({**BETTER, "pairs_with": 1, "pairs_without": 1}, 1, 2)["helps"]  # both pairs needed
    assert segments.verdict({**BETTER, "pairs_with": 3, "pairs_without": 1}, 1, 4)["helps"]  # three of four
    assert not segments.verdict({**BETTER, "p": 0.03}, 1, 2)["helps"]  # above 0.017: does not help ...
    assert segments.verdict({**WORSE, "p": 0.03}, 1, 2)["harms"]  # ... but below 0.05 harms
    assert not segments.verdict({**BETTER, "p": None}, 1, 2)["helps"]
    assert segments.pairs_needed(1) == 1 and segments.pairs_needed(6) == 3


def test_the_chain_prepares_and_starts_each_next_segment_and_ends_with_the_verdict(tmp_path):
    first = make_segment(tmp_path, "big-1", 2132, (NEUTRAL, NEUTRAL))
    fake = Fake(tmp_path, [(WORSE, NEUTRAL), (NEUTRAL, NEUTRAL), (BETTER, NEUTRAL)])
    assert segments.run(first, 4, "standing", PRIMARY, repository=tmp_path / "repo", command=fake,
                        sleep=lambda _: pytest.fail("no segment should be waited for")) == 0
    assert [(call[0], call[2]) for call in fake.calls] == [
        ("extend", "big-2"), ("resume", "big-2"), ("extend", "big-3"), ("resume", "big-3"), ("extend", "big-4"),
        ("resume", "big-4")]
    assert fake.calls[0][3] == tmp_path / "repo" and fake.calls[1][3] == str(tmp_path / "src-big-2")
    assert (tmp_path / "chain" / "active.txt").read_text() == "big-2\nbig-3\nbig-4\n"
    lines = (first / "segments.status").read_text().splitlines()
    assert any(line.split(" ", 2)[2].startswith("big-2 read at 2144: helps [], harms ['at or above parity, day 14']")
               for line in lines)
    assert lines[-1].endswith(
        "the chain ended after big-4: adopted (helps ['at or above parity, day 14'], harms [])")
    reading = json.loads((tmp_path / "stages/big-4/analysis/segment.json").read_text())
    assert reading["update"] == 2168 and reading["helps"] == ["at or above parity, day 14"] and reading["pairs"] == 2
    assert reading["counts"] == {"Ga-2168": {"games": 236, "wins": 0}}


def test_one_measure_harmed_at_two_segments_in_a_row_ends_the_chain(tmp_path):
    first = make_segment(tmp_path, "big-1", 2132, (NEUTRAL, BETTER))  # Nullkiller won early more often: harms
    fake = Fake(tmp_path, [(WORSE, BETTER)])
    assert segments.run(first, 4, "standing", PRIMARY, command=fake, sleep=lambda _: None) == 0
    assert [(call[0], call[2]) for call in fake.calls] == [("extend", "big-2"), ("resume", "big-2")]
    assert (first / "segments.status").read_text().splitlines()[-1].endswith(
        "the chain ended: Nullkiller won before day 14 harmed at big-2 and at the segment before; not adopted")


def test_a_follow_up_that_stopped_ends_the_chain_and_one_still_running_is_waited_for(tmp_path):
    first = make_segment(tmp_path, "big-1", 2132, (NEUTRAL, NEUTRAL), done=False)
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        with (first / "after.status").open("a") as stream:
            stream.write("z big-1: stopped: gates.py failed\n")

    fake = Fake(tmp_path, [])
    assert segments.run(first, 2, "standing", PRIMARY, poll=5, command=fake, sleep=sleep) == 1
    assert waits == [5] and fake.calls == []
    assert "the follow-up stopped on a problem" in (first / "segments.status").read_text().splitlines()[-1]
    # A follow-up run again after it stopped counts from its last start.
    with (first / "after.status").open("a") as stream:
        stream.write("w big-1: the follow-up started; waiting\nv big-1: the follow-up is done\n")
    assert segments.follow_up(first) == "done"


def test_run_again_it_reads_again_and_starts_only_what_was_never_started(tmp_path):
    first = make_segment(tmp_path, "big-1", 2132, (NEUTRAL, NEUTRAL))
    second = make_segment(tmp_path, "big-2", 2144, (NEUTRAL, NEUTRAL), done=False)
    (second / "job.log").write_text("training\n")  # started before: the resume agent's to bring back
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        (second / "after.status").write_text("big-2: the follow-up started\nbig-2: the follow-up is done\n")

    fake = Fake(tmp_path, [])
    assert segments.run(first, 2, "standing", PRIMARY, command=fake, sleep=sleep) == 0
    assert fake.calls == [] and len(waits) == 1
    assert (tmp_path / "chain" / "active.txt").read_text() == "big-2\n"
    assert (first / "segments.status").read_text().splitlines()[-1].endswith(
        "the chain ended after big-2: not adopted (helps [], harms [])")
    # A segment prepared but never started (the chain stopped between the two) is started.
    third = make_segment(tmp_path, "big-3", 2156, (NEUTRAL, NEUTRAL), done=False)
    (third / "after.status").unlink()
    fake = Fake(tmp_path, [])

    def finish(seconds):
        (third / "after.status").write_text("big-3: the follow-up started\nbig-3: the follow-up is done\n")

    assert segments.run(first, 3, "standing", PRIMARY, command=fake, sleep=finish) == 0
    assert [(call[0], call[2]) for call in fake.calls] == [("resume", "big-3")]
    assert (tmp_path / "chain" / "active.txt").read_text() == "big-2\nbig-3\n"


def test_a_dry_run_reads_and_notes_only(tmp_path, capsys):
    first = make_segment(tmp_path, "big-1", 2132, (BETTER, NEUTRAL))
    fake = Fake(tmp_path, [])
    assert segments.run(first, 2, "standing", PRIMARY, dry=True, command=fake) == 0
    assert fake.calls == [] and not (first / "segments.status").exists()
    assert not (first / "analysis" / "segment.json").exists()
    assert "would prepare big-2 from big-1" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="MEASURE"):
        segments.parse_primary(["parity"])
    with pytest.raises(SystemExit, match="-1"):
        segments.segment_name(tmp_path / "big-2", 3)
