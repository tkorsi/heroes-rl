"""tools/experiments/pipeline.py with a stand-in trainer: a run that the GPU failed is started again with its seed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))
import pipeline  # noqa: E402

# Called as the pipeline calls Python: TRAINER -m heroes train GAMES --state STATE --seed SEED. What each attempt at an
# update does comes from the state's plan.json, {update: [outcome, ...]}; an update without one is "ok".
TRAINER = """#!{python}
import json, os, signal, sys
from pathlib import Path
arguments = sys.argv[1:]
games = int(arguments[3])
state = Path(arguments[arguments.index("--state") + 1])
seed = int(arguments[arguments.index("--seed") + 1])
update = json.loads((state / "latest.json").read_text())["updates"] + 1
plan = json.loads((state / "plan.json").read_text()) if (state / "plan.json").exists() else {{}}
with (state / "calls.jsonl").open("a") as stream:
    stream.write(json.dumps({{"update": update, "seed": seed}}) + "\\n")
attempt = sum(json.loads(line)["update"] == update for line in (state / "calls.jsonl").read_text().splitlines())
outcome = (plan.get(str(update)) or ["ok"])[min(attempt, len(plan.get(str(update)) or ["ok"])) - 1]
with (state / "log.jsonl").open("a") as stream:
    for number in range(games):
        stream.write(json.dumps({{"event": "game", "update": update, "status": "completed", "seed": seed}}) + "\\n")
sys.stdout.flush()
if outcome == "gpu":
    print("libc++abi: terminating due to uncaught exception of type std::runtime_error: [METAL] Command buffer "
          "execution failed: Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)",
          file=sys.stderr, flush=True)
    os.kill(os.getpid(), signal.SIGTERM)
if outcome == "killed":
    os.kill(os.getpid(), signal.SIGTERM)
if outcome == "error":
    print("MemoryError: MLX peak memory exceeded the declared reserve", file=sys.stderr)
    sys.exit(1)
with (state / "log.jsonl").open("a") as stream:
    stream.write(json.dumps({{"event": "update", "update": update}}) + "\\n")
(state / "latest.json").write_text(json.dumps({{"updates": update}}))
"""


def _stage(tmp_path, plans):
    tmp_path.mkdir(parents=True, exist_ok=True)
    trainer = tmp_path / "trainer"
    trainer.write_text(TRAINER.format(python=sys.executable))
    trainer.chmod(0o755)
    root = tmp_path / "stage"
    for arm, plan in plans.items():
        state = root / "arms" / arm
        state.mkdir(parents=True)
        (state / "latest.json").write_text(json.dumps({"updates": 0}))
        (state / "plan.json").write_text(json.dumps(plan))
    return trainer, root


def _run(trainer, root, arms, last=2):
    code = pipeline.main([str(root), "--arms", *arms, "--first", "1", "--last", str(last), "--seed-base", "100",
                          "--parent-updates", "0", "--games", "2", "--python", str(trainer), "--source",
                          str(root.parent), "--poll", "0.02"])
    events = [json.loads(line) for line in (root / "pipeline.jsonl").read_text().splitlines()]
    calls = {arm: [json.loads(line) for line in (root / "arms" / arm / "calls.jsonl").read_text().splitlines()]
             for arm in arms}
    return code, events, calls


def _updates(root, arm):
    return json.loads((root / "arms" / arm / "latest.json").read_text())["updates"]


def test_a_run_the_gpu_failed_is_started_again_with_its_seed_and_the_stage_goes_on(tmp_path):
    trainer, root = _stage(tmp_path, {"A": {"1": ["gpu", "ok"]}, "B": {}})
    code, events, calls = _run(trainer, root, ["A", "B"])
    assert code == 0 and events[-1]["event"] == "done"
    assert [(e["arm"], e["status"]) for e in events if e["event"] == "exit"].count(("A", -15)) == 1
    again = [e for e in events if e["event"] == "again"]
    assert [(e["arm"], e["round"], e["update"], e["attempt"]) for e in again] == [("A", 1, 1, 2)]
    # The same seed, so the same draws; then the next round with its own.
    assert [(c["update"], c["seed"]) for c in calls["A"]] == [(1, 101), (1, 101), (2, 102)]
    assert [(c["update"], c["seed"]) for c in calls["B"]] == [(1, 101), (2, 102)]
    assert _updates(root, "A") == 2 and _updates(root, "B") == 2
    # The log keeps the message the retry was decided on.
    assert pipeline.GPU_FAILURE.decode() in (root / "logs" / "A.log").read_text()


def test_the_gpu_failing_past_its_retries_stops_the_stage(tmp_path):
    trainer, root = _stage(tmp_path, {"A": {"1": ["gpu", "gpu", "gpu"]}})
    code, events, calls = _run(trainer, root, ["A"])
    assert [e["attempt"] for e in events if e["event"] == "again"] == [2, 3] == list(
        range(2, pipeline.GPU_RETRIES + 2))
    assert len(calls["A"]) == pipeline.GPU_RETRIES + 1 and _updates(root, "A") == 0
    assert events[-2]["event"] == "stopped" and events[-1]["event"] == "ended early"


def test_any_other_failure_stops_the_stage_as_before(tmp_path):
    for outcome in ("error", "killed"):  # an exit status of its own; a signal without the GPU's message
        trainer, root = _stage(tmp_path / outcome, {"A": {"1": [outcome, "ok"]}})
        code, events, calls = _run(trainer, root, ["A"])
        assert not [e for e in events if e["event"] == "again"] and len(calls["A"]) == 1
        assert events[-2]["event"] == "stopped" and events[-1]["event"] == "ended early"
        assert _updates(root, "A") == 0


def test_a_run_that_saved_its_update_is_not_started_again(tmp_path):
    """A run killed after its update was saved has nothing to play again: the driver stops, as for any failure."""
    trainer, root = _stage(tmp_path, {"A": {}})
    state = root / "arms" / "A"
    log = root / "logs" / "A.log"
    log.parent.mkdir(parents=True)
    run = pipeline.Run("A", 1, state, 1, 2, [str(trainer), "-m", "heroes", "train", "2", "--state", str(state),
                                            "--seed", "101"], str(root.parent), log, None)
    run.process.wait()
    run.poll()
    assert run.exited is not None and _updates(root, "A") == 1
    run.process.returncode = -6  # as if it had been killed after saving
    log.write_text(log.read_text() + pipeline.GPU_FAILURE.decode() + "\n")
    assert not run.gpu_failed()
