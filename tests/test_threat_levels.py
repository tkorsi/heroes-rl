"""Neutral stacks' threat levels shown to the policy: the contract, the map features, the engine option, the parent
tool and the benchmark command of a stage (journal, 2026-12-12)."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from heroes import actor, checkpoint
from heroes.engine import process
from heroes.engine.env import Env, Limits, NativeEnv
from heroes.game import contract as c
from heroes.game import guard
from heroes.model import policy

THREAT_COLUMNS = list(range(policy.THREAT_BIT, policy.THREAT_BIT + c.THREAT_LEVELS))
BAND_COLUMNS = list(range(32 + policy.BAND_BIT, 32 + policy.BAND_BIT + c.STACK_SIZE_BANDS))
TOOLS = Path(__file__).resolve().parents[1] / "tools" / "experiments"


def test_a_threat_level_is_a_thermometer_in_the_upper_bits_of_the_kind():
    plain = policy.object_row(54, 37, "neutral")
    assert policy.object_row(54, 37, "neutral", 0, 0) == plain and len(plain) == 67
    others = [index for index in range(67) if index not in THREAT_COLUMNS]
    for threat in range(1, c.THREAT_LEVELS + 1):
        row = policy.object_row(54, 37, "neutral", 0, threat)
        assert len(row) == 67
        assert [row[column] for column in THREAT_COLUMNS] == [1.0] * threat + [0.0] * (c.THREAT_LEVELS - threat)
        assert [row[index] for index in others] == [plain[index] for index in others]  # kind, subtype and owner
    assert all(plain[column] == 0.0 for column in THREAT_COLUMNS)
    assert not set(THREAT_COLUMNS) & set(BAND_COLUMNS)  # a band and a threat level never share an input
    both = policy.object_row(54, 37, "neutral", 4, 7)
    assert [both[column] for column in BAND_COLUMNS] == [policy.object_row(54, 37, "neutral", 4)[column]
                                                        for column in BAND_COLUMNS]
    assert [both[column] for column in THREAT_COLUMNS] == [1.0] * 7 + [0.0] * 5
    for bad in ((1 << 16, 37, "neutral", 0, 3), (54, 37, "neutral", 0, 13), (54, 37, "neutral", 0, -1)):
        with pytest.raises(ValueError, match="threat"):
            policy.object_row(*bad)


def test_the_contract_carries_a_threat_level_only_where_one_is_shown():
    shown = c.ObjectView("object-1", (2, 3, 0), 54, 37, "neutral", 4, 9)
    plain = c.ObjectView("object-2", (2, 4, 0), 53, 1, "neutral")
    assert plain.threat is None and replace(shown, threat=None).threat is None
    assert c._wire(shown)["threat"] == 9 and "threat" not in c._wire(plain)  # an older stream is unchanged
    assert "threat" not in c._wire(replace(shown, threat=None))
    for bad in (0, 13, True, "4"):
        with pytest.raises(ValueError):
            c.ObjectView("object-1", (2, 3, 0), 54, 37, "neutral", 4, bad)
    decoded = c._decode_simple({"handle": "object-1", "position": [2, 3, 0], "kind": 54, "subtype": 37,
                                "owner": "neutral", "quantity": 4, "threat": 9}, c.ObjectView, ("position",))
    assert decoded == shown
    # A window naming the object reads as it always did: the threat level is a map feature only.
    assert all(name not in ("quantity", "threat") for name, *_ in policy._field_plan(c.ObjectView))
    assert policy._semantic(shown) == policy._semantic(replace(shown, threat=None, quantity=None))
    assert policy.object_entries((shown, plain)) == (((2, 3, 0), 54, 37, "neutral", 4, 9), ((2, 4, 0), 53, 1, "neutral", 0, 0))


def _zeroed(model):
    with torch.no_grad():
        model.object_encoder[0].weight[:, THREAT_COLUMNS] = 0.0
    return model


def _engine_with_threats(fake_engine, **script):
    engine = fake_engine(**script)
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir(exist_ok=True)
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_STACK_SIZE EXPLORER_RL_THREAT")
    process.shows_stack_sizes.cache_clear()
    process.shows_threat_levels.cache_clear()
    return engine


def _play(engine, model, directory, native):
    env = (NativeEnv if native else Env)(engine, Limits())
    try:
        return actor.play(env, model.freeze() if native else model, actor.Job(1, 7, 0, (1, 2)), directory,
                          guard=guard.VERSION, record="arrays")
    finally:
        env.close()


def _arrays(game):
    """The learner's map objects as the update reads them: distinct rows, the row of each object and its cell."""
    from heroes.learner.compact import Compact
    trajectory = game.trajectory
    compact = trajectory.compact or Compact.from_history(trajectory.recipe, trajectory.decisions)
    return compact.descriptors, compact.object_rows, compact.object_cells


@pytest.mark.parametrize("native", [False, True])
def test_with_zero_threat_weights_a_game_is_the_same_with_and_without_threat_levels(fake_engine, tmp_path, native):
    engine = replace(_engine_with_threats(fake_engine, days=6, map=8, stacks=True), stack_sizes=True)
    if native and not NativeEnv.usable(engine):
        pytest.skip("native seats are not available here")
    engine.check()
    model = _zeroed(checkpoint.fresh(learning_rate=3e-4).model.eval())
    games = {threats: _play(replace(engine, threat_levels=threats), model, tmp_path / f"game-{threats}", native)
             for threats in (False, True)}
    without, shown = games[False], games[True]
    assert without.status == shown.status == "completed", (without.detail, shown.detail)
    for name in ("decisions", "actions", "log_probs", "values"):
        assert getattr(shown.trajectory, name) == getattr(without.trajectory, name), name
    # The update reads the threat levels all the same: the stacks' rows differ in the threat columns alone.
    (rows_without, which_without, cells_without), (rows_shown, which_shown, cells_shown) = map(_arrays, (without, shown))
    assert np.array_equal(cells_without, cells_shown)
    plain, threatened = rows_without[which_without], rows_shown[which_shown]
    changed = np.flatnonzero((plain != threatened).any(axis=1))
    assert len(changed) > 0
    assert (plain[changed][:, THREAT_COLUMNS] == 0).all()
    assert (threatened[changed][:, THREAT_COLUMNS].sum(axis=1) >= 1).all()
    others = [index for index in range(67) if index not in THREAT_COLUMNS]
    assert np.array_equal(plain[:, others], threatened[:, others])


def test_python_and_native_seats_see_the_same_threat_levels(fake_engine, tmp_path):
    engine = replace(_engine_with_threats(fake_engine, days=6, map=8), stack_sizes=True, threat_levels=True)
    if not NativeEnv.usable(engine):
        pytest.skip("native seats are not available here")
    model = checkpoint.fresh(learning_rate=3e-4).model.eval()
    with torch.no_grad():  # weights that read the threat levels, so that one out of place would change the game
        model.object_encoder[0].weight[:, THREAT_COLUMNS] = torch.linspace(-0.5, 0.5, 16 * 12).reshape(16, 12)
    python, native = (_play(engine, model, tmp_path / f"game-{flag}", flag) for flag in (False, True))
    assert python.status == native.status == "completed"
    for name in ("decisions", "actions", "log_probs", "values"):
        assert getattr(native.trajectory, name) == getattr(python.trajectory, name), name
    for found, expected in zip(_arrays(native), _arrays(python)):
        assert np.array_equal(found, expected)
    zero = _play(engine, _zeroed(checkpoint.fresh(learning_rate=3e-4).model.eval()), tmp_path / "zero", False)
    assert zero.trajectory.values != python.trajectory.values  # the threat levels were read


def test_threat_levels_need_an_engine_that_can_show_them(fake_engine, tmp_path):
    engine = replace(fake_engine(), threat_levels=True)
    (tmp_path / "data" / "Data").mkdir(parents=True, exist_ok=True)
    process.shows_threat_levels.cache_clear()
    with pytest.raises(RuntimeError, match="cannot show threat levels"):
        engine.check()
    _engine_with_threats(fake_engine)
    engine.check()
    from heroes.config import Config
    assert Config().threat_levels is False and Config().engine().threat_levels is False  # off by default
    assert replace(Config(), threat_levels=True).engine().threat_levels is True


def test_training_with_threat_levels_logs_the_setting(fake_engine, tmp_path):
    from heroes.__main__ import main
    engine = fake_engine(days=4, winner=0, map=8)
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--threat-levels", "--state",
                 str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"), "--vcmi", str(engine.binary),
                 "--game-data", str(engine.data), "--backend", "torch"]
    process.shows_threat_levels.cache_clear()
    with pytest.raises(RuntimeError, match="cannot show threat levels"):  # refused before any game
        main(arguments)
    _engine_with_threats(fake_engine, days=4, winner=0, map=8)
    main(arguments)
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    assert records[0]["event"] == "start" and records[0]["threat_levels"] is True
    assert records[0]["stack_sizes"] is False
    assert sum(record["event"] == "game" for record in records) == 2
    assert any(record["event"] == "update" for record in records)


def _trained_state(directory, touch_threats=False):
    """A saved state after one Adam step whose gradient leaves the threat columns alone (or not)."""
    state = checkpoint.fresh(learning_rate=3e-4, seed=3)
    weight = state.model.object_encoder[0].weight
    gradient = torch.ones_like(weight)
    if not touch_threats:
        gradient[:, THREAT_COLUMNS] = 0.0
    for parameter in state.model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    weight.grad = gradient
    state.optimizer.step()
    path = checkpoint.save(directory, state)
    return path, state


def test_the_parent_tool_zeroes_threat_weights_that_never_had_input(tmp_path):
    sys.path.insert(0, str(TOOLS))
    import threat_parent
    path, state = _trained_state(tmp_path / "arm")
    update = state.updates
    out = tmp_path / "derived"
    threat_parent.main([str(tmp_path / "arm"), str(update), str(out)])
    derived_path = out / "checkpoints" / path.name
    derived = checkpoint.load(derived_path, learning_rate=3e-4)
    before, after = state.model.state_dict(), derived.model.state_dict()
    assert torch.count_nonzero(after["object_encoder.0.weight"][:, THREAT_COLUMNS]) == 0
    assert torch.count_nonzero(before["object_encoder.0.weight"][:, THREAT_COLUMNS]) > 0
    others = [index for index in range(67) if index not in THREAT_COLUMNS]
    assert torch.equal(after["object_encoder.0.weight"][:, others], before["object_encoder.0.weight"][:, others])
    assert all(torch.equal(value, before[name]) for name, value in after.items() if name != "object_encoder.0.weight")
    assert derived.progress == state.progress
    latest = json.loads((out / "latest.json").read_text())
    assert latest["weights_sha256"] == policy.weights_sha256(derived.model)
    assert latest["checkpoint"] == f"checkpoints/{path.name}" and latest["updates"] == update
    assert not (tmp_path / "derived.partial").exists()
    with pytest.raises(SystemExit, match="exists"):
        threat_parent.main([str(tmp_path / "arm"), str(update), str(out)])
    _trained_state(tmp_path / "touched", touch_threats=True)
    with pytest.raises(ValueError, match="have been used"):
        threat_parent.main([str(tmp_path / "touched"), str(update), str(tmp_path / "refused")])
    assert not (tmp_path / "refused").exists()


def test_a_stage_benchmarks_an_arm_with_the_threat_levels_it_trained_with(tmp_path):
    sys.path.insert(0, str(TOOLS))
    import stage
    spec = {"stage": str(tmp_path / "stage"), "python": "python", "vcmi": "vcmiclient", "common": "--stack-sizes",
            "evaluate": {"seed": 7, "workers": 2},
            "arms": [{"name": "A", "settings": ""}, {"name": "T", "settings": "--threat-levels --learning-rate 3e-3"}]}
    commands = {arm: stage.benchmark_command(spec, arm, 2144, None, ["m.vmap"])[3] for arm in ("A", "T")}
    assert "--threat-levels" not in commands["A"] and commands["T"].count("--threat-levels") == 1
    assert all("--stack-sizes" in command for command in commands.values())
    spec["common"] += " --threat-levels"
    assert "--threat-levels" in stage.benchmark_command(spec, "A", 2144, None, ["m.vmap"])[3]
