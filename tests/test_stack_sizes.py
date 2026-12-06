"""Neutral stack sizes shown to the policy: the engine's band, the contract, the map features and the parent tool."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from heroes import actor, checkpoint
from heroes.engine import process
from heroes.engine.env import Env, Limits, NativeEnv
from heroes.game import contract as c
from heroes.game import guard
from heroes.model import policy

BAND_COLUMNS = list(range(32 + policy.BAND_BIT, 32 + policy.BAND_BIT + c.STACK_SIZE_BANDS))


def test_a_band_is_a_thermometer_in_the_upper_bits_of_the_subtype():
    plain = policy.object_row(54, 37, "neutral")
    assert policy.object_row(54, 37, "neutral", 0) == plain and len(plain) == 67
    for band in range(1, c.STACK_SIZE_BANDS + 1):
        row = policy.object_row(54, 37, "neutral", band)
        assert len(row) == 67
        assert [row[column] for column in BAND_COLUMNS] == [1.0] * band + [0.0] * (c.STACK_SIZE_BANDS - band)
        others = [index for index in range(67) if index not in BAND_COLUMNS]
        assert [row[index] for index in others] == [plain[index] for index in others]  # kind, subtype and owner
    assert all(plain[column] == 0.0 for column in BAND_COLUMNS)
    for bad in ((54, 1 << 16, "neutral", 3), (54, 37, "neutral", 10), (54, 37, "neutral", -1)):
        with pytest.raises(ValueError, match="band"):
            policy.object_row(*bad)


def test_the_contract_carries_a_band_only_where_one_is_shown():
    shown = c.ObjectView("object-1", (2, 3, 0), 54, 37, "neutral", 4)
    plain = c.ObjectView("object-2", (2, 4, 0), 53, 1, "neutral")
    assert plain.quantity is None
    assert c._wire(shown)["quantity"] == 4 and "quantity" not in c._wire(plain)  # an older stream is unchanged
    for bad in (0, 10, True, "4"):
        with pytest.raises(ValueError):
            c.ObjectView("object-1", (2, 3, 0), 54, 37, "neutral", bad)
    decoded = c._decode_simple({"handle": "object-1", "position": [2, 3, 0], "kind": 54, "subtype": 37,
                                "owner": "neutral", "quantity": 4}, c.ObjectView, ("position",))
    assert decoded == shown
    # A window naming the object reads as it always did: the band is a map feature only.
    assert all(name != "quantity" for name, *_ in policy._field_plan(c.ObjectView))
    assert policy._semantic(shown) == policy._semantic(replace(shown, quantity=None))


def _zeroed(model):
    with torch.no_grad():
        model.object_encoder[0].weight[:, BAND_COLUMNS] = 0.0
    return model


def _engine_with_bands(fake_engine, **script):
    engine = fake_engine(**script)
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir(exist_ok=True)
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_STACK_SIZE")
    process.shows_stack_sizes.cache_clear()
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
def test_with_zero_band_weights_a_game_is_the_same_with_and_without_bands(fake_engine, tmp_path, native):
    engine = _engine_with_bands(fake_engine, days=6, map=8, stacks=True)
    if native and not NativeEnv.usable(engine):
        pytest.skip("native seats are not available here")
    engine.check()
    model = _zeroed(checkpoint.fresh(learning_rate=3e-4).model.eval())
    games = {bands: _play(replace(engine, stack_sizes=bands), model, tmp_path / f"game-{bands}", native)
             for bands in (False, True)}
    without, shown = games[False], games[True]
    assert without.status == shown.status == "completed", (without.detail, shown.detail)
    for name in ("decisions", "actions", "log_probs", "values"):
        assert getattr(shown.trajectory, name) == getattr(without.trajectory, name), name
    # The update reads the bands all the same: the stacks' rows differ in the band columns alone.
    (rows_without, which_without, cells_without), (rows_shown, which_shown, cells_shown) = map(_arrays, (without, shown))
    assert np.array_equal(cells_without, cells_shown)
    plain, banded = rows_without[which_without], rows_shown[which_shown]
    changed = np.flatnonzero((plain != banded).any(axis=1))
    assert len(changed) > 0
    assert (plain[changed][:, BAND_COLUMNS] == 0).all() and (banded[changed][:, BAND_COLUMNS].sum(axis=1) >= 1).all()
    others = [index for index in range(67) if index not in BAND_COLUMNS]
    assert np.array_equal(plain[:, others], banded[:, others])


def test_python_and_native_seats_see_the_same_bands(fake_engine, tmp_path):
    engine = replace(_engine_with_bands(fake_engine, days=6, map=8), stack_sizes=True)
    if not NativeEnv.usable(engine):
        pytest.skip("native seats are not available here")
    model = checkpoint.fresh(learning_rate=3e-4).model.eval()
    with torch.no_grad():  # weights that read the bands, so that a band out of place would change the game
        model.object_encoder[0].weight[:, BAND_COLUMNS] = torch.linspace(-0.5, 0.5, 16 * 9).reshape(16, 9)
    python, native = (_play(engine, model, tmp_path / f"game-{flag}", flag) for flag in (False, True))
    assert python.status == native.status == "completed"
    for name in ("decisions", "actions", "log_probs", "values"):
        assert getattr(native.trajectory, name) == getattr(python.trajectory, name), name
    for found, expected in zip(_arrays(native), _arrays(python)):
        assert np.array_equal(found, expected)
    zero = _play(engine, _zeroed(checkpoint.fresh(learning_rate=3e-4).model.eval()), tmp_path / "zero", False)
    assert zero.trajectory.values != python.trajectory.values  # the bands were read


def test_stack_sizes_need_an_engine_that_can_show_them(fake_engine, tmp_path):
    engine = replace(fake_engine(), stack_sizes=True)
    (tmp_path / "data" / "Data").mkdir(parents=True, exist_ok=True)
    process.shows_stack_sizes.cache_clear()
    with pytest.raises(RuntimeError, match="cannot show stack sizes"):
        engine.check()
    _engine_with_bands(fake_engine)
    engine.check()
    from heroes.config import Config
    assert Config().stack_sizes is False and Config().engine().stack_sizes is False  # off by default
    assert replace(Config(), stack_sizes=True).engine().stack_sizes is True


def test_training_with_stack_sizes_logs_the_setting(fake_engine, tmp_path):
    from heroes.__main__ import main
    engine = fake_engine(days=4, winner=0, map=8)
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--stack-sizes", "--state",
                 str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"), "--vcmi", str(engine.binary),
                 "--game-data", str(engine.data), "--backend", "torch"]
    process.shows_stack_sizes.cache_clear()
    with pytest.raises(RuntimeError, match="cannot show stack sizes"):  # refused before any game
        main(arguments)
    _engine_with_bands(fake_engine, days=4, winner=0, map=8)
    main(arguments)
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    assert records[0]["event"] == "start" and records[0]["stack_sizes"] is True
    assert sum(record["event"] == "game" for record in records) == 2
    assert any(record["event"] == "update" for record in records)


def _trained_payload(tmp_path, touch_bands=False):
    """A saved checkpoint after one Adam step whose gradient leaves the band columns alone (or not)."""
    state = checkpoint.fresh(learning_rate=3e-4, seed=3)
    weight = state.model.object_encoder[0].weight
    gradient = torch.ones_like(weight)
    if not touch_bands:
        gradient[:, BAND_COLUMNS] = 0.0
    for parameter in state.model.parameters():
        parameter.grad = torch.zeros_like(parameter)
    weight.grad = gradient
    state.optimizer.step()
    path = checkpoint.save(tmp_path / ("touched" if touch_bands else "untouched"), state)
    return path, state


def test_the_parent_tool_zeroes_band_weights_that_never_had_input(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))
    import stack_size_parent
    path, state = _trained_payload(tmp_path)
    latest = path.parent.parent / "latest.json"
    out, out_latest = tmp_path / "parent-bands.pt", tmp_path / "parent-bands-latest.json"
    stack_size_parent.main([str(path), str(out), "--latest", str(latest), str(out_latest)])
    derived = checkpoint.load(out, learning_rate=3e-4)
    before, after = state.model.state_dict(), derived.model.state_dict()
    assert torch.count_nonzero(after["object_encoder.0.weight"][:, BAND_COLUMNS]) == 0
    assert torch.count_nonzero(before["object_encoder.0.weight"][:, BAND_COLUMNS]) > 0
    others = [index for index in range(67) if index not in BAND_COLUMNS]
    assert torch.equal(after["object_encoder.0.weight"][:, others], before["object_encoder.0.weight"][:, others])
    assert all(torch.equal(value, before[name]) for name, value in after.items() if name != "object_encoder.0.weight")
    assert derived.progress == state.progress
    assert json.loads(out_latest.read_text())["weights_sha256"] == policy.weights_sha256(derived.model)
    with pytest.raises(SystemExit, match="exists"):
        stack_size_parent.main([str(path), str(out)])
    touched, _ = _trained_payload(tmp_path, touch_bands=True)
    with pytest.raises(ValueError, match="have been used"):
        stack_size_parent.main([str(touched), str(tmp_path / "refused.pt")])
    assert not (tmp_path / "refused.pt").exists()
