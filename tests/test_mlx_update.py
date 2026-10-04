"""The MLX update on scripted games, against the torch reference. Needs an Apple GPU."""
from dataclasses import replace

import pytest
import torch

from heroes import actor
from heroes.learner.ppo import PPOConfig
from heroes.learner.ppo import update as reference_update
from heroes.model.policy import ContextualActorCritic

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="the MLX update needs an Apple GPU")


def _pair(play_fake, **script):
    """One scripted game as two equal trajectories: typed frames for torch, a recipe for MLX."""
    trajectory = play_fake(**script).trajectory
    return replace(trajectory), actor.compile_recipe(play_fake.model, trajectory)


def _copy(model):
    twin = ContextualActorCritic(model.config)
    twin.load_state_dict(model.state_dict())
    for parameter in twin.parameters():
        parameter.requires_grad_(True)
    return twin, torch.optim.Adam(twin.parameters(), lr=3e-4)


def _run(update, model, trajectories, config, seed=0):
    twin, optimizer = _copy(model)
    report = update(twin, optimizer, trajectories, config=config, generator=torch.Generator().manual_seed(seed))
    return twin, report


def _metrics(report):
    return (report.policy_loss, report.value_loss, report.approximate_kl, report.clip_fraction)


def test_the_mlx_update_follows_the_reference(play_fake):
    from heroes.learner.mlx.update import update as mlx_update
    pairs = [_pair(play_fake, learner=0, days=9, winner=0), _pair(play_fake, learner=1, days=7, winner=0)]
    config = PPOConfig(decisions_per_window=2, windows_per_minibatch=2)
    _, expected = _run(reference_update, play_fake.model, [typed for typed, _ in pairs], config)
    model, report = _run(mlx_update, play_fake.model, [compiled for _, compiled in pairs], config)
    assert (report.samples, report.optimizer_steps) == (expected.samples, expected.optimizer_steps) == (16, 5)
    assert _metrics(report) == pytest.approx(_metrics(expected), rel=2e-2, abs=2e-4)
    assert all(torch.isfinite(value).all() for value in model.state_dict().values())
    assert any(not torch.equal(value, play_fake.model.state_dict()[name]) for name, value in model.state_dict().items())


def test_a_changing_map_takes_the_sparse_prefix_path(play_fake):
    from heroes.learner.mlx.update import update as mlx_update
    typed, compiled = _pair(play_fake, days=12, map=20)
    assert compiled.recipe.plan(0, compiled.recipe.frame_count)["maps"]["delta"] is not None
    config = PPOConfig(decisions_per_window=2, windows_per_minibatch=2)
    _, expected = _run(reference_update, play_fake.model, [typed], config)
    _, report = _run(mlx_update, play_fake.model, [compiled], config)
    assert _metrics(report) == pytest.approx(_metrics(expected), rel=2e-2, abs=2e-4)


def test_grouped_minibatches_follow_the_reference(play_fake):
    from heroes.learner.mlx.update import update as mlx_update
    pairs = [_pair(play_fake, learner=0, days=17, winner=0, map=20), _pair(play_fake, learner=1, days=6, winner=1)]
    # Four windows of one game per step share a single replay of that game.
    config = PPOConfig(decisions_per_window=2, windows_per_minibatch=4, windows_per_game=4)
    _, expected = _run(reference_update, play_fake.model, [typed for typed, _ in pairs], config)
    _, report = _run(mlx_update, play_fake.model, [compiled for _, compiled in pairs], config)
    assert (report.samples, report.optimizer_steps) == (expected.samples, expected.optimizer_steps) == (23, 4)
    assert _metrics(report) == pytest.approx(_metrics(expected), rel=2e-2, abs=2e-4)


def test_whole_game_steps_do_not_depend_on_the_windows_per_pass(play_fake, monkeypatch):
    import importlib
    from heroes.learner.mlx import games
    from heroes.learner.mlx.update import update as mlx_update
    pairs = [_pair(play_fake, learner=0, days=9, winner=0), _pair(play_fake, learner=1, days=7, winner=1)]
    config = PPOConfig(decisions_per_window=2, games_per_minibatch=1, epochs=2)
    compiled = [item for _, item in pairs]
    runs = []
    for windows in (256, 1):  # one pass over each game's windows, then a pass per window
        monkeypatch.setattr(games, "SEGMENT_WINDOWS", windows)
        runs.append(_run(mlx_update, play_fake.model, compiled, config))
    (whole, whole_report), (split, split_report) = runs
    assert whole_report.optimizer_steps == split_report.optimizer_steps == 4
    assert _metrics(split_report) == pytest.approx(_metrics(whole_report), rel=1e-4, abs=1e-6)
    for name, value in whole.state_dict().items():
        assert torch.allclose(split.state_dict()[name], value, rtol=1e-4, atol=1e-6), name
    # A run sets it through the environment; it is read when the module loads.
    try:
        monkeypatch.setenv("HEROES_SEGMENT_WINDOWS", "16")
        assert importlib.reload(games).SEGMENT_WINDOWS == 16
        monkeypatch.setenv("HEROES_SEGMENT_WINDOWS", "0")
        with pytest.raises(ValueError):
            importlib.reload(games)
    finally:
        monkeypatch.delenv("HEROES_SEGMENT_WINDOWS")
        importlib.reload(games)
    assert games.SEGMENT_WINDOWS == 256


def _clipped_norms(model, optimizer):
    """After a new Adam's first step: the norm of the gradient it was given over every parameter but the value
    head's, and over the value head's. That step leaves (1 - beta2) * gradient ** 2 as each second moment."""
    head = {id(parameter) for parameter in model.value.parameters()}
    squares = [0.0, 0.0]
    for parameter, state in optimizer.state.items():
        squares[id(parameter) in head] += state["exp_avg_sq"].double().sum().item() / (1 - 0.999)
    return [square ** 0.5 for square in squares]


def test_the_value_head_can_be_clipped_apart_from_the_rest(play_fake):
    from heroes.learner.mlx.update import update as mlx_update
    pairs = [_pair(play_fake, learner=0, days=9, winner=0), _pair(play_fake, learner=1, days=7, winner=1)]
    limit = 1e-3  # far below either group's gradient, so that every step is clipped
    seen = {}
    for apart in (False, True):
        config = PPOConfig(decisions_per_window=2, games_per_minibatch=0, max_grad_norm=limit, clip_apart=apart)
        for name, update, trajectories in (("mlx", mlx_update, [compiled for _, compiled in pairs]),
                                           ("torch", reference_update, [typed for typed, _ in pairs])):
            twin, optimizer = _copy(play_fake.model)
            report = update(twin, optimizer, trajectories, config=config, generator=torch.Generator().manual_seed(0))
            assert report.optimizer_steps == 1
            seen[name, apart] = _clipped_norms(twin, optimizer), report
    (together, report), (parted, parted_report) = seen["mlx", False], seen["mlx", True]
    # The step's games, its losses and its gradient before clipping are the same either way.
    assert parted_report.steps[0] == pytest.approx(report.steps[0], rel=1e-5)
    (rest, head), = parted_report.clip_groups
    assert report.clip_groups is None and min(rest, head) > 20 * limit
    assert (rest ** 2 + head ** 2) ** 0.5 == pytest.approx(report.steps[0][-1], rel=1e-4)
    # One norm over all: the two groups keep their proportion and share the limit.
    assert sum(value ** 2 for value in together) ** 0.5 == pytest.approx(limit, rel=1e-3)
    assert together[1] / together[0] == pytest.approx(head / rest, rel=1e-3)
    # Apart: each group is brought to the limit by its own norm.
    assert parted == pytest.approx([limit, limit], rel=1e-3)
    # The torch reference clips the same groups.
    for apart in (False, True):
        assert seen["torch", apart][0] == pytest.approx(seen["mlx", apart][0], rel=2e-2)
    with pytest.raises(ValueError):
        PPOConfig(clip_apart=1)


def test_a_plans_gpu_bytes_count_every_array_and_no_cpu_sequence(play_fake):
    import numpy as np
    from heroes.learner.mlx.model import plan_bytes
    from heroes.learner.mlx.plans import _prefix_plan
    from heroes.learner.mlx.update import _host
    _, compiled = _pair(play_fake, days=12, map=20)
    host = _host(_prefix_plan(compiled.recipe))
    assert isinstance(host["jobs"], tuple) and host["maps"]["delta"] is not None  # CPU sequences are present

    def every_array(value):  # the plain walk, integer sequences included
        if isinstance(value, np.ndarray):
            return value.size * 4
        if isinstance(value, dict):
            return sum(every_array(item) for item in value.values())
        return sum(every_array(item) for item in value) if isinstance(value, (list, tuple)) else 0

    assert plan_bytes(host) == every_array(host) > 0


def test_a_steps_own_kl_can_end_the_update_inside_an_epoch(play_fake, monkeypatch):
    from heroes.learner.mlx import games
    from heroes.learner.mlx.update import update as mlx_update
    compiled = [_pair(play_fake, learner=0, days=9, winner=0)[1], _pair(play_fake, learner=1, days=7, winner=1)[1]]
    config = PPOConfig(decisions_per_window=2, games_per_minibatch=1, epochs=2, step_kl_stop=0.03)
    # These scripted games leave the policy one choice a decision, so no step's KL reaches the stop.
    _, report = _run(mlx_update, play_fake.model, compiled, config)
    assert (report.optimizer_steps, report.stopped, len(report.steps)) == (4, None, 4)
    # A step whose own games show the policy past the stop is not taken, inside the first epoch too; its measurement
    # is the last row of the steps.
    asked = []

    def past(config, taken, kl):
        asked.append(taken)
        return taken == 1

    monkeypatch.setattr(games, "moved_too_far", past)
    twin, optimizer = _copy(play_fake.model)
    report = mlx_update(twin, optimizer, compiled, config=config, generator=torch.Generator().manual_seed(0))
    assert (report.optimizer_steps, report.stopped, len(report.steps), asked) == (1, "step_kl_stop", 2, [0, 1])
    assert {int(state["step"]) for state in optimizer.state.values()} == {1}
    assert report.samples > report.steps[0][0]  # the batch, of which one game was trained on


def _with_moments(model, second_moment, step):
    """A copy of ``model`` with an Adam at step ``step`` whose second moments are all ``second_moment``: a history of
    gradients far smaller than the next ones."""
    twin, optimizer = _copy(model)
    for parameter in twin.parameters():
        optimizer.state[parameter] = {"step": torch.tensor(float(step)), "exp_avg": torch.zeros_like(parameter),
                                      "exp_avg_sq": torch.full_like(parameter, second_moment)}
    return twin, optimizer


def test_the_adam_update_limit_holds_each_tensors_step_to_its_usual_size(play_fake):
    from heroes.learner.mlx.update import update as mlx_update
    compiled = [_pair(play_fake, learner=0, days=9, winner=0)[1], _pair(play_fake, learner=1, days=7, winner=1)[1]]
    # Without momentum, as the update by whole games runs: a step follows its own gradient alone.
    plain = PPOConfig(decisions_per_window=2, games_per_minibatch=0, momentum=0.0)
    capped = replace(plain, adam_update_limit=1.0)
    # A new Adam's first step divides each gradient by its own size, so a limit of 1 scales nothing.
    (fresh, fresh_report), (limited, limited_report) = (_run(mlx_update, play_fake.model, compiled, config)
                                                        for config in (plain, capped))
    assert fresh_report.adam_caps is None and limited_report.adam_caps[0][0] > 0.999
    for name, value in fresh.state_dict().items():
        assert torch.allclose(limited.state_dict()[name], value, rtol=1e-5, atol=1e-7), name
    # After a history of far smaller gradients, an unlimited step moves each weight that has a gradient about
    # 1/sqrt(1 - 0.999), 31.6, times the rate; the limit holds each tensor to about the rate.
    before = {name: value.clone() for name, value in play_fake.model.state_dict().items()}
    moved, reports = {}, {}
    for name, config in (("plain", plain), ("capped", capped)):
        twin, optimizer = _with_moments(play_fake.model, 1e-20, 10_000)
        reports[name] = mlx_update(twin, optimizer, compiled, config=config, generator=torch.Generator().manual_seed(0))
        moved[name] = {key: (twin.state_dict()[key].double() - before[key].double()).square().mean().sqrt().item()
                       / optimizer.param_groups[0]["lr"] for key in before}
    assert max(moved["plain"].values()) > 20
    assert 0.5 < max(moved["capped"].values()) <= 1.0 + 1e-3
    (factor, count), = reports["capped"].adam_caps
    assert factor < 0.1 and count >= 1 and reports["plain"].adam_caps is None
