"""Targets, loss windows and the reference update."""
from dataclasses import replace
import math

import pytest
import torch

from heroes.learner.ppo import PPOConfig, Trajectory, gae, prepare, update, value_readout
from heroes.model.policy import ContextualActorCritic, encode_history


def test_an_advantage_is_the_final_return_minus_the_value():
    won = gae((0.0, 0.0, 1.0), (0.2, 0.5, 0.9), (0.5, 0.9, 0.0))
    assert won.returns == pytest.approx((1.0, 1.0, 1.0))
    assert won.advantages == pytest.approx((0.8, 0.5, 0.1))
    # A stopped game has no reward; the value after its last action stands in for the rest.
    stopped = gae((0.0, 0.0), (0.2, 0.5), (0.5, 0.7))
    assert stopped.returns == pytest.approx((0.7, 0.7))


def test_a_day_discount_makes_an_earlier_win_worth_more():
    # Decisions on days 1, 1 and 3 of a won game: the two on day 1 are two days before the end.
    game = Trajectory(decisions=(0, 1, 2), log_probs=(0.0,) * 3, values=(0.0,) * 3, reward=1, bootstrap=0.0,
                      days=(1, 1, 3))
    plain = prepare([game], PPOConfig(normalize_advantages=False))
    assert plain.targets[0].returns == pytest.approx((1.0, 1.0, 1.0))
    discounted = prepare([game], PPOConfig(normalize_advantages=False, day_discount=0.9))
    assert discounted.targets[0].returns == pytest.approx((0.81, 0.81, 1.0))
    # A loss: further off costs less.
    lost = replace(game, reward=-1)
    assert prepare([lost], PPOConfig(normalize_advantages=False, day_discount=0.9)).targets[0].returns == \
        pytest.approx((-0.81, -0.81, -1.0))
    # A shorter game won from the same first day is worth more to its first decision.
    sooner = replace(game, days=(1, 1, 2))
    assert prepare([sooner], PPOConfig(normalize_advantages=False, day_discount=0.9)).targets[0].returns[0] == \
        pytest.approx(0.9)
    # Discounting needs the days.
    with pytest.raises(ValueError):
        prepare([replace(game, days=())], PPOConfig(day_discount=0.9))


def test_a_win_discount_makes_a_sooner_win_worth_more_and_leaves_a_loss_alone():
    # A game won with the last decision on day 3: every decision of the winner gets 0.9 ** 2.
    game = Trajectory(decisions=(0, 1, 2), log_probs=(0.0,) * 3, values=(0.0,) * 3, reward=1, bootstrap=0.0,
                      days=(1, 1, 3))
    config = PPOConfig(normalize_advantages=False, win_discount=0.9)
    assert prepare([game], config).targets[0].returns == pytest.approx((0.81, 0.81, 0.81))
    assert prepare([replace(game, days=(1, 1, 2))], config).targets[0].returns == pytest.approx((0.9,) * 3)
    # The loser's -1 does not depend on when the loss comes: holding out gains nothing.
    for days in ((1, 1, 3), (1, 5, 60)):
        lost = replace(game, reward=-1, days=days)
        assert prepare([lost], config).targets[0].returns == pytest.approx((-1.0,) * 3)
    # A window penalty is kept as it is beside the discounted win.
    penalized = replace(game, window_repeat_indices=(2,))
    assert prepare([penalized], config).targets[0].returns[-1] == pytest.approx(0.81 - 0.0001)
    # A cutoff bootstraps as before, and the discount needs the days.
    cutoff = replace(game, reward=0, bootstrap=0.4)
    assert prepare([cutoff], config).targets[0].returns == pytest.approx((0.4,) * 3)
    with pytest.raises(ValueError):
        prepare([replace(game, days=())], config)
    with pytest.raises(ValueError):
        PPOConfig(win_discount=0)


def test_a_window_penalty_is_discounted_by_the_days_to_it():
    game = Trajectory(decisions=(0, 1, 2), log_probs=(0.0,) * 3, values=(0.0,) * 3, reward=1, bootstrap=0.0,
                      days=(1, 2, 2), window_repeat_indices=(1,))
    found = prepare([game], PPOConfig(normalize_advantages=False, day_discount=0.5)).targets[0].returns
    penalty = -0.0001
    assert found == pytest.approx((0.5 * (penalty + 1.0), penalty + 1.0, 1.0))


def test_a_day_lambda_cuts_later_value_changes_by_the_day():
    # Values 0.2, 0.5, 0.9 on days 1, 2 and 2 of a won game, no discount.
    game = Trajectory(decisions=(0, 1, 2), log_probs=(0.0,) * 3, values=(0.2, 0.5, 0.9), reward=1, bootstrap=0.0,
                      days=(1, 2, 2))
    found = prepare([game], PPOConfig(normalize_advantages=False, day_lambda=0.5)).targets[0]
    # The last two are on one day: no cut between them. The first is a day earlier: half of what follows.
    delta = (0.5 - 0.2, 0.9 - 0.5, 1.0 - 0.9)
    later = delta[1] + delta[2]
    assert found.advantages == pytest.approx((delta[0] + 0.5 * later, later, delta[2]))
    # Lambda 1 per day and per decision gives the plain return less the value.
    assert prepare([game], PPOConfig(normalize_advantages=False, day_lambda=1.0)).targets[0].advantages == \
        pytest.approx((0.8, 0.5, 0.1))


def test_the_value_readout_says_what_the_values_explain_and_where_the_weight_falls():
    def game(reward, days, values=(0.0, 0.0, 0.0)):
        return Trajectory(decisions=(0, 1, 2), log_probs=(0.0,) * 3, values=values, reward=reward, bootstrap=0.0, days=days)

    config = PPOConfig()
    won, lost = game(1, (1, 14, 29)), game(-1, (1, 20, 40))
    found = value_readout([won, lost], config, day_limit=40)
    # A constant value explains nothing, and every decision carries the same weight.
    assert found["decisions"] == 6 and found["explained"] == 0 and found["explained_to_day_14"] == 0
    assert (found["first_value_sd"], found["first_value_correlation"]) == (0, None)
    assert (found["weight_in_wins"], found["decisions_in_wins"]) == (0.5, 0.5)
    assert (found["weight_to_day_28"], found["decisions_to_day_28"]) == (pytest.approx(4 / 6, abs=1e-4),) * 2
    # The lost game ran to the limit: one of its decisions comes after day 28.
    assert (found["weight_late_in_draws"], found["decisions_late_in_draws"]) == (pytest.approx(1 / 6, abs=1e-4),) * 2
    assert value_readout([won, lost], config)["decisions_late_in_draws"] == 0  # no limit given: no draw is known
    # Values equal to the returns explain everything; the advantages are then zero and carry no weight.
    exact = value_readout([game(1, (1, 14, 29), (1.0,) * 3), game(-1, (1, 20, 40), (-1.0,) * 3)], config, day_limit=40)
    assert exact["explained"] == 1 and exact["weight_in_wins"] is None and exact["first_value_correlation"] == 1
    # The returns are the plain ones with the win discount, whatever lambda the update uses.
    late = PPOConfig(win_discount=0.9, day_lambda=0.5)
    half = value_readout([game(1, (1, 2, 3), (0.81,) * 3), game(-1, (1, 2, 3), (-1.0,) * 3)], late)
    assert half["explained"] == 1
    # Without days nothing is dated, and an empty batch gives an empty readout.
    undated = value_readout([game(1, ()), game(-1, ())], config, day_limit=40)
    assert undated["explained"] == 0 and undated["explained_to_day_28"] is None and undated["decisions_to_day_28"] == 0
    assert value_readout([], config) == {"decisions": 0}


def test_trajectories_carry_the_day_of_each_decision(play_fake):
    game = play_fake(days=3)
    trajectory = game.trajectory
    assert len(trajectory.days) == len(trajectory.decisions)
    assert trajectory.days[0] == 1 and trajectory.days[-1] == game.day
    assert list(trajectory.days) == sorted(trajectory.days)


def test_loss_windows_cover_every_decision_once():
    game = Trajectory(decisions=(2, 5, 9, 14, 20), log_probs=(0.0,) * 5, values=(0.1,) * 5, reward=1, bootstrap=0.0)
    batch = prepare([game, game], PPOConfig(decisions_per_window=2, normalize_advantages=False))
    # A window starts right after the previous trained decision, the first one at the start of the game.
    assert [(w.rollout_index, w.sample_indices, w.start_seq, w.end_seq) for w in batch.windows] == [
        (0, (0, 1), 0, 5), (0, (2, 3), 6, 14), (0, (4,), 15, 20),
        (1, (0, 1), 0, 5), (1, (2, 3), 6, 14), (1, (4,), 15, 20)]
    assert (batch.offsets, batch.samples) == ([0, 5], 10)
    assert batch.advantages == pytest.approx([0.9] * 10)
    assert batch.planned_steps(PPOConfig(windows_per_minibatch=4)) == 2


def test_advantages_are_normalized_over_the_whole_batch():
    win = Trajectory(decisions=(0, 1), log_probs=(0.0, 0.0), values=(0.0, 0.5), reward=1, bootstrap=0.0)
    loss = Trajectory(decisions=(0, 1), log_probs=(0.0, 0.0), values=(0.0, 0.5), reward=-1, bootstrap=0.0)
    advantages = prepare([win, loss], PPOConfig()).advantages
    assert sum(advantages) == pytest.approx(0, abs=1e-6)
    assert math.sqrt(sum(value ** 2 for value in advantages) / 4) == pytest.approx(1, abs=1e-6)
    assert advantages[0] > 0 > advantages[2]


def test_a_trajectory_ends_with_a_reward_or_a_bootstrap_never_both():
    with pytest.raises(ValueError):
        Trajectory(decisions=(0,), log_probs=(0.0,), values=(0.0,), reward=1, bootstrap=0.3)
    with pytest.raises(ValueError):
        Trajectory(decisions=(3, 2), log_probs=(0.0, 0.0), values=(0.0, 0.0), reward=1, bootstrap=0.0)


def _optimizer(model):
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return torch.optim.Adam(model.parameters(), lr=3e-4)


def test_training_replays_exactly_what_the_actor_computed(play_fake):
    games = [play_fake(learner=0, days=3, winner=0), play_fake(learner=1, days=4, winner=0)]
    trajectories = [game.trajectory for game in games]
    model = play_fake.model
    # One minibatch holding every window: all values are recomputed before the first step.
    config = PPOConfig(windows_per_minibatch=100, normalize_advantages=False)
    report = update(model, _optimizer(model), trajectories, config=config, generator=torch.Generator().manual_seed(0))
    assert (report.samples, report.optimizer_steps) == (7, 1)
    # The recomputed policy is the behaviour policy: no divergence and nothing clipped.
    assert report.approximate_kl == pytest.approx(0, abs=1e-6) and report.clip_fraction == 0
    expected = [(1 - value) ** 2 for value in trajectories[0].values] + [(-1 - value) ** 2 for value in trajectories[1].values]
    assert report.value_loss == pytest.approx(0.5 * sum(expected) / 7, rel=1e-4)


def test_the_reference_update_changes_the_weights(play_fake):
    trajectory = play_fake(days=3).trajectory
    model = play_fake.model
    before = {name: value.clone() for name, value in model.state_dict().items()}
    generator = torch.Generator().manual_seed(0)
    report = update(model, _optimizer(model), [trajectory], config=PPOConfig(decisions_per_window=2),
                    generator=generator)
    assert report.optimizer_steps == 1  # two windows, two per minibatch
    assert any(not torch.equal(before[name], value) for name, value in model.state_dict().items())
    assert all(torch.isfinite(value).all() for value in model.state_dict().values())


def test_encodings_reused_while_acting_never_outlive_the_weights(play_fake):
    trajectory = play_fake(days=3).trajectory
    model = play_fake.model
    inputs = encode_history(trajectory.frames, guard=trajectory.guard)

    def values(policy):
        state, seen = policy.initial_state(), []
        with torch.no_grad():
            for frame in inputs:
                output = policy.forward_step(frame, state)
                state = output.state
                if output.decision is not None:
                    seen.append(output.decision.value)
        return torch.stack(seen)

    before = values(model)  # acting fills the model's memo of encodings
    update(model, _optimizer(model), [trajectory], config=PPOConfig(), generator=torch.Generator().manual_seed(0))
    untouched = ContextualActorCritic(model.config)
    untouched.load_state_dict(model.state_dict())
    after = values(model)
    assert not torch.equal(before, after)
    assert torch.equal(after, values(untouched.eval()))

    # Weights replaced as whole tensors instead of written in place.
    torch.manual_seed(7)
    other = ContextualActorCritic(model.config).eval()
    expected = values(other)
    assert not torch.equal(after, expected)
    model.load_state_dict({name: tensor.clone() for name, tensor in other.state_dict().items()}, assign=True)
    assert torch.equal(values(model), expected)
    model.load_state_dict(untouched.state_dict())
    assert torch.equal(values(model), after)
    for parameter, replacement in zip(model.parameters(), other.parameters()):
        parameter.data = replacement.data.clone()
    assert torch.equal(values(model), expected)


def test_grouped_minibatches_use_every_window_once_and_few_games(play_fake):
    def game(decisions):
        return Trajectory(decisions=tuple(range(0, 2 * decisions, 2)), log_probs=(0.0,) * decisions,
                          values=(0.0,) * decisions, reward=1, bootstrap=0.0)

    plain = PPOConfig(decisions_per_window=2, windows_per_minibatch=4)
    batch = prepare([game(40), game(14), game(6)], plain)  # 20, 7 and 3 windows
    # Ungrouped, the schedule is the plain shuffle it always was.
    expected = torch.randperm(30, generator=torch.Generator().manual_seed(5)).tolist()
    steps = batch.minibatches(plain, torch.Generator().manual_seed(5))
    assert steps == [expected[left:left + 4] for left in range(0, 30, 4)] and len(steps) == batch.planned_steps(plain)

    grouped = replace(plain, windows_per_game=2)
    steps = batch.minibatches(grouped, torch.Generator().manual_seed(5))
    assert sorted(index for step in steps for index in step) == list(range(30))
    assert len(steps) == batch.planned_steps(grouped) == 8  # 10 + 4 + 2 groups, two per step
    games = [[batch.windows[index].rollout_index for index in step] for step in steps]
    assert all(len(set(step)) <= 2 for step in games)  # two groups, so at most two games to replay
    assert sum(len(step) == 4 for step in steps) >= 6  # only the games' odd last windows make a step smaller
    assert steps != batch.minibatches(grouped, torch.Generator().manual_seed(6))
    for bad in (dict(windows_per_game=3), dict(windows_per_game=0), dict(windows_per_game=8)):
        with pytest.raises(ValueError):
            replace(plain, **bad)

    trajectories = [play_fake(learner=0, days=9).trajectory, play_fake(learner=1, days=5).trajectory]
    report = update(play_fake.model, _optimizer(play_fake.model), trajectories, generator=torch.Generator().manual_seed(0),
                    config=PPOConfig(decisions_per_window=2, windows_per_minibatch=4, windows_per_game=2))
    assert (report.samples, report.optimizer_steps) == (14, 3)  # 5 and 3 windows: 3 and 2 groups


def test_the_step_kl_stop_and_the_adam_update_limit_take_positive_numbers_by_whole_games():
    from types import SimpleNamespace
    from heroes.learner.mlx.games import moved_too_far
    from heroes.train import followed_kl
    config = PPOConfig(games_per_minibatch=10, step_kl_stop=0.03, adam_update_limit=1.0)
    assert (config.step_kl_stop, config.adam_update_limit) == (0.03, 1.0)
    assert (PPOConfig().step_kl_stop, PPOConfig().adam_update_limit) == (None, None)
    for bad in ({"step_kl_stop": 0.03}, {"adam_update_limit": 1.0},  # neither goes with the update by windows
                {"games_per_minibatch": 10, "step_kl_stop": 0}, {"games_per_minibatch": 10, "adam_update_limit": -1.0}):
        with pytest.raises(ValueError):
            PPOConfig(**bad)
    # The first step is always taken; a later one is not once its own games show a KL above the stop.
    assert not moved_too_far(config, 0, 1.0)
    assert not moved_too_far(config, 3, 0.03) and moved_too_far(config, 3, 0.0301)
    assert not moved_too_far(PPOConfig(games_per_minibatch=10), 3, 1.0)
    # The step size follows the stopping step's KL, which the mean over the steps taken leaves out.
    rows = [[100, 0.0, 0.0, 0.001, 0.0, 0.1], [100, 0.0, 0.0, 0.002, 0.0, 0.1], [100, 0.0, 0.0, 0.05, 0.0, 0.1]]
    stopped = SimpleNamespace(approximate_kl=0.0015, steps=rows, stopped="step_kl_stop")
    assert followed_kl(stopped) == 0.05
    assert followed_kl(SimpleNamespace(approximate_kl=0.0015, steps=rows, stopped="target_kl")) == 0.0015
    assert followed_kl(SimpleNamespace(approximate_kl=0.0015, steps=rows, stopped=None)) == 0.0015
    # The torch reference has neither.
    for setting in ({"step_kl_stop": 0.03}, {"adam_update_limit": 1.0}):
        with pytest.raises(ValueError):
            update(None, None, [], config=PPOConfig(games_per_minibatch=10, **setting), generator=None)
