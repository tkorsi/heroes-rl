"""Recurrent PPO: trajectories, targets, loss windows and a torch reference update.

A trajectory is one game seen from the learner's seat. A loss window starts
from the recurrent state the learner's own weights give for everything before
it, and only the window itself is differentiated; hidden states stored during
play are never reused, and neither is a state computed with earlier weights:
at every optimizer step the state is rebuilt from the start of the game with
the current weights, which costs time quadratic in the length of a game.
``windows_per_game`` lets the windows a minibatch takes from one game share
that replay. With ``games_per_minibatch`` a minibatch is every window of whole
games: one pass over a game then gives the states of all its windows, and the
time of an update grows with the number of decisions and no longer with the
length of a game. The MLX backend in ``heroes.learner.mlx`` runs the same
update on Apple GPUs. ``update`` below is the slow, plain-autograd reference.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time

import torch


WINDOW_REPEAT_PENALTY = -0.0001
MAX_PENALIZED_WINDOW_REPEATS = 2000  # per seat per game, for a total of -0.2


@dataclass(frozen=True)
class PPOConfig:
    gae_lambda: float = 1.0
    clip_ratio: float = 0.2
    value_clip: float | None = 0.2
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    # Which gradients are clipped together. As it was (False), one norm is taken over every parameter of a step
    # and all are scaled by it to ``max_grad_norm``: a value head far from its targets then scales the policy's
    # step down with its own. With True the value head's gradient is clipped by its own norm and every other
    # parameter's by theirs, each to ``max_grad_norm``. With ``value_trunk`` 0 the two groups are the two losses'.
    # Journal, 2026-12-04.
    clip_apart: bool = False
    epochs: int = 1
    decisions_per_window: int = 16
    windows_per_minibatch: int = 2
    normalize_advantages: bool = True
    learning_rate: float = 3e-4
    # Windows of a minibatch that come from the same game and so share one replay
    # of it. 1 draws every window from all games alike; it must divide
    # windows_per_minibatch.
    windows_per_game: int = 1
    # Whole games per optimizer step. When set, a minibatch is every window of
    # that many games and the two window counts above are not used. 0 stands for
    # every game of the batch: each step is then a step on all of it.
    games_per_minibatch: int | None = None
    # With ``games_per_minibatch``: the update ends before a step whose games show a mean KL from the
    # policy that played them above this, measured with the weights the step would start from.
    target_kl: float | None = None
    # With ``games_per_minibatch``: the update also ends inside an epoch, before a step whose own games show a mean
    # KL above this from the policy that played them. ``target_kl`` ends an update only between epochs, on the
    # latest steps' mean, so a step size that runs away within an epoch takes all of it first: kl1's updates went
    # from a KL of 0.0008 to 0.16 in five steps of one epoch (journal, 2026-12-12, "kl2"). None never ends an
    # update this way. MLX only.
    step_kl_stop: float | None = None
    # With ``games_per_minibatch``: a limit on each tensor's Adam step against its second moment. A step's rate for a
    # tensor is divided by the root mean square, over the tensor, of its gradient over the root of its bias-corrected
    # second moment, divided by this limit, whenever that exceeds 1 (StableAdamW's update clipping, Wortsman et al.
    # 2023, with this limit; theirs is 1). A gradient that grows far above the history Adam keeps of it then moves
    # each weight about as far as a gradient of the usual size, not up to 1/sqrt(1 - beta2) times as far: the policy's
    # gradient, about 0.003 in norm, grew 10 to 100 times within one update in kl1, tour1 and threat1 and drove the
    # KL from 0.001 to 0.1 or more (journal, 2026-12-12, "kl2"). None leaves Adam as it is. MLX only.
    adam_update_limit: float | None = None
    # The share of the value loss's gradient that reaches the network below the value head. The policy reads
    # the same recurrent state as the value, so a value gradient there moves the policy as well: with 1 the
    # trunk is trained on the value as on the policy, with 0 the value loss trains the value head alone and
    # the trunk follows the policy loss only. The value itself is the same number for every share.
    value_trunk: float = 1.0
    # Adam's coefficient for its first moment, the running mean of gradients a step follows. With 0.9, Adam's
    # usual value, a step also follows the steps before it, and an update's first steps follow the last steps
    # of the update before it, whose moment the checkpoint keeps: about nine steps' worth in all. With 0 a step
    # follows its own minibatch's gradient and nothing is carried from step to step or from update to update.
    momentum: float = 0.9
    # Discount per game day. A reward that comes ``n`` game days after a decision counts ``day_discount ** n``
    # there; decisions of the same day are not discounted against each other. With 1 (the default) a win on
    # day 20 and a win on day 300 are worth the same to every decision; below 1 the earlier win is worth more,
    # and a loss further off costs less. The value then estimates that discounted outcome.
    day_discount: float = 1.0
    # ``gae_lambda`` per game day instead of per decision: a later change of the value counts by this factor
    # per game day between, and not at all within a day. 1 (the default) keeps every later day's change.
    day_lambda: float = 1.0
    # A win on game day ``T`` is worth ``win_discount ** (T - 1)`` instead of 1 to every decision of the winner;
    # a loss and a 365-day draw stay -1 whenever they come. ``day_discount`` also makes a later loss cost less,
    # which in self-play pays the losing side for holding out; here only the winner gains from time. ``T`` is
    # the day of the winner's last decision. 1 (the default) changes nothing.
    win_discount: float = 1.0

    def __post_init__(self):
        if not (0 <= self.gae_lambda <= 1 and 0 < self.clip_ratio < 1 and self.value_coefficient >= 0
                and 0 < self.day_discount <= 1 and 0 <= self.day_lambda <= 1 and 0 < self.win_discount <= 1
                and self.max_grad_norm > 0 and self.learning_rate > 0
                and (self.value_clip is None or self.value_clip > 0)
                and type(self.windows_per_game) is int
                and min(self.epochs, self.decisions_per_window, self.windows_per_minibatch,
                        self.windows_per_game) >= 1
                and self.windows_per_minibatch % self.windows_per_game == 0
                and (self.games_per_minibatch is None
                     or type(self.games_per_minibatch) is int and self.games_per_minibatch >= 0)
                and (self.target_kl is None or self.target_kl > 0)
                and (self.step_kl_stop is None or self.step_kl_stop > 0 and self.games_per_minibatch is not None)
                and (self.adam_update_limit is None
                     or self.adam_update_limit > 0 and self.games_per_minibatch is not None)
                and 0 <= self.value_trunk <= 1 and 0 <= self.momentum < 1
                and type(self.clip_apart) is bool):
            raise ValueError("Invalid PPO configuration")

    def to_dict(self):
        return asdict(self)


@dataclass
class Trajectory:
    """One finished game from the learner's seat.

    Rewards are undiscounted. The last action scores +1 for a win or -1 for a
    loss or a 365-day draw. Technical cutoffs bootstrap from the next decision.
    Confirmed repeated empty window visits also score on their opening actions.
    """
    decisions: tuple[int, ...]  # frame index of each trained decision, ascending
    log_probs: tuple[float, ...]  # behaviour log-probability of the action taken there
    values: tuple[float, ...]  # behaviour value estimate there
    reward: float  # terminal training reward, or zero for a technical cutoff
    bootstrap: float  # next decision's value for a technical cutoff, otherwise zero
    actions: tuple = ()  # the actions taken, aligned with ``decisions``
    frames: tuple | None = None  # the seat's typed frames (torch reference backend)
    guard: str | None = None  # interaction-guard version the behaviour policy used
    recipe: object = None  # compiled ``heroes.learner.plan.History`` (MLX backend)
    window_repeat_indices: tuple[int, ...] = ()  # indices into decisions, in play order
    compact: object = None  # the recipe as arrays, ``heroes.learner.compact.Compact`` (MLX update by whole games)
    days: tuple[int, ...] = ()  # the game day of each decision, aligned with ``decisions``; () when not recorded
    # Extra rewards, ``(index into decisions, reward)``: the early army-parity bonus (``heroes.parity``). Empty, the
    # default, changes nothing.
    bonuses: tuple = ()
    # Penalties in the same form: neutral battles lost (``heroes.defeats``). Empty, the default, changes nothing.
    penalties: tuple = ()
    # The daily bonus for army growth in the same form (``heroes.growth``). Empty, the default, changes nothing.
    growth: tuple = ()
    # The daily bonus for the economy's growth in the same form (``heroes.economy``). Empty, the default, changes
    # nothing.
    economy: tuple = ()
    # The bonus for piles, chests and mines gathered on the map in the same form (``heroes.gathering``). Empty, the
    # default, changes nothing.
    gathering: tuple = ()
    # The zero-sum standing between the seats in the same form (``heroes.standing``). Empty, the default, changes
    # nothing.
    standing: tuple = ()

    def __post_init__(self):
        count = len(self.decisions)
        if not count or len(self.log_probs) != count or len(self.values) != count:
            raise ValueError("A trajectory needs aligned, nonempty decisions")
        if self.days and (len(self.days) != count or any(a > b for a, b in zip(self.days, self.days[1:]))):
            raise ValueError("A trajectory's days must be aligned with its decisions and never go back")
        if list(self.decisions) != sorted(set(self.decisions)):
            raise ValueError("Trajectory decisions must be strictly ascending")
        if self.reward not in (-1, 0, 1) or (self.reward and self.bootstrap):
            raise ValueError("A trajectory ends with a terminal reward or a bootstrap value, not both")
        indices = self.window_repeat_indices
        if indices and (indices[0] < 0 or indices[-1] >= count or
                        any(a >= b for a, b in zip(indices, indices[1:]))):
            raise ValueError("Window repeat indices must be distinct, ascending and within the trajectory")
        check_bonuses(self.bonuses, count)
        check_bonuses(self.penalties, count)
        check_bonuses(self.growth, count)
        check_bonuses(self.economy, count)
        check_bonuses(self.gathering, count)
        check_bonuses(self.standing, count)

    @property
    def window_penalty(self):
        return min(len(self.window_repeat_indices), MAX_PENALIZED_WINDOW_REPEATS) * WINDOW_REPEAT_PENALTY

    def step_rewards(self):
        rewards = [0.0] * len(self.decisions)
        rewards[-1] = self.reward
        for index in self.window_repeat_indices[:MAX_PENALIZED_WINDOW_REPEATS]:
            rewards[index] += WINDOW_REPEAT_PENALTY
        for extra in (self.bonuses, self.penalties, self.growth, self.economy, self.gathering,
                      self.standing):  # heroes.actor.play
            check_bonuses(extra, len(self.decisions))
            for index, bonus in extra:
                rewards[index] += bonus
        return rewards


def check_bonuses(bonuses, count):
    """Every extra reward at a decision of the trajectory, and finite."""
    if any(not (isinstance(index, int) and 0 <= index < count and math.isfinite(bonus)) for index, bonus in bonuses):
        raise ValueError("A bonus must be finite and at a decision of the trajectory")


@dataclass(frozen=True)
class AdvantageTargets:
    advantages: tuple[float, ...]
    returns: tuple[float, ...]


def gae(rewards, values, successor_values, *, gae_lambda=1.0, discounts=None, lambdas=None):
    """Generalized advantage estimation for one trajectory.

    ``discounts[i]`` is the discount between decision ``i`` and the next one (1 for every decision when not
    given: undiscounted), and ``lambdas[i]`` a further factor on ``gae_lambda`` there.
    """
    if not rewards or len(rewards) != len(values) or len(values) != len(successor_values):
        raise ValueError("GAE requires aligned nonempty vectors")
    if any(not math.isfinite(value) for vector in (rewards, values, successor_values) for value in vector):
        raise ValueError("GAE inputs must be finite")
    if (discounts is not None and len(discounts) != len(rewards)) or (lambdas is not None and len(lambdas) != len(rewards)):
        raise ValueError("GAE requires a discount and a lambda for every decision")
    result = [0.0] * len(rewards)
    following = 0.0
    for index in reversed(range(len(rewards))):
        discount = 1.0 if discounts is None else discounts[index]
        trace = gae_lambda if lambdas is None else gae_lambda * lambdas[index]
        following = (rewards[index] + discount * successor_values[index] - values[index]
                     + discount * trace * following)
        result[index] = following
    return AdvantageTargets(tuple(result), tuple(a + v for a, v in zip(result, values)))


def day_factors(days, factor):
    """``factor`` to the power of the game days between each decision and the next; 1 after the last one."""
    if factor == 1:
        return None
    return tuple(factor ** (later - day) for day, later in zip(days, days[1:])) + (1.0,)


def targets(item, config):
    """Advantages and value targets of one trajectory under ``config``."""
    by_day = config.day_discount != 1 or config.day_lambda != 1
    if (by_day or config.win_discount != 1) and len(item.days) != len(item.decisions):
        raise ValueError("Discounting by game day needs the day of every decision; this trajectory has none")
    rewards = item.step_rewards()
    if config.win_discount != 1 and item.reward > 0:
        rewards[-1] += item.reward * (config.win_discount ** (item.days[-1] - 1) - 1)
    return gae(rewards, item.values, item.values[1:] + (float(item.bootstrap),),
               gae_lambda=config.gae_lambda,
               discounts=day_factors(item.days, config.day_discount) if by_day else None,
               lambdas=day_factors(item.days, config.day_lambda) if by_day else None)


def value_readout(trajectories, config, day_limit=None):
    """For the log, never for the update: what the recorded value estimates explain, and where the update's weight falls.

    ``explained`` is the share of the variance of the plain returns (undiscounted, with the win discount) that the
    behaviour's values account for: over all decisions, and over those through game days 14 and 28. A ``weight`` is a
    share of the squared normalized advantages as ``config`` computes them, with the share of the decisions beside it:
    on decisions through day 28, in won games, and after day 28 of games lost at ``day_limit`` or later (the day-limit
    draws, when the limit is given). Entries that cannot be computed are None.
    """
    import numpy as np
    values, returns, advantages, days, won, drawn, first = [], [], [], [], [], [], []
    for item in trajectories:
        count = len(item.decisions)
        dated = len(item.days) == count
        rewards = np.asarray(item.step_rewards(), dtype=np.float64)
        if config.win_discount != 1 and item.reward > 0 and dated:
            rewards[-1] += item.reward * (config.win_discount ** (item.days[-1] - 1) - 1)
        plain = np.cumsum(rewards[::-1])[::-1] + float(item.bootstrap)
        recorded = np.asarray(item.values, dtype=np.float64)
        returns.append(plain)
        values.append(recorded)
        advantages.append(np.asarray(targets(item, config).advantages, dtype=np.float64))
        days.append(np.asarray(item.days, dtype=np.int64) if dated else np.zeros(count, dtype=np.int64))
        won.append(np.full(count, item.reward > 0))
        drawn.append(np.full(count, bool(dated and day_limit is not None and item.reward < 0
                                         and item.days[-1] >= day_limit)))
        first.append((recorded[0], plain[0]))
    if not values:
        return {"decisions": 0}
    values, returns, advantages, days = (np.concatenate(group) for group in (values, returns, advantages, days))
    won, drawn = np.concatenate(won), np.concatenate(drawn)
    dated = days > 0

    def number(value):
        return round(float(value), 4) if math.isfinite(value) else None

    def explained(mask):
        if mask.sum() < 2 or np.var(returns[mask]) == 0:
            return None
        return number(1 - np.var(returns[mask] - values[mask]) / np.var(returns[mask]))

    spread = advantages.std()
    squares = ((advantages - advantages.mean()) / spread) ** 2 if spread > 0 else None

    def weight(mask):
        return None if squares is None else number(squares[mask].sum() / squares.sum())

    def share(mask):
        return number(mask.mean())

    early, late_draw = dated & (days <= 28), drawn & (days > 28)
    first_values, first_returns = (np.asarray(column) for column in zip(*first))
    related = len(first) > 1 and first_values.std() > 0 and first_returns.std() > 0
    return {"decisions": int(len(values)),
            "explained": explained(np.ones(len(values), dtype=bool)),
            "explained_to_day_14": explained(dated & (days <= 14)),
            "explained_to_day_28": explained(early),
            "first_value_sd": number(first_values.std()),
            "first_value_correlation": number(np.corrcoef(first_values, first_returns)[0, 1]) if related else None,
            "weight_to_day_28": weight(early), "decisions_to_day_28": share(early),
            "weight_in_wins": weight(won), "decisions_in_wins": share(won),
            "weight_late_in_draws": weight(late_draw), "decisions_late_in_draws": share(late_draw)}


@dataclass(frozen=True)
class LossWindow:
    rollout_index: int
    sample_indices: tuple[int, ...]
    start_seq: int  # first differentiated frame; everything before it is a no-gradient prefix
    end_seq: int  # the window's last decision frame


@dataclass
class Batch:
    """Targets and loss windows of one update, shared by both backends."""
    targets: list
    advantages: list  # flat over all trajectories, normalized when configured
    offsets: list  # first flat index of each trajectory
    windows: list
    samples: int
    starts: list = field(default_factory=list)  # per trajectory, the first frame of each of its windows, ascending

    def planned_steps(self, config):
        if config.games_per_minibatch is not None:
            return config.epochs * math.ceil(len(self.starts) / (config.games_per_minibatch or len(self.starts)))
        groups = sum(math.ceil(len(starts) / config.windows_per_game) for starts in self.starts)
        return config.epochs * math.ceil(groups * config.windows_per_game / config.windows_per_minibatch)

    def game_minibatches(self, config, generator):
        """One epoch of whole games: for every optimizer step, the indices of its games, in shuffled order."""
        order = torch.randperm(len(self.starts), generator=generator).tolist()
        size = config.games_per_minibatch or len(order)
        return [order[left:left + size] for left in range(0, len(order), size)]

    def minibatches(self, config, generator):
        """One epoch: for every optimizer step, the indices of its windows in ``windows``.

        Every window is used once. With ``windows_per_game`` 1 the windows of
        all games are shuffled together. Otherwise each game's windows are
        shuffled and cut into groups of that size, the groups of all games are
        shuffled, and a minibatch takes whole groups. Its windows then come
        from few games, and one replay of a game serves all its windows in the
        step. A game's last group may be smaller. With ``games_per_minibatch``
        the games are shuffled and a minibatch is every window of that many
        games, each game's windows in their order.
        """
        if config.games_per_minibatch is not None:
            firsts = [0]
            for starts in self.starts:  # ``windows`` lists the games one after another
                firsts.append(firsts[-1] + len(starts))
            return [[window for game in games for window in range(firsts[game], firsts[game + 1])]
                    for games in self.game_minibatches(config, generator)]
        size = config.windows_per_game
        if size == 1:
            order = torch.randperm(len(self.windows), generator=generator).tolist()
            return [order[left:left + config.windows_per_minibatch]
                    for left in range(0, len(order), config.windows_per_minibatch)]
        groups, first = [], 0
        for starts in self.starts:  # ``windows`` lists the games one after another
            order = torch.randperm(len(starts), generator=generator).tolist()
            groups.extend([first + index for index in order[left:left + size]]
                          for left in range(0, len(order), size))
            first += len(starts)
        order = torch.randperm(len(groups), generator=generator).tolist()
        count = config.windows_per_minibatch // size
        return [[window for group in order[left:left + count] for window in groups[group]]
                for left in range(0, len(order), count)]


def prepare(trajectories, config):
    found = [targets(item, config) for item in trajectories]
    advantages = [value for target in found for value in target.advantages]
    if config.normalize_advantages:
        mean = sum(advantages) / len(advantages)
        scale = math.sqrt(sum((value - mean) ** 2 for value in advantages) / len(advantages)) + 1e-8
        advantages = [(value - mean) / scale for value in advantages]
    offsets, offset, windows, starts = [], 0, [], []
    for index, item in enumerate(trajectories):
        offsets.append(offset)
        offset += len(item.decisions)
        starts.append([])
        for start in range(0, len(item.decisions), config.decisions_per_window):
            indices = tuple(range(start, min(start + config.decisions_per_window, len(item.decisions))))
            # The window's graph includes every frame since the preceding trained decision.
            begin = 0 if start == 0 else item.decisions[start - 1] + 1
            windows.append(LossWindow(index, indices, begin, item.decisions[indices[-1]]))
            starts[-1].append(begin)
    return Batch(found, advantages, offsets, windows, offset, starts)


def clipped_losses(log_probs, values, old_log_probs, old_values, advantages, returns, config):
    """PPO-clip policy loss and clipped value loss over the trained decisions."""
    log_ratio = log_probs - old_log_probs
    ratio = log_ratio.exp()
    if not torch.isfinite(ratio).all().item():
        raise ValueError("Nonfinite PPO importance ratio")
    policy_loss = -torch.minimum(ratio * advantages,
                                ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio) * advantages).mean()
    squared = (values - returns).square()
    if config.value_clip is not None:
        clipped = old_values + (values - old_values).clamp(-config.value_clip, config.value_clip)
        squared = torch.maximum(squared, (clipped - returns).square())
    value_loss = 0.5 * squared.mean()
    total = policy_loss + config.value_coefficient * value_loss
    return total, policy_loss, value_loss, ((ratio - 1) - log_ratio).mean(), ((ratio - 1).abs() > config.clip_ratio).float().mean()


@dataclass(frozen=True)
class PPOReport:
    samples: int
    optimizer_steps: int
    policy_loss: float
    value_loss: float
    approximate_kl: float
    clip_fraction: float
    timings_seconds: dict = field(default_factory=dict)
    # MLX only: how far its first forward pass was from what the actors recorded while playing.
    initial_check: dict | None = None
    # Update by whole games only: for every optimizer step, measured on its games before the step,
    # [samples, policy loss, value loss, KL, clip fraction, gradient norm].
    steps: list | None = None
    # Update by whole games only: what ended it before its planned steps, "target_kl" between epochs or
    # "step_kl_stop" inside one (``PPOConfig.step_kl_stop``); None when it took every planned step. The last row of
    # ``steps`` is then the measurement of the step that was not taken.
    stopped: str | None = None
    # With ``PPOConfig.adam_update_limit``: for every optimizer step taken, [the smallest factor by which the limit
    # scaled a tensor's rate, the number of tensors it scaled].
    adam_caps: list | None = None
    # With teacher examples (heroes.teacher): the imitation term's weight and, for every optimizer step,
    # [labels, mean negative log-likelihood of the labels, PPO gradient norm on the tensors the term reaches, the
    # term's gradient norm there, and its norm after the tensor-by-tensor scaling that was added].
    imitation: dict | None = None
    # With ``PPOConfig.clip_apart``, by whole games: for every optimizer step, the gradient's norm before clipping
    # over [every parameter but the value head's, the value head's].
    clip_groups: list | None = None


def _states_before(model, frames, starts):
    """One pass over a game without gradients: the state before each frame in ``starts`` (ascending)."""
    states, state, seq = {}, model.initial_state(), 0
    with torch.no_grad():
        for start in starts:
            while seq < start:
                state = model.forward_step(frames[seq], state).state
                seq += 1
            states[start] = state
    return states


def set_momentum(optimizer, config):
    """Give Adam the first-moment coefficient of ``config``; a checkpoint's optimizer may hold another."""
    for group in optimizer.param_groups:
        group["betas"] = (config.momentum, group["betas"][1])


def _value(model, output, share):
    """The decision's value, with ``share`` of its gradient passed on to the state it is read from."""
    if share == 1:
        return output.decision.value
    state = output.state.detach() if share == 0 else share * output.state + (1 - share) * output.state.detach()
    return model.value(state).squeeze(-1)


def _clipped_together(model, config):
    """The parameters whose gradients share one norm when a step is clipped (``PPOConfig.clip_apart``)."""
    if not config.clip_apart:
        return [list(model.parameters())]
    head = list(model.value.parameters())
    return [[parameter for parameter in model.parameters() if all(parameter is not other for other in head)], head]


def update(model, optimizer, trajectories, *, config, generator, progress=None):
    """Reference update in plain torch autograd. Correct but slow: it replays
    games frame by frame. Production training uses MLX."""
    from ..model.policy import encode_history
    if config.step_kl_stop is not None or config.adam_update_limit is not None:
        raise ValueError("step_kl_stop and adam_update_limit need the MLX update")
    started = time.perf_counter()
    set_momentum(optimizer, config)
    batch = prepare(trajectories, config)
    inputs = [encode_history(item.frames, guard=item.guard) for item in trajectories]
    totals, count_seen, steps = [0.0] * 4, 0, 0
    for _ in range(config.epochs):
        for selected in batch.minibatches(config, generator):
            new_logs, new_values, old_logs, old_values, advantages, returns = [], [], [], [], [], []
            # One replay of each game of the minibatch, with the current weights.
            stops = {}
            for window in (batch.windows[index] for index in selected):
                stops.setdefault(window.rollout_index, set()).add(window.start_seq)
            states = {index: _states_before(model, inputs[index], sorted(starts)) for index, starts in stops.items()}
            for window in (batch.windows[index] for index in selected):
                item, frames = trajectories[window.rollout_index], inputs[window.rollout_index]
                state = states[window.rollout_index][window.start_seq]
                wanted = {item.decisions[index]: index for index in window.sample_indices}
                for seq in range(window.start_seq, window.end_seq + 1):
                    output = model.forward_step(frames[seq], state)
                    state = output.state
                    if seq in wanted:
                        index = wanted[seq]
                        new_logs.append(output.decision.distribution.log_prob(item.actions[index]))
                        new_values.append(_value(model, output, config.value_trunk))
                        old_logs.append(item.log_probs[index])
                        old_values.append(item.values[index])
                        advantages.append(batch.advantages[batch.offsets[window.rollout_index] + index])
                        returns.append(batch.targets[window.rollout_index].returns[index])
            log_probs, values = torch.stack(new_logs), torch.stack(new_values)
            make = log_probs.new_tensor
            loss, *metrics = clipped_losses(log_probs, values, make(old_logs), make(old_values),
                                            make(advantages), make(returns), config)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for group in _clipped_together(model, config):
                torch.nn.utils.clip_grad_norm_(group, config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            for index, metric in enumerate(metrics):
                totals[index] += metric.detach().item() * len(old_logs)
            count_seen += len(old_logs)
            steps += 1
            if progress is not None:
                progress(steps, batch.planned_steps(config))
    return PPOReport(batch.samples, steps, *(value / count_seen for value in totals),
                     timings_seconds={"full_update": time.perf_counter() - started})
