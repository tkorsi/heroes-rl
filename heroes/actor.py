"""Play self-play games and collect trajectories for PPO.

Both seats use the same weights with separate recurrent states and sampling.
The designated learner alternates by game. A 365-day draw trains both seats
with a final reward of -1 each. ``both_seats`` also collects both in other games.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, replace
import os
import time

import torch

from .engine.env import COLORS, TRAINING_DAY_LIMIT, Request
from .game.window_repeats import RepeatedOpens, repeated_empty_opens
from .learner.ppo import Trajectory
from .model import fast
from .model.policy import ContextualEncoder, Recording


@dataclass(frozen=True)
class Job:
    number: int  # game number; also the engine's episode id
    engine_seed: int  # 1 .. 2**31 - 1
    learner: int | None  # 0 plays red, 1 plays blue; None when the game is played for its result alone
    policy_seeds: tuple  # sampling seed of each seat
    game_map: str | None = None  # this game alone begins from another map file: a start position (``heroes.starts``)
    max_days: int | None = None  # this game alone is stopped after another day than the run's limit
    teacher: bool = False  # against the built-in opponent: compile the examples of its army requests (heroes.teacher)


@dataclass
class Game:
    job: Job
    status: str  # completed, truncated or failed
    reason: str
    outcomes: tuple | None  # by seat, for a completed game
    detail: str | None
    day: int  # last game day reached
    choices: tuple  # decisions answered by each seat
    seconds: float
    trajectory: Trajectory | None  # the learner seat's; None when that seat cannot be trained on
    compile_seconds: float = 0.0  # time spent compiling the recipes
    other: Trajectory | None = None  # the opponent seat's trajectory, when both seats are trained on
    weights: str | None = None  # SHA-256 of the weights both seats played with, as the actor holds them
    opponent_weights: str | None = None  # with a frozen opponent: SHA-256 of its weights, as the actor holds them
    gold_mine_captures: tuple[int, int] | None = None  # Red, Blue, when reported by the actors
    mechanics: tuple | None = None  # Red's and Blue's heroes.mechanics.tally, when the environment reports it
    teacher: tuple = ()  # the built-in opponent's army requests as imitation examples (heroes.teacher.Example)
    teacher_report: dict | None = None  # what its record held and what became of it (heroes.teacher.Report)
    engine: dict | None = None  # against the built-in opponent: who the engine says controlled each seat, and how
    parity: dict | None = None  # with the engine's battle record: each seat's start-of-day armies (heroes.parity)
    field: dict | None = None  # the same for the field armies alone: the heroes', without the garrisons
    defeats: dict | None = None  # with the defeat penalty: each trained seat's neutral battles lost and penalty sum
    gathering: dict | None = None  # with the gathering bonus: each trained seat's pickups and what they paid
    growth: dict | None = None  # with the growth bonus: what each trained seat was paid (heroes.growth.bonuses)
    standing: dict | None = None  # with the standing bonus: what each trained seat was paid (heroes.standing.bonuses)
    tour: tuple | None = None  # with the guard's tour rule: Red's and Blue's decisions that were a step of the walk
    economy: dict | None = None  # with the economy bonus: what each trained seat was paid (heroes.economy.bonuses)
    # With an engine that records the economy: each seat's income, growth value, gold and buildings on the marked days
    # (heroes.economy.marks).
    economy_marks: dict | None = None
    hosted: bool = False  # played in a copy of its actor, whose engine ran inside it (heroes.train._play_in_copy)

    @property
    def trajectories(self):
        """What the game gives the update: the learner seat's trajectory, then the opponent's, each if there is one."""
        return tuple(item for item in (self.trajectory, self.other) if item is not None)


class Seat:
    """One player's policy during a game: encoder, recurrent state and sampling."""

    def __init__(self, model, seed, *, guard, record=False, temperature=1.0):
        # ``temperature`` sharpens (below one) or flattens every sampled choice; zero takes the most probable one.
        # A game played for training is sampled at one: its recorded probabilities are those of the play.
        if temperature != 1.0 and record:
            raise ValueError("A seat that records its game for training samples at temperature one")
        if not 0 <= temperature < float("inf"):
            raise ValueError("A sampling temperature is a finite number, zero or more")
        self.temperature = float(temperature)
        self.model = model
        # What the seat plays with: the frozen model's arithmetic in C where that can be had (heroes.model.fast),
        # else the model itself. The recorder below reads the model only for what no weight enters.
        self.acting = fast.acting(model)
        self.encoder = ContextualEncoder(guard)
        self.state = self.acting.initial_state()
        self.generator = torch.Generator().manual_seed(seed)
        self.values = {}  # decision frame -> value estimate
        self.choices = {}  # decision frame -> (action, log-probability)
        self.pending = None  # (decision frame, its action distribution)
        self.observed = 0  # frames the policy has read
        self.recorder = None  # compiles the seat's recipe while it plays
        self.repeats = None  # finds the repeated empty window visits while it plays, when frames are forgotten
        if record:
            from .learner.recipes import Recorder
            self.recorder = Recorder(model, small_maps=record == "arrays")
            if record == "arrays":
                self.repeats = RepeatedOpens()

    def forget(self, env, player):
        """Let the environment drop what the seat's earlier frames showed, once nothing reads it again.

        The policy has read them, the recorder holds what it compiles from
        them, and the search for repeated window visits is past them. What is
        left of a game of 150,000 decisions is then a few gigabytes smaller.
        """
        if self.repeats is not None:
            self.repeats.read(env.received(player))
            env.forget(player, min(self.repeats.needed, self.observed))

    def observe(self, frames, stop=None):
        """Advance the recurrent state over the seat's frames from the first unread one up to ``stop``.

        ``frames`` are all the seat's frames, frame ``n`` at position ``n``;
        without ``stop`` every frame there is.
        """
        recorder = self.recorder
        stop = len(frames) if stop is None else stop
        with torch.no_grad():
            for position in range(self.observed, stop):
                frame = frames[position]
                item = self.encoder.encode(frame)
                output = self.acting.forward_step(item, self.state)
                self.state = output.state
                if output.decision is not None:
                    self.values[frame.seq] = float(output.decision.value)
                    self.pending = (frame.seq, output.decision.distribution)
                if recorder is not None:
                    recorder.feed(item)
        self.observed = max(self.observed, stop)

    def observe_ahead(self, frames):
        """Read the frames that are already there, up to the seat's next decision.

        The frames a seat receives while the engine works on an action are read
        at once instead of with the next decision; a decision is read only when
        the environment hands it out. The recurrent state takes the same frames
        in the same order either way.
        """
        stop = position = self.observed
        count = len(frames)
        while position < count and frames[position].kind != "decision":
            position += 1
        if position > stop:
            self.observe(frames, position)

    def act(self):
        """Sample the answer to the decision observed last."""
        seq, distribution = self.pending
        if seq not in self.choices:
            if self.recorder is not None:
                distribution.recording = Recording()
            distribution.temperature = self.temperature
            with torch.no_grad():
                action, evaluated = distribution.sample_evaluated(generator=self.generator)
            self.choices[seq] = (action, float(evaluated.log_prob))
            if self.recorder is not None:
                self.recorder.sampled(seq, distribution.recording)
                distribution.recording = None
        return self.choices[seq][0]

    def recorded(self, frames, trajectory):
        """Give ``trajectory`` the recipe recorded while playing; False when it has to be compiled instead.

        ``frames`` are all the seat's frames. The policy read a prefix of them;
        the recipe covers the rest as well, as the compiler's does.
        """
        if self.recorder is None:
            return False
        rest = [self.encoder.encode(frame) for frame in frames[self.observed:]]
        recipe = self.recorder.finish(rest, trajectory.decisions)
        self.recorder = None
        if recipe is None:
            return False
        trajectory.recipe, trajectory.frames = recipe, None
        return True


class Unusable(ValueError):
    """The game ended in a state that gives no well-defined trajectory."""


def learner_samples(frames, *, natural):
    """The learner's resolved actions as ``[(decision frame, successor frame)]``.

    An action is resolved once the engine reported its result. Its successor is
    the seat's next decision, whose value the action bootstraps from. In a
    naturally finished game the last action has no successor and owns the
    terminal reward; that also holds for an action the engine had consumed when
    the game ended, which it closes with a terminal instead of a result.
    """
    decisions, submitted, consumed, superseded, results, terminals = [], set(), [], {}, [], 0
    for frame in frames:
        kind = frame.kind
        if kind == "decision":
            decisions.append(frame.seq)
        elif kind == "submitted":
            submitted.add(frame.decision_seq)
        elif kind == "consumed":
            consumed.append(frame.decision_seq)
        elif kind == "superseded":
            superseded.setdefault(frame.decision_seq, []).append(frame.reason)
        elif kind == "result":
            results.append((frame.decision_seq, frame.seq))
        elif kind == "terminal":
            terminals += 1
    acted = set(consumed)
    # A decision the engine withdrew before using its answer is not part of the trajectory.
    live = [seq for seq in decisions if seq in acted or seq not in superseded]
    resolved = {decision for decision, _ in results}
    if (natural and consumed and consumed[-1] == decisions[-1] and consumed[-1] in submitted
            and consumed[-1] not in resolved and superseded.get(consumed[-1]) == ["terminal"] and terminals == 1):
        results.append((consumed[-1], None))
        resolved.add(consumed[-1])
    samples = []
    for decision, result in results:
        position = len(live) if result is None else bisect_right(live, result)
        samples.append((decision, live[position] if position < len(live) else None))
    if natural:
        if acted != resolved:
            raise Unusable("an action was still unresolved when the game ended")
        if samples:
            samples[-1] = (samples[-1][0], None)
    return samples


def build_trajectory(frames, seat, *, natural, outcome, guard, day_limit_draw=False, days=None):
    """Join the seat's resolved actions with what its policy recorded while playing.

    ``days`` maps a decision frame to its game day; without it the frames' own days are read where they have them.
    """
    samples = learner_samples(frames, natural=natural)
    reward = 0
    if natural or day_limit_draw:
        reward = 1 if outcome == "win" else -1
    else:
        # A technical cutoff needs a following decision for its bootstrap.
        while samples and samples[-1][1] not in seat.values:
            samples.pop()
    if not samples:
        raise Unusable("this seat completed no action")
    for (_, successor), (following, _) in zip(samples, samples[1:]):
        if successor != following:
            raise Unusable("this seat's actions do not form one unbroken sequence")
    decisions = tuple(decision for decision, _ in samples)
    if any(decision not in seat.choices for decision in decisions):
        raise Unusable("an action in the history was not sampled by this policy")
    found = getattr(seat, "repeats", None)  # while playing, when the frames no longer hold their observations
    repeat_opens = set(repeated_empty_opens(frames) if found is None else found.finish(frames))
    if days is None:
        days = {frame.seq: frame.day for frame in frames
                if frame.kind == "decision" and isinstance(getattr(frame, "day", None), int)}
    decision_days = tuple(days[decision] for decision in decisions) if all(d in days for d in decisions) else ()
    return Trajectory(
        decisions=decisions,
        log_probs=tuple(seat.choices[decision][1] for decision in decisions),
        values=tuple(seat.values[decision] for decision in decisions),
        reward=reward, bootstrap=0.0 if reward else seat.values[samples[-1][1]],
        actions=tuple(seat.choices[decision][0] for decision in decisions),
        frames=tuple(frames), guard=guard,
        window_repeat_indices=tuple(i for i, seq in enumerate(decisions) if seq in repeat_opens),
        days=decision_days)


def compile_recipe(model, trajectory):
    """Replace the trajectory's frames with the compiled recipe the MLX learner reads."""
    from .learner.recipes import compile_history
    encoder = ContextualEncoder(trajectory.guard)
    trajectory.recipe = compile_history(model, (encoder.encode(frame) for frame in trajectory.frames),
                                        dict(zip(trajectory.decisions, trajectory.actions)))
    trajectory.frames = None
    return trajectory


def compact_recipe(trajectory):
    """Replace the trajectory's compiled recipe with its arrays, which is what the update by whole games reads.

    The arrays are a quarter of the recipe's size and travel between processes
    in a fraction of a second; the recipe of a long game takes half a minute.
    """
    from .learner.compact import Compact
    trajectory.compact = Compact.from_history(trajectory.recipe, trajectory.decisions)
    trajectory.recipe = None
    return trajectory


def play(env, model, job, directory, *, guard, on_progress=None, both_seats=False, record=False, parity=None,
         defeat_penalty=0.0, defeat_limit=4, growth=None, economy=None, gathering=0.0, gathering_limit=30,
         standing=0.0, learner_only=False):
    """Play one game to its end and return it with the learner's trajectory (see ``_play`` for the rest).

    A job with a day limit of its own is played under that limit and the
    environment has its own again afterwards: a mix of start positions that
    are stopped early and ordinary games that are not is one batch.

    ``parity`` is a ``heroes.parity.Plan``, or ``(weight, scales)`` for the engine's three days, when the engine
    records its battles: the game's ``parity`` then holds each seat's start-of-day armies, and with a weight above
    0 each trajectory gets its seat's bonuses. It is read from the game's folder before anything removes it.

    With ``defeat_penalty`` above 0 each trained seat's trajectory gets its penalties for the neutral battles it lost
    (``heroes.defeats``), from the game's own tallies: for the first ``defeat_limit`` of them, or all with None.

    With ``gathering`` above 0 each trained seat's trajectory gets its payments for the piles, chests and mines its
    heroes gathered (``heroes.gathering``), from the same tallies: for the first ``gathering_limit``, or all with None.

    ``growth`` is ``(weight, scale)`` for the daily bonus on army growth (``heroes.growth``), when the engine records
    a line every day: each trained seat's trajectory gets its payments, and ``game.growth`` their summaries.

    ``economy`` is ``(weights, scales)`` for the daily bonus on the economy's growth (``heroes.economy``), when the
    engine records the economy every day: each trained seat's trajectory gets its payments, and ``game.economy`` their
    summaries. With the battle record and an engine that records the economy, ``game.economy_marks`` keeps each seat's
    economy on the marked days, bonus or not.

    With ``standing`` above 0 each trained seat's trajectory gets its payments for its share of the two whole armies
    (``heroes.standing``), when the engine records a line every day, and ``game.standing`` their summaries.

    With ``learner_only`` only ``job.learner``'s seat is trained on, also in a game the day limit ends: ``model`` is
    then a pair whose other policy is a frozen opponent. Only the Python seats play it.
    """
    if learner_only and getattr(env, "raw", False):
        raise ValueError("A game against a frozen opponent is played by the Python seats")
    limits = env.limits
    if job.max_days is not None:
        env.limits = replace(limits, max_days=job.max_days)
    try:
        if getattr(env, "raw", False):  # a NativeEnv: its producers and the seats are heroes.model.native's
            game = _play_native(env, model, job, directory, guard=guard, on_progress=on_progress,
                                both_seats=both_seats, record=record)
        else:
            game = _play(env, model, job, directory, guard=guard, on_progress=on_progress, both_seats=both_seats,
                         record=record, learner_only=learner_only)
    finally:
        env.limits = limits
    if parity is not None:
        from .parity import Plan
        _add_parity(game, directory, parity if isinstance(parity, Plan) else Plan(*parity))
    if defeat_penalty:
        _add_defeats(game, defeat_penalty, defeat_limit)
    if gathering:
        _add_gathering(game, gathering, gathering_limit)
    if growth is not None and growth[0]:
        _add_growth(game, directory, *growth)
    if standing:
        _add_standing(game, directory, standing)
    if parity is not None or economy is not None:
        _add_economy(game, directory, economy)
    return game


def _add_economy(game, directory, economy):
    """Each seat's economy on the marked days into ``game.economy_marks`` (None when the engine records none), and
    with ``economy`` = ``(weights, scales)`` each trained seat's daily payments into its trajectory and their
    summaries into ``game.economy``. A seat without two measured days is paid nothing."""
    from . import economy as measures
    measured = {player: measures.read(directory, player) for player in (0, 1)}
    marks = {COLORS[player]: measures.marks(found) for player, found in measured.items()}
    game.economy_marks = marks if any(marks.values()) else None
    if economy is None or game.job.learner is None:
        return
    game.economy = {}
    for player, trajectory in ((game.job.learner, game.trajectory), (1 - game.job.learner, game.other)):
        if trajectory is None:
            continue
        trajectory.economy, game.economy[COLORS[player]] = measures.bonuses(
            trajectory.days, measured[player], *economy)


def _add_growth(game, directory, weight, scale):
    """Each trained seat's daily growth payments into its trajectory, and their summaries into ``game.growth``,
    from the seat's line at the start of every day. A seat without two measured days is paid nothing."""
    from . import growth, parity
    if game.job.learner is None:
        return
    game.growth = {}
    for player, trajectory in ((game.job.learner, game.trajectory), (1 - game.job.learner, game.other)):
        if trajectory is None:
            continue
        trajectory.growth, game.growth[COLORS[player]] = growth.bonuses(
            trajectory.days, parity.read(directory, player, None), weight, scale)


def _add_standing(game, directory, weight):
    """Each trained seat's standing payments into its trajectory, and their summaries into ``game.standing``, from
    the seat's line at the start of every day. A game with a winner settles at 1 for it and 0 for the loser; any other
    end keeps the last measured standing."""
    from . import parity, standing
    if game.job.learner is None:
        return
    game.standing = {}
    decided = game.status == "completed" and game.outcomes is not None
    for player, trajectory in ((game.job.learner, game.trajectory), (1 - game.job.learner, game.other)):
        if trajectory is None:
            continue
        outcome = game.outcomes[player] if decided and game.outcomes[player] in ("win", "loss") else None
        trajectory.standing, game.standing[COLORS[player]] = standing.bonuses(
            trajectory.days, parity.read(directory, player, None), weight, outcome)


def _add_defeats(game, weight, limit=4):
    """Each trained seat's penalties for neutral battles lost into its trajectory, and into ``game.defeats`` per seat
    the battles it lost, how many of them were penalized and the penalties' sum. Without tallies, ``game.defeats``
    stays None and no penalty is given."""
    from . import defeats
    if game.mechanics is None or game.job.learner is None:
        return
    game.defeats = {}
    for player, trajectory in ((game.job.learner, game.trajectory), (1 - game.job.learner, game.other)):
        if trajectory is None:
            continue
        battles = game.mechanics[player].get("neutral_battles") or ()
        trajectory.penalties = defeats.penalties(trajectory.days, battles, weight, limit)
        game.defeats[COLORS[player]] = {"lost": sum(1 for battle in battles if battle[2] == "lost"),
                                        "penalized": len(trajectory.penalties),
                                        "penalty": round(sum(value for _, value in trajectory.penalties), 6)}


def _add_gathering(game, weight, limit=30):
    """Each trained seat's payments for what its heroes gathered into its trajectory, and into ``game.gathering`` per
    seat its pickups, how many of them were paid and the payments' sum. Without tallies, ``game.gathering`` stays None
    and nothing is paid."""
    from . import gathering
    if game.mechanics is None or game.job.learner is None:
        return
    game.gathering = {}
    for player, trajectory in ((game.job.learner, game.trajectory), (1 - game.job.learner, game.other)):
        if trajectory is None:
            continue
        pickups = game.mechanics[player].get("pickups") or ()
        trajectory.gathering = gathering.bonuses(trajectory.days, pickups, weight, limit)
        game.gathering[COLORS[player]] = {"pickups": len(pickups), "paid": len(trajectory.gathering),
                                          "bonus": round(sum(value for _, value in trajectory.gathering), 6)}


def _add_parity(game, directory, plan):
    """Each seat's start-of-day armies into ``game.parity``, and with a weight its bonuses into its trajectory."""
    from . import parity
    days = None if plan.every_day else parity.DAYS
    measured = {player: parity.read(directory, player, days) for player in (0, 1)}
    fielded = {player: parity.read(directory, player, days, "field") for player in (0, 1)}
    game.parity, game.field = (
        {COLORS[player]: {str(day): values for day, values in sorted(found.items()) if plan.kept(day)}
         for player, found in source.items()} for source in (measured, fielded))
    if plan.measure == "field":
        measured = fielded
    if game.job.learner is None:
        return
    for player, trajectory in ((game.job.learner, game.trajectory), (1 - game.job.learner, game.other)):
        if trajectory is not None:
            won = (plan.complete and game.status == "completed" and game.outcomes is not None
                   and game.outcomes[player] == "win")
            trajectory.bonuses = parity.bonuses(trajectory.days, measured[player], plan.day_weights(), plan.scales,
                                                plan.days, complete_after=game.day if won else None,
                                                decay=plan.decay)


def _play(env, model, job, directory, *, guard, on_progress=None, both_seats=False, record=False, learner_only=False):
    """Play one game to its end and return it with the learner's trajectory.

    A 365-day draw requires a usable trajectory from each seat. For other
    games, one usable learner trajectory suffices (either seat with ``both_seats``).
    A game can end before one seat has had a turn (red takes blue's town on
    day 1): it is a completed game with its outcome, the seat that acted has
    its trajectory, and the seat that did not has none. When that seat is the
    only learner the game gives no trajectory and ends as
    ``learner_never_acted``, with its outcome kept.
    With ``record`` the recipe the MLX learner reads is compiled while the game
    is played, for both seats because a draw trains both, and a trajectory
    comes back with it and without its frames; a trajectory whose recipe could
    not be recorded keeps its frames for ``compile_recipe``. With ``record``
    ``"arrays"`` the recipe is recorded for the update by whole games alone:
    its maps are small arrays, and what a seat was shown is dropped from its
    frames once it has been read, which bounds the memory of a long game. A
    seat whose recipe could not be recorded then gives no trajectory.

    ``model`` may be a pair, red's policy and blue's: a match between two
    checkpoints. A job without a learner gives no trajectory and is not a
    failed game for that; it ends as the engine ended it. With
    ``learner_only`` the pair's other policy is a frozen opponent: only the
    learner's seat gives a trajectory, also in a 365-day draw.
    """
    started = time.monotonic()
    models = tuple(model) if isinstance(model, (tuple, list)) else (model, model)
    seats = [Seat(models[player], seed, guard=guard, record=record) for player, seed in enumerate(job.policy_seeds)]
    def ahead():
        # While the engine works on an action, both seats read what they have received of it.
        for player, seat in enumerate(seats):
            seat.observe_ahead(env.received(player))

    env.idle = ahead
    try:
        if job.game_map is None:
            state = env.reset(directory, job.number, job.engine_seed)
        else:
            state = env.reset(directory, job.number, job.engine_seed, game_map=job.game_map)
        while isinstance(state, Request):
            seat = seats[state.player]
            # The request ends with its decision, and a frame's number is its position.
            seat.observe(env.received(state.player), state.frames[-1].seq + 1)
            seat.forget(env, state.player)
            if state.limit is not None:
                state = env.stop(state.limit)
                break
            state = env.step(seat.act())
            if on_progress is not None:
                on_progress(env.day, tuple(len(item.choices) for item in seats))
    finally:
        env.idle = None
    status, reason, detail = state.status, state.reason, state.detail
    built = {}  # seat -> its trajectory
    if job.learner is None:
        return Game(job, status, reason, state.outcomes, detail, env.day,
                    tuple(len(item.choices) for item in seats), time.monotonic() - started, None,
                    gold_mine_captures=env.gold_mine_captures, mechanics=_mechanics(env), tour=_tour_steps(seats))
    if status in ("completed", "truncated"):
        day_limit_draw = reason == "game_day_limit" and env.limits.max_days == TRAINING_DAY_LIMIT
        collect_both = (both_seats or day_limit_draw) and not learner_only
        unusable = []
        for seat in (job.learner, 1 - job.learner) if collect_both else (job.learner,):
            try:
                frames = env.frames(seat)
                built[seat] = build_trajectory(
                    frames, seats[seat], natural=status == "completed",
                    outcome=state.outcomes[seat] if state.outcomes else None, guard=guard,
                    day_limit_draw=day_limit_draw)
                if not seats[seat].recorded(frames, built[seat]) and record == "arrays":
                    del built[seat]
                    raise Unusable("its recipe could not be recorded while playing, and its frames were not kept")
            except Unusable as error:
                unusable.append(f"{COLORS[seat]}: {error}" if collect_both else str(error))
        if day_limit_draw and unusable:
            built.clear()
        if not built:
            # The game may have ended before the learner's seat had a turn: a game with a result and nothing
            # to learn from for that seat. Its outcome stays in the record; another game is played for the batch.
            idle = status == "completed" and not seats[job.learner].choices
            status, reason = "failed", "learner_never_acted" if idle else "unusable_trajectory"
        if unusable:
            detail = "; ".join(unusable)
    return Game(job, status, reason, state.outcomes, detail, env.day,
                tuple(len(item.choices) for item in seats), time.monotonic() - started,
                built.get(job.learner), other=built.get(1 - job.learner),
                gold_mine_captures=env.gold_mine_captures, mechanics=_mechanics(env), tour=_tour_steps(seats))


def _tour_steps(seats):
    """Each seat's decisions whose one permitted action was a step of the guard's tour; None without the rule."""
    trackers = [seat.encoder.guard_tracker for seat in seats]
    return tuple(tracker.tour_steps for tracker in trackers) if all(tracker.tour for tracker in trackers) else None


def play_builtin(env, model, job, directory, *, guard, on_progress=None, record=False, teacher=False):
    """Play one game of the policy's seat ``job.learner`` against the engine's built-in opponent (Nullkiller).

    Only the policy's seat supplies a trajectory: the opponent sends no requests and is never trained on. The
    endings are those of ``_play`` for one learner: a natural end scores the last resolved action +1 or -1, the
    365-day training deadline scores it -1 as a self-play draw scores each seat, and a decision-limit cutoff ends the
    trajectory at the last action whose next decision the seat saw, that decision's value standing in for the rest.
    With ``teacher`` the engine records the opponent's army requests (``heroes.teacher``) in ``directory``.
    """
    started = time.monotonic()
    learner = job.learner
    if learner not in (0, 1):
        raise ValueError("A game against the built-in opponent needs the policy's seat")
    seat = Seat(model, job.policy_seeds[learner], guard=guard, record=record)

    def counts():
        return (len(seat.choices), 0) if learner == 0 else (0, len(seat.choices))

    env.idle = lambda: seat.observe_ahead(env.received(learner))
    try:
        state = env.reset(directory, job.number, job.engine_seed, game_map=job.game_map, players=(learner,),
                          teacher=teacher)
        while isinstance(state, Request):
            seat.observe(env.received(learner), state.frames[-1].seq + 1)
            seat.forget(env, learner)
            if state.limit is not None:
                state = env.stop(state.limit)
                break
            state = env.step(seat.act())
            if on_progress is not None:
                on_progress(env.day, counts())
    finally:
        env.idle = None
    status, reason, detail = state.status, state.reason, state.detail
    trajectory = None
    if status in ("completed", "truncated"):
        day_limit_draw = reason == "game_day_limit" and env.limits.max_days == TRAINING_DAY_LIMIT
        try:
            frames = env.frames(learner)
            trajectory = build_trajectory(
                frames, seat, natural=status == "completed",
                outcome=state.outcomes[learner] if state.outcomes else None, guard=guard,
                day_limit_draw=day_limit_draw)
            if not seat.recorded(frames, trajectory) and record == "arrays":
                trajectory = None
                raise Unusable("its recipe could not be recorded while playing, and its frames were not kept")
        except Unusable as error:
            detail = str(error)
        if trajectory is None:
            idle = status == "completed" and not seat.choices
            status, reason = "failed", "learner_never_acted" if idle else "unusable_trajectory"
    tallies = _mechanics(env)
    if tallies is not None and len(tallies) == 1:  # the one seat the policy played, in its player's place
        tallies = (tallies[0], None) if learner == 0 else (None, tallies[0])
    captures = env.gold_mine_captures
    engine = _engine_controllers(directory)
    turns = opponent_turns(directory)
    if engine is not None and turns is not None:
        engine["opponent_turns"] = turns
    if captures is not None and len(captures) == 1:
        captures = (captures[0], None) if learner == 0 else (None, captures[0])
    return Game(job, status, reason, state.outcomes, detail, env.day, counts(), time.monotonic() - started,
                trajectory, gold_mine_captures=captures, mechanics=tallies, engine=engine)


def _engine_controllers(directory):
    """The engine's own record of a game's controllers (engine/experiment-metadata.json), or None."""
    import json
    from pathlib import Path
    try:
        data = json.loads((Path(directory) / "engine" / "experiment-metadata.json").read_text())
        return {"adventure_ai": {COLORS[player["player_index"]]: player["adventure_ai"] for player in data["players"]},
                "difficulty_index": data.get("difficulty_index"), "cheats_allowed": data.get("cheats_allowed")}
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def opponent_turns(directory):
    """How the built-in opponent's turns went, from the engine's log (logs/VCMI_Client_log.txt), or None.

    ``overlaps`` counts the turns Nullkiller began while its previous turn was still ending. Unpatched, its end of
    turn repeats the request until the turn is over, and the beginning of the next turn makes the repeat end that new
    turn at once: the server then refuses the new turn's requests, which ``refused`` counts with any other request
    refused for being out of turn. When the next turn overlaps that one again, the client deadlocks (journal,
    2026-11-29). Patch 0036 repeats the request only while the ending turn lasts and logs each repeat it leaves out,
    which ``avoided`` counts; an overlap then costs no turn.
    """
    from pathlib import Path
    turns = overlaps = refused = avoided = running = 0
    try:
        with (Path(directory) / "logs" / "VCMI_Client_log.txt").open(errors="replace") as log:
            for line in log:
                if "AIGateway" in line and "starting turn, day" in line:
                    turns += 1
                    overlaps += running > 0
                    running += 1
                elif "AIGateway" in line and line.rstrip().endswith(") ended turn"):
                    running = max(0, running - 1)
                elif "AIGateway" in line and "did not repeat its end of turn" in line:
                    avoided += 1
                elif "[runServer]" in line and "Player is not allowed to perform this action!" in line:
                    refused += 1
    except OSError:
        return None
    return {"turns": turns, "overlaps": overlaps, "refused": refused, "avoided": avoided}


def _mechanics(env):
    """Each seat's ``heroes.mechanics.tally``, or None: a report that cannot be made never fails the game."""
    try:
        return env.mechanics()
    except Exception:
        return None


class _Played:
    """What ``build_trajectory`` reads of a seat, for a native seat's results."""

    def __init__(self, choices, values, repeats):
        self.choices, self.values, self._repeats = choices, values, repeats
        self.repeats = self

    def finish(self, frames):
        return self._repeats


def _play_native(env, model, job, directory, *, guard, on_progress=None, both_seats=False, record=False):
    """``_play`` with ``heroes.model.native``'s seats on a ``NativeEnv``: the same game, actions and trajectories.

    Each seat follows its producer's frames, answers with the native walk scored by ``FastPolicy``'s arithmetic
    and sampled with torch's generator arithmetic, and records the learner's recipe as ``Compact`` arrays, which
    is what the update by whole games reads (``record="arrays"``; the other recordings need Python frames).
    """
    from .model import native
    if record != "arrays":
        raise ValueError("Native seats record only for the update by whole games (record='arrays')")
    started = time.monotonic()
    models = tuple(model) if isinstance(model, (tuple, list)) else (model, model)
    policies = [fast.acting(item) for item in models]
    if not all(isinstance(policy, fast.FastPolicy) for policy in policies):
        raise RuntimeError("Native seats need fastnet.c's policy, which is not available for this model")
    seats = [None, None]

    def ahead():
        # While the engine works on an action, both seats read what they have received of it.
        for seat in seats:
            if seat is not None:
                seat.observe_ahead()

    env.idle = ahead
    try:
        if job.game_map is None:
            state = env.reset(directory, job.number, job.engine_seed)
        else:
            state = env.reset(directory, job.number, job.engine_seed, game_map=job.game_map)
        for player, seed in enumerate(job.policy_seeds):
            seats[player] = native.seat(policies[player], models[player], env.producer(player), seed, guard, True)
        if getattr(env, "hosted", False):  # a HostedEnv: its engine, in this process, calls the seats to the end
            state = env.run(seats, on_progress)
        native_loop = os.environ.get("HEROES_NATIVE_LOOP", "1") != "0"
        while isinstance(state, Request):
            seat = seats[state.player]
            if state.limit is not None:
                seat.observe(state.decision + 1)
                state = env.stop(state.limit)
                break
            # The game loop in native.cpp answers this request and the ones after it while nothing needs Python.
            following = env.play(seats, state) if native_loop else None
            if following is None:
                seat.observe(state.decision + 1)
                following = env.step(seat.act())
            state = following
            if on_progress is not None:
                on_progress(env.day, tuple(item.answered for item in seats))
    finally:
        env.idle = None
    choices = tuple(item.answered if item is not None else 0 for item in seats)
    status, reason, detail = state.status, state.reason, state.detail
    built = {}
    if job.learner is None:
        return Game(job, status, reason, state.outcomes, detail, env.day, choices, time.monotonic() - started, None,
                    gold_mine_captures=env.gold_mine_captures, mechanics=_mechanics(env),
                    tour=_native_tour_steps(seats))
    if status in ("completed", "truncated"):
        day_limit_draw = reason == "game_day_limit" and env.limits.max_days == TRAINING_DAY_LIMIT
        collect_both = both_seats or day_limit_draw
        unusable = []
        module = native.module()
        for player in (job.learner, 1 - job.learner) if collect_both else (job.learner,):
            try:
                producer, seat = env.producer(player), seats[player]
                frames = [native.SampleFrame(*item) for item in module.sample_frames(producer)]
                played = _Played(*seat.results(), module.repeated_empty_opens(producer))
                trajectory = build_trajectory(frames, played, natural=status == "completed",
                                              outcome=state.outcomes[player] if state.outcomes else None, guard=guard,
                                              day_limit_draw=day_limit_draw, days=module.decision_days(producer))
                arrays = seat.finish(trajectory.decisions)
                if arrays is None:
                    raise Unusable("its recipe could not be recorded while playing, and its frames were not kept")
                trajectory.frames, trajectory.compact = None, native.compact_of(arrays)
                built[player] = trajectory
            except Unusable as error:
                unusable.append(f"{COLORS[player]}: {error}" if collect_both else str(error))
        if day_limit_draw and unusable:
            built.clear()
        if not built:
            idle = status == "completed" and not seats[job.learner].answered
            status, reason = "failed", "learner_never_acted" if idle else "unusable_trajectory"
        if unusable:
            detail = "; ".join(unusable)
    return Game(job, status, reason, state.outcomes, detail, env.day, choices, time.monotonic() - started,
                built.get(job.learner), other=built.get(1 - job.learner), gold_mine_captures=env.gold_mine_captures,
                mechanics=_mechanics(env), tour=_native_tour_steps(seats))


def _native_tour_steps(seats):
    """``_tour_steps`` of native seats: a seat counts its steps over the frames it read, as a Python seat's tracker
    does, those ``finish`` read for the recipe included."""
    steps = tuple(None if seat is None else seat.tour_steps for seat in seats)
    return None if None in steps else steps
