"""Nullkiller's army requests as labelled steps of our action interface (heroes.teacher), and the imitation term.

The records are built here the way the engine's recorder writes them (engine/ExplorerRL/Teacher.cpp): town windows of
the expanded interface, encoded by our own contract, with the action of each step. No engine is started.
"""
from dataclasses import replace

import pytest
import torch

from heroes import teacher
from heroes.config import Config
from heroes.game import contract as c, guard

INTERFACE = "adventure-capabilities-v1"
PROFILE = c.profile_for(INTERFACE)


def _rows(garrison, hero):
    """The town overview's two displayed rows: the town garrison and the visiting hero, seven slots each."""
    def row(ref, role, subject, stacks, first, nonempty):
        slots = tuple(c.ArmySlot(f"army-slot-{first + index}", index, *(stacks.get(index) or (None, 0)))
                      for index in range(7))
        return c.ArmyView(ref, role, subject, nonempty, slots)
    return (row("army-0", "town_garrison", "town-0", garrison, 0, False),
            row("army-1", "visiting_hero", "hero-1", hero, 7, True))


def _observation(panel, garrison=None, hero=None, selected=0, stock=14, gold=5000):
    """The seat's view with its town's window open: ``panel`` is ``overview`` or ``recruitment``."""
    garrison = {0: (0, 12)} if garrison is None else garrison
    hero = {0: (1, 5)} if hero is None else hero
    tiles = tuple(c.Tile((x, y, 0), 1, 0, False, False) for y in range(4) for x in range(4))
    objects = (c.ObjectView("object-0", (1, 1, 0), 98, 0, "self"), c.ObjectView("object-1", (1, 1, 0), 34, 0, "self"))
    if panel == "overview":
        window = c.Window(c.Context("town", "town-0", "overview", None),
                          tuple(c.Stack(slot, *stack) for slot, stack in sorted(garrison.items())), faction=0,
                          town_panel=c.TownPanel("overview", controls=(c.PanelControl("hall", "panel-0"),
                                                                       c.PanelControl("recruitment", "dwelling-0"))),
                          armies=_rows(garrison, hero), capability_controls=())
    else:
        offers = (c.RecruitChoice("recruit-0", 1), c.RecruitChoice("recruit-1", 0))
        recruitment = c.RecruitmentPanel("dwelling-0", offers, offers[selected].ref, stock, (60, 0, 0, 0, 0, 0, 0),
                                         min(stock, gold // 60), c.RecruitDestination("army-2", "town_garrison"))
        window = c.Window(c.Context("town", "town-0", "recruitment", "dwelling-0"), None,
                          town_panel=c.TownPanel("recruitment", recruitment=recruitment), armies=(),
                          capability_controls=())
    return c.Observation((4, 4, 1), tiles, objects, (gold, 10, 10, 5, 5, 5, 5),
                         (c.Hero("hero-1", (1, 1, 0), 1500, 1500, False),), (c.Town("town-0", (1, 1, 0)),), window)


def _wire(observation, first=True):
    raw = c.encode_observation(observation, schema=PROFILE.history_schema)
    if not first:  # the recorder writes the map with the first step only
        raw.pop("tiles")
        raw.pop("objects")
    return raw


def _action(kind, **fields):
    return {"kind": kind, "subject": "town-0", "panel": None, "selection": None, "count": None, "destination": None,
            **fields}


def _recruit_row(count=9, index=0):
    """Nullkiller buys ``count`` of the second card of dwelling 0 into the garrison: open, select, recruit."""
    return {"day": 8, "player": 1, "index": index, "representable": True, "category": "recruit",
            "request": {"kind": "recruit", "dwelling": 3, "destination": 3, "creature": 0, "amount": count, "level": 0},
            "steps": [
                {"observation": _wire(_observation("overview")),
                 "action": _action("open_panel", panel="recruitment", selection="dwelling-0")},
                {"observation": _wire(_observation("recruitment"), first=False),
                 "action": _action("select_recruit", selection="recruit-1")},
                {"observation": _wire(_observation("recruitment", selected=1), first=False),
                 "action": _action("recruit", selection="recruit-1", count=count, destination="army-2")}]}


def _split_row(count=4):
    """Nullkiller moves ``count`` of its garrison's first stack into the visiting hero's empty second slot."""
    return {"day": 9, "player": 1, "index": 1, "representable": True, "category": "to_visiting_hero",
            "request": {"kind": "split", "source": 3, "destination": 7, "source_slot": 0, "destination_slot": 1,
                        "value": count},
            "steps": [{"observation": _wire(_observation("overview")),
                       "action": _action("split_stack", selection="army-slot-0", destination="army-slot-8",
                                         count=count)}]}


@pytest.fixture(scope="module")
def model():
    from heroes import checkpoint
    return checkpoint.fresh(learning_rate=3e-4).model.eval()


def test_a_recruitment_and_a_split_become_examples_with_every_step_offered(model):
    rows = [_recruit_row(), _split_row(),
            {"day": 9, "player": 1, "index": 2, "representable": False, "reason": "recruit_into_visiting_hero",
             "request": {"kind": "recruit"}}]
    examples, report = teacher.examples(rows, model, interface=INTERFACE, guard=guard.VERSION)
    assert report.requests == {"recruit": 2, "split": 1}
    assert report.unrepresentable == {"recruit_into_visiting_hero": 1}
    assert report.dropped == {} and report.examples == 2 and report.labels == 4
    assert report.categories == {"recruit": 1, "to_visiting_hero": 1}
    recruit, split = examples
    assert [action.kind for action in recruit.actions] == ["open_panel", "select_recruit", "recruit"]
    assert recruit.actions[-1].count == 9 and split.actions[0].count == 4
    # view, decision, submitted, then consumed, context and result before each later step's view.
    assert recruit.decisions == (1, 7, 13) and split.decisions == (1,)
    assert recruit.compact is not None and recruit.compact.frame_count == 15


def test_a_label_the_offers_do_not_allow_is_dropped(model):
    # 90 creatures when the panel allows at most 14: no action of our interface buys that many.
    examples, report = teacher.examples([_recruit_row(count=90), _split_row(count=13)], model, interface=INTERFACE,
                                        guard=guard.VERSION)
    assert examples == [] and report.examples == 0
    assert report.dropped == {"not_offered_recruit": 1, "not_offered_split_stack": 1}


def test_without_compiling_the_frames_are_still_checked(model):
    examples, report = teacher.examples([_recruit_row()], model, interface=INTERFACE, guard=guard.VERSION,
                                        compile_examples=False)
    assert report.examples == 1 and examples[0].compact is None


def test_the_imitation_weight_follows_the_schedule_and_ends_at_zero():
    config = replace(Config(), opponent="nullkiller", teacher=True, imitation=(1.0, 0.8, 0.6, 0.4, 0.2),
                     imitation_start=2072)
    assert [config.imitation_weight(update) for update in range(2072, 2080)] == [0.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0,
                                                                                    0.0]
    assert replace(config, teacher=False).imitation_weight(2073) == 0.0


def test_the_command_line_takes_the_opponent_and_the_schedule():
    from heroes.__main__ import _config
    import argparse
    arguments = argparse.Namespace(opponent="nullkiller", teacher=True, imitation="1,0.5", imitation_start=10)
    config = _config(arguments)
    assert config.opponent == "nullkiller" and config.teacher and config.imitation == (1.0, 0.5)
    assert config.imitation_start == 10
    # A game whose engine went silent against the built-in opponent fails instead of waiting forever.
    from heroes.config import OPPONENT_IDLE_SECONDS
    assert config.limits.idle_seconds == OPPONENT_IDLE_SECONDS
    assert _config(argparse.Namespace(opponent="nullkiller", max_days=50)).limits.max_days == 50
    assert _config(argparse.Namespace()).limits.idle_seconds is None  # self-play keeps waiting
    with pytest.raises(ValueError):
        _config(argparse.Namespace(opponent=None, teacher=True))


def _log_line(clock, thread, category, text, level="INFO"):
    return f"[2026-Nov-29 03:06:{clock:09.6f}] {level} [{thread}] {category} - {text}\n"


def test_the_opponents_turns_are_read_from_the_engine_log(tmp_path):
    from heroes.actor import opponent_turns
    turn = "NKAI::AIGateway::makingTurn"
    lines = [_log_line(1.0, turn, "ai", "Player 0 (red) starting turn, day 1"),
             _log_line(1.1, turn, "ai", "Player 0 (red) ends turn"),
             _log_line(1.2, turn, "global", "Player 0 (red) ended turn"),
             _log_line(2.0, turn, "ai", "Player 0 (red) starting turn, day 2"),
             _log_line(2.1, turn, "ai", "Player 0 (red) ends turn"),
             # Day 3 begins before day 2 has ended: the repeated end of turn ends day 3, whose requests are refused.
             _log_line(2.2, turn, "ai", "Player 0 (red) starting turn, day 3"),
             _log_line(2.3, "runServer", "network", "Player is not allowed to perform this action!", "ERROR"),
             _log_line(2.3, "runServer", "global", "Got false in applying 16RecruitCreatures... that request must "
                                                   "have been fishy!", "ERROR"),
             _log_line(2.4, turn, "global", "Player 0 (red) ended turn"),
             _log_line(2.5, "runServer", "network", "Player is not allowed to perform this action!", "ERROR"),
             _log_line(2.6, turn, "ai", "Player 0 (red) starting turn, day 4")]  # and the client deadlocks
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "VCMI_Client_log.txt").write_text("".join(lines))
    assert opponent_turns(tmp_path) == {"turns": 4, "overlaps": 2, "refused": 2, "avoided": 0}
    assert opponent_turns(tmp_path / "missing") is None


def test_an_end_of_turn_left_unrepeated_is_counted(tmp_path):
    from heroes.actor import opponent_turns
    turn = "NKAI::AIGateway::makingTurn"
    # Patch 0036: day 2 begins before day 1's thread looks again, and that thread does not end day 2.
    lines = [_log_line(1.0, turn, "ai", "Player 0 (red) starting turn, day 1"),
             _log_line(1.1, turn, "ai", "Player 0 (red) ends turn"),
             _log_line(1.2, turn, "ai", "Player 0 (red) starting turn, day 2"),
             _log_line(1.3, turn, "ai", "Player 0 (red) did not repeat its end of turn: its next turn has begun"),
             _log_line(1.3, turn, "global", "Player 0 (red) ended turn"),
             _log_line(2.0, turn, "ai", "Player 0 (red) ends turn"),
             _log_line(2.1, turn, "global", "Player 0 (red) ended turn"),
             _log_line(3.0, turn, "ai", "Player 0 (red) starting turn, day 3")]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "VCMI_Client_log.txt").write_text("".join(lines))
    assert opponent_turns(tmp_path) == {"turns": 3, "overlaps": 1, "refused": 0, "avoided": 1}


def test_a_hung_game_against_the_opponent_fails_and_keeps_its_engine_folder(fake_engine, tmp_path, model):
    import shutil as shell
    from heroes import actor, train
    from heroes.engine.env import Env, Limits
    engine = fake_engine(days=3, end="hang")  # silent on day 2, as a deadlocked engine is
    config = replace(Config(), opponent="nullkiller", state=tmp_path / "state", backend="torch",
                     limits=Limits(idle_seconds=0.5))
    env = Env(engine, config.limits)
    try:
        game = train._play_job(env, model, actor.Job(5, 7, 1, (1, 2)), config, lambda *_: None)
    finally:
        env.close()
    assert (game.status, game.reason, game.trajectory) == ("failed", "engine_silent", None)
    assert not (config.state / "games" / "game-0000005").exists()
    kept = config.state / train.FAILED_GAMES / "game-0000005"
    assert (kept / "logs" / "process.log").is_file()
    if shell.which("sample"):  # macOS: the hung engine's threads, sampled before it was stopped
        assert (kept / "logs" / "stacks.txt").stat().st_size > 0


class _ScriptedPool:
    """Stands in for ``train.Pool`` with one actor: each game ends at once, a loss, unless its number fails."""

    def __init__(self, failing):
        from collections import deque
        self.failing, self.idle, self.busy, self.submitted, self.ended = set(failing), [0], {}, [], deque()

    def submit(self, path, job):
        self.busy[self.idle.pop()] = job
        self.submitted.append(job)

    def next(self, timeout=1):
        from types import SimpleNamespace
        from heroes.actor import Game
        if not self.busy:
            return None
        index, job = self.busy.popitem()
        self.idle.append(index)
        if job.number in self.failing:
            return "game", index, Game(job, "failed", "engine_silent", None, "No engine event for 120.0 s", 2, (0, 0),
                                       120.0, None)
        trajectory = SimpleNamespace(decisions=(0, 1), reward=-1, window_repeat_indices=(), window_penalty=0.0)
        outcomes = ("loss", "win") if job.learner == 0 else ("win", "loss")
        return "game", index, Game(job, "completed", "natural_terminal", outcomes, None, 9, (0, 2), 1.0, trajectory)


def test_a_failed_game_is_played_again_and_the_seats_follow_the_drawn_seeds(tmp_path):
    """A failed job against the built-in opponent is played once more with its seeds, map and seat, under a new number.
    The new jobs' seats follow their place among the drawn seeds, so a run that replayed a game trains on the same
    games, from the same seats, as one that did not."""
    import io
    import random
    from heroes import train

    def run(failing, name):
        pool = _ScriptedPool(failing)
        config = replace(Config(), opponent="nullkiller", state=tmp_path)
        batch = train.Batch(pool, config, 4, iter(range(101, 200)), 1, train.Display(io.StringIO()),
                            train.Log(tmp_path / f"{name}.jsonl"), seeds=random.Random(5))
        while not batch.done:
            batch.step("weights.pt", timeout=0)
        return pool.submitted, [game.job for game in batch.games]

    def played(job):
        return job.engine_seed, job.policy_seeds, job.learner, job.game_map

    plain, plain_trained = run((), "plain")
    once, once_trained = run({102}, "once")
    twice, twice_trained = run({102, 103}, "twice")
    assert [job.learner for job in plain] == [0, 1, 0, 1]
    assert [job.number for job in once] == [101, 102, 103, 104, 105]
    assert played(once[2]) == played(once[1])  # the failed job, first in line, under the next number
    assert [played(job) for job in once_trained] == [played(job) for job in plain_trained]
    # A job is played again once: when that fails too, the next new job takes its place.
    assert [job.number for job in twice] == [101, 102, 103, 104, 105, 106]
    assert played(twice[3]) not in {played(job) for job in twice[:3]}
    assert [job.learner for job in twice_trained] == [0, 0, 1, 0]


def test_a_game_against_the_builtin_opponent_trains_one_seat_and_returns_the_teachers_examples(
        fake_engine, tmp_path, model, monkeypatch):
    from heroes import actor, train
    from heroes.engine.env import Env, Limits
    engine = fake_engine(days=3, winner=0, teacher=[_recruit_row(), _split_row(count=99)])
    config = replace(Config(), opponent="nullkiller", teacher=True, imitation=(1.0,), imitation_start=0,
                     state=tmp_path / "state", backend="torch")
    monkeypatch.setattr(Config, "engine", lambda self: engine)
    env = Env(engine, Limits())
    try:
        job = actor.Job(5, 7, 1, (1, 2), teacher=True)
        game = train._play_job(env, model, job, config, lambda *_: None)
    finally:
        env.close()
    assert game.status == "completed", game.detail
    assert game.outcomes == ("win", "loss") and game.trajectory.reward == -1 and game.other is None
    assert game.choices[0] == 0 and game.choices[1] > 0  # only the policy's seat (blue) decided
    assert game.teacher_report["examples"] == 1 and game.teacher_report["dropped"] == {"not_offered_split_stack": 1}
    assert len(game.teacher) == 1 and game.teacher[0].category == "recruit" and game.teacher[0].compact is not None
    assert game.mechanics[0] is None and game.mechanics[1]["recruited_accepted"] == {}


def test_the_365_day_deadline_scores_the_policys_seat_minus_one(fake_engine, tmp_path, model, monkeypatch):
    from heroes import actor
    from heroes.engine.env import Env, Limits
    from heroes.game import guard as interaction_guard
    monkeypatch.setattr(actor, "TRAINING_DAY_LIMIT", 3)  # the training deadline, reached on a short scripted game
    env = Env(fake_engine(end="endless"), Limits(max_days=3))
    try:
        game = actor.play_builtin(env, model, actor.Job(6, 7, 0, (1, 2)), tmp_path / "game",
                                  guard=interaction_guard.VERSION)
    finally:
        env.close()
    assert game.status == "truncated" and game.reason == "game_day_limit"
    assert game.trajectory.reward == -1 and game.trajectory.bootstrap == 0.0


mx = pytest.importorskip("mlx.core")


@pytest.mark.skipif(not mx.metal.is_available(), reason="the MLX update needs an Apple GPU")
def test_the_imitation_term_moves_the_labels_and_leaves_ppo_alone_at_zero_weight(play_fake, model):
    from heroes import actor
    from heroes.learner.mlx.update import update
    from heroes.learner.ppo import PPOConfig
    from heroes.model.policy import ContextualActorCritic

    trajectories = [actor.compact_recipe(actor.compile_recipe(play_fake.model, play_fake(learner=0, days=5).trajectory))
                    for _ in range(2)]
    examples, _ = teacher.examples([_recruit_row(index=index) for index in range(3)] + [_split_row()],
                                   play_fake.model, interface=INTERFACE, guard=guard.VERSION)
    config = PPOConfig(games_per_minibatch=1, epochs=1, learning_rate=1e-3)

    def run(**extra):
        twin = ContextualActorCritic(play_fake.model.config)
        twin.load_state_dict(play_fake.model.state_dict())
        for parameter in twin.parameters():
            parameter.requires_grad_(True)
        optimizer = torch.optim.Adam(twin.parameters(), lr=1e-3)
        report = update(twin, optimizer, trajectories, config=config, generator=torch.Generator().manual_seed(0),
                        **extra)
        return twin, report

    plain, plain_report = run()
    zero, zero_report = run(teacher=examples, imitation=0.0)
    taught, taught_report = run(teacher=examples, imitation=1.0)
    assert plain_report.imitation is None and zero_report.imitation is None
    for name, value in plain.state_dict().items():  # two GPU runs agree to rounding, not bit for bit
        assert torch.allclose(zero.state_dict()[name], value, rtol=1e-4, atol=1e-6), name
    assert plain_report.optimizer_steps == taught_report.optimizer_steps == 2
    steps = taught_report.imitation["steps"]
    assert taught_report.imitation["examples"] == 4 and taught_report.imitation["labels"] == 10
    assert len(steps) == 2 and sum(step[0] for step in steps) == 10  # each step takes half of the examples
    for labels, nll, ppo_norm, taught_norm, added in steps:
        assert nll > 0 and ppo_norm > 0 and taught_norm > 0
        assert added == pytest.approx(ppo_norm, rel=1e-4)  # weight 1: each tensor gets PPO's own norm
    assert any(not torch.allclose(taught.state_dict()[name], value, rtol=1e-3, atol=1e-5)
               for name, value in plain.state_dict().items())
