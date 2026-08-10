"""Everything a training run can be told, in one place.

Edit a default here to change it for good; the command line overrides the few
values worth flipping per run. Paths default to the layout on the training Mac
and follow ``HEROES_ARTIFACTS`` and ``HEROES_VCMI`` when those are set.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from .engine.env import Limits
from .engine.process import Engine
from .game import guard
from .learner.ppo import PPOConfig

REPOSITORY = Path(__file__).resolve().parents[1]
PUBLISHED_CHECKPOINT = REPOSITORY / "checkpoints" / "update-002025.pt"
# The update by whole games: a step takes all windows of ten trajectories (a game gives one, a 365-day game
# two), so a batch of 100 games is some sixteen steps a pass and a batch of ten games one. It makes one pass;
# given more epochs, a further pass is made only while the first games of it show a mean KL below the target.
# Its time grows with the number of decisions, where the window updates above also grow with the length of a game.
#
# Adam's first moment is not used (``momentum`` 0): each step follows its own ten trajectories. A checkpoint
# keeps the moment of the update that made it, and with the usual 0.9 the few steps of this update spent three
# quarters of their movement on that kept moment, a direction no game of the batch had a part in. The second
# moment a checkpoint keeps fits the steps that made it as well: a run that changes the update's settings
# starts a new optimizer (``Config.new_optimizer``), and the rate here is for an optimizer of this update's
# own: one pass then moves the policy by a KL of about 0.001 on games it was not trained on.
#
# The value loss trains the value head alone (``value_trunk`` 0), so that nothing the policy reads is moved
# for the value's sake. Journal, 2026-11-22.
WHOLE_GAMES_MLX_PPO = PPOConfig(games_per_minibatch=10, epochs=1, learning_rate=1e-3, target_kl=0.01,
                                value_trunk=0.0, momentum=0.0)
# Against the built-in opponent, a game whose engine sends nothing for this long fails, and its job is played again
# (train.Batch). Nullkiller can deadlock its client: when a turn of its own begins while its previous turn is still
# ending, the engine stops for good and never ends the game (journal, 2026-11-29). The longest whole game of the
# first round against it, 366 days, took 166 s.
OPPONENT_IDLE_SECONDS = 120.0


def _artifacts():
    return Path(os.environ.get("HEROES_ARTIFACTS", "~/Projects/Heroes-artifacts")).expanduser()


def _vcmi():
    return Path(os.environ.get("HEROES_VCMI", _artifacts() / "runtime/local-v8-native-selfplay-v1/bin/vcmiclient")).expanduser()


def _training_state():
    directory = "training-codex-2025-fast" if "Heroes-codex" in REPOSITORY.parts else "training-2025-fast"
    return _artifacts() / directory


@dataclass(frozen=True)
class Config:
    # Where things are.
    vcmi: Path = field(default_factory=_vcmi)  # the patched vcmiclient, built by tools/prepare_vcmi.py
    game_data: Path = field(default_factory=lambda: _artifacts() / "game-data")  # holds the original game's Data
    game_map: Path = REPOSITORY / "maps" / "hero-management-v6-36x36-gold.vmap"
    state: Path = field(default_factory=_training_state)  # checkpoints, log, running games
    legacy: Path = field(default_factory=lambda: _artifacts() / "selfplay-ten-then-check")  # imported once

    # How games are played.
    workers: int = 24  # concurrent games, capped at the requested batch size
    limits: Limits = Limits()
    guard: str | None = guard.VERSION  # repeated no-progress actions the policy may not sample; None for none
    keep_game_files: bool = False  # keep every game's engine folder instead of deleting it
    # Practice games: a file listing start positions (heroes/starts.py). Every game then begins from one of
    # them, the training map with the heroes elsewhere, instead of from the training map as it is.
    starts: Path | None = None
    # Show blue the map mirrored left to right, so both seats see it from red's side (Engine.mirrored). Needs an
    # engine that can mirror, and a map whose two sides mirror each other for the seats to see the same world.
    mirror_blue: bool = False
    # Instead: in each game, show the seats whose main town stands right of the map's middle the map mirrored left to
    # right, so every seat sees its own start on the left (Engine.seat_relative). For maps without mirrored sides.
    seat_relative: bool = False

    # What a game is trained on.
    both_seats: bool = False  # train on the opponent seat's experience too: two trajectories per game
    play_during_update: bool = False  # collect the next batch while the update runs, one update behind; torch backend only
    # Start this run's updates with a new Adam optimizer instead of the checkpoint's. A checkpoint keeps the
    # moments of the update that made it; they fit that update's steps (its minibatch, its rate) and no other's.
    new_optimizer: bool = False
    # Against the engine's built-in opponent instead of self-play (journal, 2026-11-29): the policy plays one seat,
    # alternating by game, and the engine's Nullkiller at Pawn the other; only the policy's seat is trained on.
    opponent: str | None = None
    # Against a frozen checkpoint instead of self-play (journal, 2026-12-13, "exploit1"): the policy plays one seat,
    # alternating by game as against the built-in opponent; the other seat plays this checkpoint's weights, which never
    # change, and is never trained on, also when the day limit ends the game. Played by the Python seats.
    frozen_opponent: Path | None = None
    # With an opponent: the engine records its army requests (heroes.teacher), and the update adds an imitation
    # term on those our interface can make. ``imitation`` gives its weight, relative to the PPO gradient's norm,
    # for the first, second, ... update after ``imitation_start`` (the update the run's lineage started from);
    # beyond the list, and without a teacher, the weight is 0.
    teacher: bool = False
    imitation: tuple = ()
    imitation_start: int | None = None
    # The engine's battle record in every game (Engine.battle_record): its start-of-day lines give each seat's and
    # its opponent's whole armies on days 7, 14 and 28, which the log keeps as ``parity`` (heroes.parity). The
    # policy is never shown it. With ``parity_bonus`` above 0, each trained seat also gets ``parity_bonus × min(1,
    # its own whole army / the day's scale)`` on each of those days, ``parity_scales`` giving one reference army per
    # day (journal, 2026-11-30). 0, the default, leaves the rewards as they are.
    battle_record: bool = False
    parity_bonus: float = 0.0
    parity_scales: tuple = ()
    # The bonus days, when they are not the engine's three (journal, 2026-12-03), with one scale each. Any other
    # day needs ``day_lines``: the record's line at the start of every day (Engine.day_lines), of which the log
    # then also keeps each week's. With ``parity_complete`` a seat that wins is paid the whole bonus of every
    # bonus day its game did not reach, so that winning early is never worth less than holding out. With credit by
    # game day (``ppo.day_lambda`` or ``ppo.day_discount`` below 1) each of those days counts as the update would
    # have counted it from the game's last day, its weight times their product per day ahead (``Plan.decay``).
    parity_days: tuple = (7, 14, 28)
    parity_complete: bool = False
    day_lines: bool = False
    # What the bonus reads: the "whole" army, or the "field" army, the heroes' alone (heroes.parity). The log keeps
    # both in every game with the record, as ``parity`` and ``field``.
    parity_measure: str = "whole"
    # One weight per bonus day in place of ``parity_bonus`` on every day (heroes.parity.Plan.weights); with it,
    # ``parity_bonus`` holds the largest of them.
    parity_weights: tuple = ()
    # With ``defeat_penalty`` above 0, each of the first four battles a trained seat's hero starts against a neutral
    # stack and loses costs that much, from the seat's own event tally (heroes.defeats; journal, 2026-11-30).
    # Self-play only; 0, the default, leaves the rewards as they are.
    defeat_penalty: float = 0.0
    defeat_limit: int | None = 4  # the battles of a game that cost it; None: every one (journal, 2026-12-03)
    # With ``gathering_bonus`` above 0, each neutral resource pile and treasure chest a trained seat's heroes visit, and
    # each mine they take from no one or from the opponent, pays that much, a mine twice as much, for the first
    # ``gathering_limit`` of a game (None: every one), from the seat's own event tally (heroes.gathering; journal,
    # 2026-12-05). Self-play only; 0, the default, leaves the rewards as they are.
    gathering_bonus: float = 0.0
    gathering_limit: int | None = 30
    # With ``growth_bonus`` above 0, each trained seat is paid the change of ``growth_bonus × ln(1 + its whole army /
    # growth_scale)`` from each day to the next (heroes.growth; journal, 2026-12-04). It needs ``day_lines``.
    # 0, the default, leaves the rewards as they are.
    growth_bonus: float = 0.0
    growth_scale: float = 1000.0
    # With ``economy_bonus``, two weights (income, growth), each trained seat is paid the change of ``w_income ×
    # ln(1 + daily income in gold / s_income) + w_growth × ln(1 + weekly growth value / s_growth)`` from each day to
    # the next, ``economy_scales`` giving the two scales (heroes.economy; journal, 2026-12-04). It needs
    # ``day_lines`` and an engine that records the economy (Engine.economy). Empty, the default, changes nothing.
    economy_bonus: tuple = ()
    economy_scales: tuple = (1000.0, 1000.0)
    # With ``standing_bonus`` above 0, each trained seat is paid the change of ``standing_bonus × its share of the two
    # whole armies`` from each day to the next, settled at 1 for a winner and 0 for a loser; a day-limit draw keeps its
    # last share (heroes.standing; journal, 2026-12-12). It needs ``day_lines``. 0, the default, changes nothing.
    standing_bonus: float = 0.0
    # Every visible neutral stack shows the policy its size band (Engine.stack_sizes; temporary restriction "No
    # neutral stack size"). A checkpoint shown bands for the first time starts with those inputs' weights at zero
    # (tools/experiments/stack_size_parent.py).
    stack_sizes: bool = False
    # Every visible neutral stack shows the policy its threat level against the seat's strongest hero, as VCMI's
    # popup names it with its interface enhancements (Engine.threat_levels). A checkpoint shown threat levels for the
    # first time starts with those inputs' weights at zero (tools/experiments/threat_parent.py).
    threat_levels: bool = False

    # How the policy learns.
    games_per_update: int | None = None  # one update after all requested games unless a batch size is set
    backend: str = "mlx"  # "mlx" on Apple GPUs, "torch" for the slow reference
    ppo: PPOConfig = PPOConfig()
    # A step size that follows the measured KL (heroes.train.step_size; journal, 2026-12-12). With ``kl_band``, two
    # numbers LOW and HIGH, an update steps ``kl_factor`` times as far as the one before it when that one's
    # approximate KL was below LOW, ``kl_factor`` times less far when it was above HIGH, and as far otherwise, from a
    # tenth to ten times ``ppo.learning_rate``. Empty, the default, keeps ``ppo.learning_rate`` for every update.
    kl_band: tuple = ()
    kl_factor: float = 1.5
    initial_checkpoint: Path | None = None  # use when the chosen state has no saved checkpoint

    def imitation_weight(self, update):
        """The imitation term's weight in ``update``: 0 without a teacher or beyond the schedule."""
        if not self.teacher or self.imitation_start is None:
            return 0.0
        index = update - self.imitation_start - 1
        return float(self.imitation[index]) if 0 <= index < len(self.imitation) else 0.0

    def engine(self):
        return Engine(self.vcmi, self.game_data, self.game_map, replay_ledger=self.keep_game_files,
                      mirrored=(1,) if self.mirror_blue else (), seat_relative=self.seat_relative,
                      battle_record=self.battle_record, day_lines=self.day_lines, stack_sizes=self.stack_sizes,
                      threat_levels=self.threat_levels, economy=bool(self.economy_bonus),
                      hero_threats=guard.fights(self.guard) > 0, town_threats=guard.towns(self.guard) > 0)

    def parity_plan(self):
        """What the start-of-day record is used for (heroes.parity.Plan); None without the record."""
        from .parity import Plan
        if not self.battle_record:
            return None
        return Plan(self.parity_bonus, tuple(self.parity_scales), tuple(self.parity_days), self.parity_complete,
                    self.day_lines, self.parity_measure, tuple(self.parity_weights),
                    self.ppo.day_discount * self.ppo.day_lambda)
