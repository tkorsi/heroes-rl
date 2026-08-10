"""Command line: ``python -m heroes train 1000`` or ``python -m heroes check``."""
from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path

from .config import Config, OPPONENT_IDLE_SECONDS, PUBLISHED_CHECKPOINT, WHOLE_GAMES_MLX_PPO


def _path(text):
    return Path(text).expanduser().resolve()  # "--state=~/x" reaches us with the tilde unexpanded


def _config(arguments):
    config = Config()
    changes = {name: getattr(arguments, name) for name in ("state", "legacy", "vcmi", "game_data", "game_map",
                                                           "workers", "games_per_update", "backend", "starts")
               if getattr(arguments, name, None) is not None}
    if "state" not in changes and "legacy" not in changes:
        changes["initial_checkpoint"] = PUBLISHED_CHECKPOINT
    if getattr(arguments, "max_days", None) is not None:
        changes["limits"] = replace(config.limits, max_days=arguments.max_days)
    for name in ("keep_game_files", "both_seats", "play_during_update", "new_optimizer", "mirror_blue", "seat_relative",
                 "battle_record", "stack_sizes", "threat_levels"):
        if getattr(arguments, name, False):
            changes[name] = True
    if getattr(arguments, "day_lines", False):
        changes.update(battle_record=True, day_lines=True)
    weights = ()
    if getattr(arguments, "parity_weights", None) is not None:
        if getattr(arguments, "parity_bonus", None) is not None:
            raise ValueError("--parity-weights gives every bonus day its weight: leave --parity-bonus out")
        try:
            weights = tuple(float(item) for item in arguments.parity_weights.split(",") if item.strip())
        except ValueError:
            raise ValueError("--parity-weights takes numbers, comma separated") from None
        if not weights or not all(math.isfinite(item) and item >= 0 for item in weights) or not max(weights) > 0:
            raise ValueError("--parity-weights takes one weight of zero or more for each bonus day, not all zero")
        arguments.parity_bonus = max(weights)
    if getattr(arguments, "parity_bonus", None) is not None:
        scales = tuple(float(item) for item in (getattr(arguments, "parity_scales", None) or "").split(",") if item.strip())
        days = config.parity_days
        if getattr(arguments, "parity_days", None) is not None:
            try:
                days = tuple(int(item) for item in arguments.parity_days.split(",") if item.strip())
            except ValueError:
                raise ValueError("--parity-days takes game days, comma separated") from None
            if not days or days[0] < 1 or any(later <= day for day, later in zip(days, days[1:])):
                raise ValueError("--parity-days takes game days in ascending order")
        if not arguments.parity_bonus > 0 or len(scales) != len(days) or any(scale <= 0 for scale in scales):
            raise ValueError(f"--parity-bonus takes a positive weight and --parity-scales {len(days)} positive armies, "
                             "one for each bonus day")
        if weights and len(weights) != len(days):
            raise ValueError(f"--parity-weights takes {len(days)} weights, one for each bonus day")
        changes.update(battle_record=True, parity_bonus=arguments.parity_bonus, parity_scales=scales, parity_days=days,
                       parity_weights=weights,
                       parity_complete=bool(getattr(arguments, "parity_complete", False)),
                       parity_measure=getattr(arguments, "parity_measure", None) or config.parity_measure)
        if not set(days) <= set(config.parity_days):  # a day the engine does not measure by itself
            changes["day_lines"] = True
    elif (getattr(arguments, "parity_scales", None) is not None or getattr(arguments, "parity_days", None) is not None
          or getattr(arguments, "parity_complete", False) or getattr(arguments, "parity_measure", None) is not None):
        raise ValueError("--parity-scales, --parity-days, --parity-complete and --parity-measure go with --parity-bonus")
    if getattr(arguments, "defeat_penalty", None) is not None:
        if not (math.isfinite(arguments.defeat_penalty) and arguments.defeat_penalty > 0):
            raise ValueError("--defeat-penalty takes a positive weight")
        if getattr(arguments, "opponent", None) is not None:
            raise ValueError("--defeat-penalty is for self-play")
        changes["defeat_penalty"] = arguments.defeat_penalty
        if getattr(arguments, "defeat_limit", None) is not None:
            if arguments.defeat_limit < 0:
                raise ValueError("--defeat-limit takes a number of battles, or 0 for every battle")
            changes["defeat_limit"] = arguments.defeat_limit or None
    elif getattr(arguments, "defeat_limit", None) is not None:
        raise ValueError("--defeat-limit goes with --defeat-penalty")
    if getattr(arguments, "gathering_bonus", None) is not None:
        if not (math.isfinite(arguments.gathering_bonus) and arguments.gathering_bonus > 0):
            raise ValueError("--gathering-bonus takes a positive weight")
        if getattr(arguments, "opponent", None) is not None:
            raise ValueError("--gathering-bonus is for self-play")
        changes["gathering_bonus"] = arguments.gathering_bonus
        if getattr(arguments, "gathering_limit", None) is not None:
            if arguments.gathering_limit < 0:
                raise ValueError("--gathering-limit takes a number of pickups, or 0 for every one")
            changes["gathering_limit"] = arguments.gathering_limit or None
    elif getattr(arguments, "gathering_limit", None) is not None:
        raise ValueError("--gathering-limit goes with --gathering-bonus")
    if getattr(arguments, "growth_bonus", None) is not None:
        scale = getattr(arguments, "growth_scale", None)
        scale = config.growth_scale if scale is None else scale
        if not (math.isfinite(arguments.growth_bonus) and arguments.growth_bonus > 0
                and math.isfinite(scale) and scale > 0):
            raise ValueError("--growth-bonus takes a positive weight and --growth-scale a positive army")
        if getattr(arguments, "opponent", None) is not None:
            raise ValueError("--growth-bonus is for self-play")
        # The bonus reads every day's line of the battle record.
        changes.update(growth_bonus=arguments.growth_bonus, growth_scale=scale, battle_record=True, day_lines=True)
    elif getattr(arguments, "growth_scale", None) is not None:
        raise ValueError("--growth-scale goes with --growth-bonus")
    if getattr(arguments, "economy_bonus", None) is not None:
        from . import economy
        weights = tuple(float(item) for item in arguments.economy_bonus.split(","))
        scales = getattr(arguments, "economy_scales", None)
        scales = config.economy_scales if scales is None else tuple(float(item) for item in scales.split(","))
        try:
            economy.check(weights, scales)
        except ValueError:
            raise ValueError("--economy-bonus takes two weights of zero or more, not both zero, and --economy-scales "
                             "two positive scales: income, growth") from None
        if getattr(arguments, "opponent", None) is not None:
            raise ValueError("--economy-bonus is for self-play")
        # The bonus reads the economy in every day's line of the battle record.
        changes.update(economy_bonus=weights, economy_scales=scales, battle_record=True, day_lines=True)
    elif getattr(arguments, "economy_scales", None) is not None:
        raise ValueError("--economy-scales goes with --economy-bonus")
    if getattr(arguments, "standing_bonus", None) is not None:
        if not (math.isfinite(arguments.standing_bonus) and arguments.standing_bonus > 0):
            raise ValueError("--standing-bonus takes a positive weight")
        if getattr(arguments, "opponent", None) is not None:
            raise ValueError("--standing-bonus is for self-play")
        # The standing reads both armies in every day's line of the battle record.
        changes.update(standing_bonus=arguments.standing_bonus, battle_record=True, day_lines=True)
    if getattr(arguments, "opponent", None) is not None:
        changes["opponent"] = arguments.opponent
        # The built-in opponent can hang the engine: such a game fails after this silence and is played again.
        changes["limits"] = replace(changes.get("limits", config.limits), idle_seconds=OPPONENT_IDLE_SECONDS)
    if getattr(arguments, "frozen_opponent", None) is not None:
        if getattr(arguments, "opponent", None) is not None:
            raise ValueError("--frozen-opponent and --opponent are two opponents: give one")
        if getattr(arguments, "both_seats", False):
            raise ValueError("--frozen-opponent trains the policy's seat alone, not --both-seats")
        frozen = Path(arguments.frozen_opponent).expanduser()
        if not frozen.is_file():
            raise ValueError(f"--frozen-opponent: no checkpoint file {frozen}")
        changes["frozen_opponent"] = frozen.resolve()
    if getattr(arguments, "teacher", False):
        if getattr(arguments, "opponent", None) is None:
            raise ValueError("--teacher records the built-in opponent of --opponent")
        changes["teacher"] = True
    if getattr(arguments, "imitation", None) is not None:
        weights = tuple(float(item) for item in arguments.imitation.split(",") if item.strip())
        if any(weight < 0 for weight in weights) or getattr(arguments, "imitation_start", None) is None:
            raise ValueError("--imitation takes nonnegative weights and needs --imitation-start")
        changes["imitation"] = weights
        changes["imitation_start"] = arguments.imitation_start
    budgets = {name: getattr(arguments, name, None) for name in ("stack_moves", "windows", "decisions", "reorders")}
    useful_windows = bool(getattr(arguments, "useful_windows", False))
    touring = bool(getattr(arguments, "tour", False))
    targeting = bool(getattr(arguments, "targets", False))
    resting = getattr(arguments, "restless", None) or 0
    fighting = getattr(arguments, "fights", None)
    sieging = getattr(arguments, "towns", None)
    if (useful_windows or touring or targeting or resting or fighting is not None or sieging is not None
            or any(value is not None for value in budgets.values())):
        from .game import guard
        changes["guard"] = guard.version(**budgets, useful_windows=useful_windows, tour=touring, targets=targeting,
                                         restless=resting, fights=fighting, towns=sieging)
    ppo = {name: getattr(arguments, name) for name in ("windows_per_minibatch", "windows_per_game", "learning_rate",
                                                         "games_per_minibatch", "epochs", "target_kl", "step_kl_stop",
                                                         "adam_update_limit", "value_trunk", "momentum",
                                                         "gae_lambda", "day_discount", "day_lambda", "win_discount")
           if getattr(arguments, name, None) is not None}
    if getattr(arguments, "clip_apart", False):
        ppo["clip_apart"] = True
    if getattr(arguments, "kl_band", None) is not None:
        try:
            band = tuple(float(item) for item in arguments.kl_band.split(","))
        except ValueError:
            raise ValueError("--kl-band takes two numbers, comma separated") from None
        factor = getattr(arguments, "kl_factor", None)
        factor = config.kl_factor if factor is None else factor
        if len(band) != 2 or not all(math.isfinite(item) for item in band) or not 0 < band[0] < band[1]:
            raise ValueError("--kl-band takes LOW,HIGH with 0 < LOW < HIGH")
        if not (math.isfinite(factor) and factor > 1):
            raise ValueError("--kl-factor takes a number above 1")
        changes.update(kl_band=band, kl_factor=factor)
    elif getattr(arguments, "kl_factor", None) is not None:
        raise ValueError("--kl-factor goes with --kl-band")
    windows = any(name.startswith("windows_") for name in ppo)
    if windows and any(name in ppo for name in ("games_per_minibatch", "target_kl", "step_kl_stop",
                                                "adam_update_limit")):
        raise ValueError("An update takes windows or whole games per step, not both")
    for name in ("step_kl_stop", "adam_update_limit"):
        if name in ppo and changes.get("backend", config.backend) != "mlx":
            raise ValueError(f"--{name.replace('_', '-')} needs the MLX update")
    defaults = config.ppo
    if "games_per_minibatch" in ppo or (changes.get("backend", config.backend) == "mlx" and not windows):
        # The MLX update is by whole games unless window counts are given.
        defaults = WHOLE_GAMES_MLX_PPO
    changes["ppo"] = replace(defaults, **ppo)
    return replace(config, **changes)


def _check(config):
    """Report what a training run would start from, without playing or writing anything."""
    from . import checkpoint
    from .train import restore, update_function
    config.engine().check()
    print(f"engine     {config.vcmi}")
    print(f"map        {config.game_map}")
    update_function(config)
    print(f"backend    {config.backend} is available")
    state = restore(config, save=False)
    empty = checkpoint.latest(config.state) is None
    source = config.initial_checkpoint or state.origin
    print(f"state      {config.state}" + (f" (empty; starts from {source})" if empty else ""))
    print(f"continues  {state.progress}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="heroes", description="Self-play training for Heroes III on headless VCMI.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("train", "Play games and train on them."),
                       ("check", "Show what a run would start from. Plays and writes nothing.")):
        command = commands.add_parser(name, help=text, description=text)
        if name == "train":
            command.add_argument("games", type=int, help="number of games to play in this run")
            command.add_argument("--fresh", action="store_true",
                                 help="start from a random policy when the state folder is empty")
            command.add_argument("--games-per-update", type=int, help="games per PPO update (default: all requested games)")
            command.add_argument("--workers", type=int, help=f"games in play at once (default {Config.workers})")
            command.add_argument("--keep-game-files", action="store_true", help="keep every game's engine folder")
            command.add_argument("--both-seats", action="store_true",
                                 help="train on both seats of every game: two trajectories per game")
            command.add_argument("--play-during-update", action="store_true",
                                 help="play the next batch while the update runs; its first games use the weights "
                                      "from before that update (with --backend torch only)")
            command.add_argument("--stack-moves", type=int,
                                 help="stack rearrangements a hero or town may do per game day (default 32)")
            command.add_argument("--windows", type=int,
                                 help="windows a hero or town may open per game day (default: no daily budget)")
            command.add_argument("--decisions", type=int,
                                 help="decisions a seat may take per game day before it can only close windows "
                                      "and end its turn (default: no budget)")
            command.add_argument("--reorders", type=int,
                                 help="swaps of two slots inside one army per game day; moving stacks between "
                                      "armies, splitting and merging are not counted (default: no limit of its own)")
            command.add_argument("--useful-windows", action="store_true",
                                 help="open a building only while it can be built, and do not reopen a stack whose "
                                      "window showed no upgrade until something changes")
            command.add_argument("--tour", action="store_true",
                                 help="coarser actions: the guard walks each town's windows once a day and when a "
                                      "hero arrives, and the policy only answers what they offer, moves heroes and "
                                      "ends its turn (heroes.game.guard; Python seats only)")
            command.add_argument("--targets", action="store_true",
                                 help="coarser moves: a hero may be sent only to a visible object other than the "
                                      "seat's own heroes or to the frontier of what is revealed "
                                      "(heroes.game.guard; Python seats only)")
            command.add_argument("--restless", nargs="?", const=1, type=int, choices=(1, 2),
                                 help="no idle heroes: a seat may not end its turn while a hero on the map with "
                                      "movement left has not tried a move today and has a permitted target; "
                                      "with 2, a hero in one of the seat's towns while an enemy hero is in view may "
                                      "stay (heroes.game.guard; Python seats only)")
            command.add_argument("--fights", type=int, choices=range(2, 13), metavar="LEVEL",
                                 help="no hopeless fights: a hero may not be moved onto a visible neutral stack whose "
                                      "threat level against it, as VCMI's popup names it (2 'very weak' to 12 "
                                      "'impossible'), is LEVEL or more, nor next to one; needs an engine that sends "
                                      "each hero's levels (heroes.game.guard; Python seats only)")
            command.add_argument("--towns", type=int, choices=range(2, 13), metavar="LEVEL",
                                 help="no hopeless sieges: a hero may not be moved onto a visible neutral town whose "
                                      "level against it, that of a neutral stack as strong as its garrison, is LEVEL "
                                      "or more; needs an engine that sends each hero's levels against neutral towns "
                                      "(heroes.game.guard; Python seats only)")
            command.add_argument("--games-per-minibatch", type=int,
                                 help="trajectories per optimizer step, 0 for every one of the batch (default 10): "
                                      "a step uses all loss windows of its games; a game gives one trajectory, "
                                      "a 365-day game two")
            command.add_argument("--epochs", type=int,
                                 help="passes of the update over the batch (default 1)")
            command.add_argument("--target-kl", type=float,
                                 help="by whole games with more than one pass: make no further pass once the first "
                                      "games of it show a mean KL above this from the policy that played them "
                                      "(default 0.01)")
            command.add_argument("--step-kl-stop", type=float,
                                 help="by whole games, MLX: also end the update inside an epoch, before any step "
                                      "whose own games show a mean KL above this from the policy that played them "
                                      "(default: off; --target-kl ends an update only between epochs)")
            command.add_argument("--adam-update-limit", type=float,
                                 help="by whole games, MLX: scale down each tensor's Adam step whenever the root mean "
                                      "square of its gradient over the root of its second moment exceeds this "
                                      "(StableAdamW's update clipping; 1 as published; default: off)")
            command.add_argument("--learning-rate", type=float,
                                 help="Adam step size (default 1e-3 by whole games, 3e-4 by windows)")
            command.add_argument("--kl-band",
                                 help="LOW,HIGH: a step size that follows the measured KL. An update steps "
                                      "--kl-factor times as far as the one before it when that one's approximate KL "
                                      "was below LOW, that many times less far when it was above HIGH, and as far "
                                      "otherwise, from a tenth to ten times --learning-rate; the checkpoint keeps "
                                      "the rate and KL it was made with, so a later run goes on from them "
                                      "(heroes.train.step_size)")
            command.add_argument("--kl-factor", type=float,
                                 help="with --kl-band: the factor of each change of the step size, above 1 "
                                      "(default 1.5)")
            command.add_argument("--value-trunk", type=float,
                                 help="share of the value loss's gradient that reaches the network the policy "
                                      "reads, 0 to 1 (default 0 by whole games: the value loss trains the value "
                                      "head alone; 1 by windows)")
            command.add_argument("--clip-apart", action="store_true",
                                 help="clip the value head's gradient by its own norm and every other parameter's "
                                      "by theirs, instead of all by one norm: a value head far from its targets "
                                      "then no longer scales the policy's step down (by whole games)")
            command.add_argument("--new-optimizer", action="store_true",
                                 help="start this run's updates with a new Adam optimizer, not the checkpoint's: "
                                      "for the first run after the update's settings changed (later runs "
                                      "continue the optimizer the checkpoint then holds)")
            command.add_argument("--momentum", type=float,
                                 help="Adam's first-moment coefficient, 0 to below 1 (default 0 by whole games: a "
                                      "step follows its own minibatch and nothing kept from an earlier update; "
                                      "0.9 by windows)")
            command.add_argument("--gae-lambda", type=float,
                                 help="how far back an advantage reaches, 0 to 1 (default 1): with 1 it is every "
                                      "later reward less the value the network gave at the decision; below 1 a "
                                      "later reward, or a later change of the network's value, counts by that "
                                      "factor per decision between")
            command.add_argument("--day-discount", type=float,
                                 help="discount per game day, above 0 to 1 (default 1): a reward n game days after a "
                                      "decision counts by this factor to the n-th power, so that an earlier win is "
                                      "worth more than a later one; decisions of one day are not discounted")
            command.add_argument("--day-lambda", type=float,
                                 help="like --gae-lambda but per game day, 0 to 1 (default 1): a later change of the "
                                      "network's value counts by this factor per game day between")
            command.add_argument("--win-discount", type=float,
                                 help="a win on game day T is worth this factor to the power T - 1 instead of 1, "
                                      "above 0 to 1 (default 1); a loss or a day-limit draw stays -1 whenever it "
                                      "comes, so only the winner gains from time and the loser gains nothing by "
                                      "holding out (unlike --day-discount)")
            command.add_argument("--windows-per-minibatch", type=int,
                                 help="instead of whole games: loss windows of 16 decisions per optimizer step, "
                                      "each replayed from the start of its game (the earlier update; default 2)")
            command.add_argument("--windows-per-game", type=int,
                                 help="with --windows-per-minibatch: windows drawn from the same game per "
                                      "minibatch (default 1; must divide --windows-per-minibatch)")
            command.add_argument("--mirror-blue", action="store_true",
                                 help="show blue the map mirrored left to right, so both seats see it from red's "
                                      "side and what one learns serves the other (needs an engine that can "
                                      "mirror; meant for a map whose two sides mirror each other)")
            command.add_argument("--seat-relative", action="store_true",
                                 help="in each game, show the seats whose main town stands right of the map's "
                                      "middle the map mirrored left to right, so every seat sees its own start on "
                                      "the left (for maps whose sides do not mirror each other; needs an engine "
                                      "that can mirror and a .vmap)")
            command.add_argument("--starts", type=_path,
                                 help="practice games: a file listing start positions (heroes/starts.py); every "
                                      "game begins from one of them instead of from the training map as it is")
            command.add_argument("--max-days", type=int,
                                 help="stop a game at its first decision after this game day (default 365, where a "
                                      "stopped game is a draw that trains both seats with -1; a game stopped "
                                      "earlier is cut off, and the value the network gave at the next decision "
                                      "stands in for the rest of it)")
            command.add_argument("--opponent", choices=("nullkiller",),
                                 help="play the engine's built-in Nullkiller at Pawn instead of self-play: the "
                                      "policy plays one seat, alternating by game, and only that seat is trained on; "
                                      f"a game whose engine is silent for {OPPONENT_IDLE_SECONDS:.0f} s fails and its "
                                      "job is played once more")
            command.add_argument("--frozen-opponent", metavar="CHECKPOINT",
                                 help="play a frozen checkpoint instead of self-play: the policy plays one seat, "
                                      "alternating by game, and only that seat is trained on, also in a 365-day "
                                      "draw; the checkpoint's weights never change (Python seats)")
            command.add_argument("--teacher", action="store_true",
                                 help="with --opponent: record the opponent's army requests and add an imitation "
                                      "term on those the action interface can make (heroes/teacher.py)")
            command.add_argument("--imitation",
                                 help="with --teacher: the imitation term's weight relative to the PPO gradient's "
                                      "norm in the first, second, ... update after --imitation-start, comma "
                                      "separated; 0 beyond the list")
            command.add_argument("--imitation-start", type=int,
                                 help="the update the run's lineage started from (for --imitation)")
            command.add_argument("--seed", type=int,
                                 help="for measurements: draw the games' seeds from this number, so that two runs "
                                      "play the same games")
            command.add_argument("--battle-record", action="store_true",
                                 help="the engine records every game's battles and both players' whole armies at the "
                                      "start of days 7, 14 and 28, which the log keeps (needs an engine that can "
                                      "record battles; never shown to the policy)")
            command.add_argument("--parity-bonus", type=float,
                                 help="with the battle record: each trained seat gets this times min(1, its own whole "
                                      "army / the day's reference) at the start of days 7, 14 and 28 (heroes.parity)")
            command.add_argument("--parity-scales",
                                 help="with --parity-bonus: the reference whole armies of days 7, 14 and 28, or of "
                                      "each of --parity-days, comma separated")
            command.add_argument("--parity-days",
                                 help="with --parity-bonus: the bonus days instead of 7, 14 and 28, ascending and "
                                      "comma separated; any other day needs an engine that can record every day")
            command.add_argument("--parity-complete", action="store_true",
                                 help="with --parity-bonus: a seat that wins is paid the bonus of every bonus day "
                                      "after the game's last, so that winning is never worth less than waiting; "
                                      "with --day-lambda below 1, each of them times that factor per day ahead")
            command.add_argument("--parity-weights",
                                 help="in place of --parity-bonus: one weight for each bonus day, comma separated, "
                                      "so that days can pay differently (0: a day that pays nothing)")
            command.add_argument("--parity-measure", choices=("whole", "field"),
                                 help="with --parity-bonus: the army the bonus reads, the whole one (default) or the "
                                      "field army alone, the heroes' without the towns' garrisons")
            command.add_argument("--day-lines", action="store_true",
                                 help="the battle record with both players' whole armies at the start of every day; "
                                      "the log keeps each week's (needs an engine that can record every day)")
            command.add_argument("--defeat-penalty", type=float,
                                 help="self-play: each of the first four battles a trained seat's hero starts "
                                      "against a neutral stack and loses costs this much (heroes.defeats)")
            command.add_argument("--defeat-limit", type=int,
                                 help="with --defeat-penalty: how many of a game's lost battles cost it (default 4); "
                                      "0: every one")
            command.add_argument("--gathering-bonus", type=float,
                                 help="self-play: each neutral resource pile and treasure chest a trained seat's "
                                      "heroes visit, and each mine they take from no one or the opponent, pays this "
                                      "much, a mine twice as much, at the seat's first decision of a later day "
                                      "(heroes.gathering)")
            command.add_argument("--gathering-limit", type=int,
                                 help="with --gathering-bonus: how many of a game's pickups pay (default 30); "
                                      "0: every one")
            command.add_argument("--growth-bonus", type=float,
                                 help="self-play: each trained seat is paid the change of this times ln(1 + its own "
                                      "whole army / --growth-scale) from each day to the next, at its first decision "
                                      "of the later day (heroes.growth; needs an engine that can record every day)")
            command.add_argument("--growth-scale", type=float,
                                 help="with --growth-bonus: the army in the potential's denominator (default 1000)")
            command.add_argument("--economy-bonus",
                                 help="self-play: two weights, income and growth, comma separated; each trained seat "
                                      "is paid the change of w_income x ln(1 + its daily income in gold / s_income) + "
                                      "w_growth x ln(1 + the weekly growth value of its dwellings / s_growth) from "
                                      "each day to the next (heroes.economy; needs an engine that records the "
                                      "economy every day)")
            command.add_argument("--economy-scales",
                                 help="with --economy-bonus: s_income,s_growth (default 1000,1000)")
            command.add_argument("--standing-bonus", type=float,
                                 help="self-play: each trained seat is paid the change of this weight x its share of the "
                                      "two whole armies from each day to the next, settled at 1 for a winner and 0 for a "
                                      "loser; a day-limit draw keeps its last share (heroes.standing; needs an engine "
                                      "that can record every day)")
            command.add_argument("--stack-sizes", action="store_true",
                                 help="show the policy each visible neutral stack's size band, as its hover text "
                                      "names it (needs an engine that can; start from a checkpoint whose band "
                                      "inputs are zero, tools/experiments/stack_size_parent.py)")
            command.add_argument("--threat-levels", action="store_true",
                                 help="show the policy each visible neutral stack's threat level against the seat's "
                                      "strongest hero, as VCMI's popup names it (needs an engine that can; start "
                                      "from a checkpoint whose threat inputs are zero, "
                                      "tools/experiments/threat_parent.py)")
        command.add_argument("--backend", choices=("mlx", "torch"), help="PPO backend (default mlx)")
        command.add_argument("--state", type=_path, help="folder for checkpoints and the log")
        command.add_argument("--legacy", type=_path, help="folder of the previous pipeline, imported once")
        command.add_argument("--vcmi", type=_path, help="path of the patched vcmiclient")
        command.add_argument("--game-data", type=_path, help="folder holding the original game's Data")
        command.add_argument("--game-map", type=_path, help="map both seats play")
    arguments = parser.parse_args(argv)
    if getattr(arguments, "mirror_blue", False) and getattr(arguments, "seat_relative", False):
        parser.error("choose --mirror-blue or --seat-relative, not both")
    try:
        config = _config(arguments)
    except ValueError:
        parser.error("--windows-per-minibatch, --windows-per-game and --epochs must be at least 1, "
                     "--games-per-minibatch at least 0, --windows-per-game must divide --windows-per-minibatch, "
                     "--learning-rate and --target-kl must be positive, --value-trunk, --gae-lambda and --day-lambda "
                     "from 0 to 1, --day-discount and --win-discount above 0 to 1, "
                     "--momentum from 0 to below 1, the window "
                     "counts do not go with --games-per-minibatch or --target-kl, the daily budgets "
                     "--stack-moves, --windows and --decisions must be at least 1, --parity-bonus takes a "
                     "positive weight with one positive army in --parity-scales for each bonus day (three, or those "
                     "of --parity-days, which are ascending), --parity-weights in its place one weight of zero or "
                     "more for each bonus day, and --defeat-penalty a positive weight, in self-play, "
                     "with --defeat-limit from 0, and --gathering-bonus a positive weight, in self-play, with "
                     "--gathering-limit from 0, --kl-band takes LOW,HIGH with 0 < LOW < HIGH, --kl-factor a "
                     "number above 1, with --kl-band, and --step-kl-stop and --adam-update-limit positive numbers, "
                     "with the MLX update by whole games")
    if arguments.command == "train" and arguments.games < 1:
        parser.error("games must be positive")
    if config.workers < 1 or (config.games_per_update is not None and config.games_per_update < 1):
        parser.error("--workers and --games-per-update must be at least 1")
    if config.limits.max_days < 1:
        parser.error("--max-days must be at least 1")
    try:
        if arguments.command == "check":
            _check(config)
        else:
            from .train import train
            train(config, arguments.games, fresh=arguments.fresh, seed=arguments.seed)
    except FileNotFoundError as error:
        raise SystemExit(str(error))  # a missing runtime path needs no traceback


if __name__ == "__main__":
    main()
