"""Army parity in training: the engine's start-of-day army record, as telemetry and as an optional bonus.

With the engine's battle record on (``Config.battle_record``, ``Engine.battle_record``), each policy seat writes a
"day" line at the start of days 7, 14 and 28 to ``engine/battles-p<player>.jsonl`` in its game's folder, and with
``Engine.day_lines`` at the start of every day. The line holds both players' whole armies (every hero's total strength
and every town's own garrison, by VCMI's AI values) at the first turn start of that day (the ExplorerRL plugin's
BattleRecord.cpp). ``read`` gives one seat's measurements of a game. ``bonuses`` turns them into rewards for that
seat's trajectory (journal, 2026-11-30, "Early army parity: a controlled shaping experiment (planned)"): at its first
decision on or after each bonus day, ``weight × min(1, own / scale)``, ``scale`` being that day's reference army. The
bonus reads the seat's own army alone, never the opponent's, and town ownership plays no part in it. The policy is
never shown any of it.

A ``Plan`` names the bonus days, which need not be the engine's three (journal, 2026-12-03). With bonus days through
the whole game, a seat that ends the game early by winning would give up the days it did not reach; ``complete``
pays a winner the whole weight of each of them, so that winning is never worth less than holding out. With credit
by game day (``PPOConfig.day_lambda`` below 1) the update counts a reward ``n`` days ahead by ``day_lambda ** n``;
weekly bonuses then count for little a month ahead, and their whole weights in one sum at a game's last decision
would outweigh everything else a batch holds (journal, 2026-12-03, ``plancheck``). ``decay`` therefore makes the
completion count each unreached day as the update would have from the game's last day: its weight times
``decay ** (days ahead)``. Its
``measure`` is what the bonus reads: the "whole" army, or the "field" army alone, the heroes' total strengths
without the towns' garrisons. Troops left at home then earn nothing, and a hero lost with its army costs the bonus.
Its ``weights`` give each bonus day a weight of its own in place of the one ``weight``, so that the early days can
keep theirs while later weeks pay less.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

DAYS = (7, 14, 28)  # the days whose start the engine measures by itself, and the bonus days unless a plan names others
WEEK = 7  # with a line for every day, the log keeps each week's start beside the bonus days


@dataclass(frozen=True)
class Plan:
    """What a game's start-of-day record is used for: the bonus (``weight`` 0: none) and what the log keeps."""
    weight: float = 0.0
    scales: tuple = ()  # one reference army per bonus day
    days: tuple = DAYS  # the bonus days, ascending
    complete: bool = False  # a seat that won is paid the whole weight of every bonus day after the game's last
    every_day: bool = False  # the engine wrote a line every day (Engine.day_lines)
    measure: str = "whole"  # the army the bonus reads: "whole", or "field" for the heroes' alone
    weights: tuple = ()  # one weight per bonus day in place of ``weight``; empty: ``weight`` on every day
    decay: float = 1.0  # a winner's completion counts a bonus day ``n`` days after the game's last by ``decay ** n``

    def __post_init__(self):
        if self.measure not in MEASURES:
            raise ValueError(f"The bonus reads one of {tuple(MEASURES)}")
        if not 0 <= self.decay <= 1:
            raise ValueError("A completion's decay by day is between 0 and 1")
        if self.weights and (len(self.weights) != len(tuple(self.days)) or not any(self.weights) or any(
                not (math.isfinite(weight) and weight >= 0) for weight in self.weights)):
            raise ValueError("Bonus weights are one number of zero or more for each bonus day, not all zero")
        days = tuple(self.days)
        if (not days or any(type(day) is not int or day < 1 for day in days)
                or any(later <= day for day, later in zip(days, days[1:]))):
            raise ValueError("Bonus days are game days in ascending order")
        if not self.every_day and not set(days) <= set(DAYS):
            raise ValueError(f"A bonus day other than {DAYS} needs the engine's line for every day")
        if (self.weight or self.weights) and len(self.scales) != len(days):
            raise ValueError("The parity bonus needs a reference army for each bonus day")

    def day_weights(self):
        """Each bonus day's weight, in the days' order."""
        return tuple(self.weights) if self.weights else (self.weight,) * len(self.days)

    def kept(self, day):
        """Whether the log keeps ``day``'s measurement: a bonus day, one of the engine's three, or a week's start."""
        return day in self.days or day in DAYS or (self.every_day and day % WEEK == 0)


def whole(totals):
    """A player's whole army in a day line's totals: its heroes' total strengths and its towns' own garrisons."""
    if not totals or totals.get("hero_total_strength") is None or totals.get("garrison_strength") is None:
        return None
    return totals["hero_total_strength"] + totals["garrison_strength"]


def field(totals):
    """A player's field army in a day line's totals: its heroes' total strengths, without its towns' garrisons."""
    if not totals or totals.get("hero_total_strength") is None:
        return None
    return totals["hero_total_strength"]


MEASURES = {"whole": whole, "field": field}


def read(directory, player, days=DAYS, measure="whole"):
    """``{day: [own army, opponent's]}`` from ``player``'s battle record in a game folder, a figure the engine could
    not give being None; empty without the record. Only ``days`` are read; None reads every day there is. ``measure``
    names the army: "whole", or "field" for the heroes' alone."""
    army = MEASURES[measure]
    try:
        lines = (Path(directory) / "engine" / f"battles-p{player}.jsonl").read_text().splitlines()
    except OSError:
        return {}
    found = {}
    for text in lines:
        try:
            line = json.loads(text)
        except ValueError:
            continue  # a last line cut off when the engine was stopped
        if line.get("kind") != "day" or line.get("player") != player or type(line.get("day")) is not int:
            continue
        if days is not None and line["day"] not in days:
            continue
        totals = {item.get("player"): item for item in line.get("totals") or ()}
        found.setdefault(line["day"], [army(totals.get(player)), army(totals.get(1 - player))])
    return found


def bonuses(days, measured, weight, scales, bonus_days=DAYS, complete_after=None, decay=1.0):
    """``((decision index, bonus), ...)`` for a trajectory whose decisions fall on game ``days``.

    Each bonus day's bonus, ``weight × min(1, own / scale)``, goes to the trajectory's first decision on or after
    that day, or to its last decision when it has none so late. A day without a measurement or a figure gives none.
    ``weight`` is one number for every bonus day, or one number per bonus day; a day whose weight is 0 pays nothing.
    ``complete_after`` is the last day of a game this seat won, else None: every bonus day after it then pays its
    weight at the seat's last decision, times ``decay`` for each day it lies after that last day (1: the whole
    weight).
    """
    weights = tuple(weight) if isinstance(weight, (tuple, list)) else (weight,) * len(bonus_days)
    if not any(weights) or not days:
        return ()
    if len(weights) != len(bonus_days) or any(not (math.isfinite(item) and item >= 0) for item in weights):
        raise ValueError(f"The parity bonus needs a weight of zero or more for each of days {tuple(bonus_days)}")
    if len(scales) != len(bonus_days) or any(not (math.isfinite(scale) and scale > 0) for scale in scales):
        raise ValueError(f"The parity bonus needs a positive reference army for each of days {tuple(bonus_days)}")
    found = []
    for day, scale, day_weight in zip(bonus_days, scales, weights):
        if not day_weight:
            continue
        if complete_after is not None and day > complete_after:
            found.append((len(days) - 1, float(day_weight) * decay ** (day - complete_after)))
            continue
        own = (measured.get(day) or (None,))[0]
        if own is None:
            continue
        index = next((position for position, decision_day in enumerate(days) if decision_day >= day), len(days) - 1)
        found.append((index, day_weight * min(1.0, max(0.0, own) / scale)))
    return tuple(found)
