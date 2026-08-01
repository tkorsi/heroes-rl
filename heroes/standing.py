"""A zero-sum standing between the two seats, paid as it changes and settled at the game's end, as an optional reward.

With the engine's line at the start of every day (``Engine.day_lines``), both players' whole armies are known on each
day of a game (``heroes.parity.read``: every hero's total strength and every town's own garrison, by VCMI's AI values,
read through the fog of war). A seat's standing on a day is its share of the two armies together, ``own / (own +
opponent's)``, a half when neither has any. ``bonuses`` pays the change of ``weight × standing`` between each two days
that have both figures, at the trajectory's first decision on or after the later of the two, or at its last decision
when it has none so late. A game that ends with a winner settles the standing at 1 for the winner and 0 for the loser
at the seat's last decision. A game stopped at the day limit keeps its last measured standing: that is its
adjudication. A technical cutoff adds nothing at the end; its bootstrap value stands in for the rest of the game.

What a seat is paid over a game is therefore ``weight × (end - first)``: a win ``weight × (1 - first)``, a loss
``-weight × first`` and a draw at the day limit ``weight × (last share - first)``. The two seats' standings always sum
to one, so the two seats of a game are paid opposite amounts: self-play then rewards outgrowing and outfighting the
other seat, and a draw is no longer the same -1 for both whatever they did. A loss is never worth more than a draw,
nor a draw more than a win. Hoarded gold counts for nothing until it is recruited (journal, 2026-12-12, "big1").

The policy is never shown any of it: the opponent's army is read only to compute the reward after the game.
"""
from __future__ import annotations

import bisect
import math

OUTCOMES = ("win", "loss", None)


def share(own, opponent):
    """``own / (own + opponent)``, a figure below zero counting as none, and a half when both are none."""
    own, opponent = max(0.0, float(own)), max(0.0, float(opponent))
    total = own + opponent
    return 0.5 if total <= 0 else own / total


def bonuses(days, measured, weight, outcome=None):
    """``((decision index, bonus), ...)`` for a trajectory whose decisions fall on game ``days``, and a summary of
    what was paid (None without a payment): ``paid`` (the sum), ``count`` (the payments), ``first`` and ``last`` (day
    and standing of the first and last measured days), ``end`` (the standing the game settled at) and ``outcome``.

    ``measured`` is ``{day: [own army, opponent's]}`` (``heroes.parity.read``); a day without both figures is
    skipped. ``outcome`` is "win" or "loss" for a game that ended with a winner, else None (the day limit or a
    technical cutoff: the last measured standing stands).
    """
    if not weight or not days:
        return (), None
    if not (math.isfinite(weight) and weight > 0):
        raise ValueError("The standing bonus needs a positive, finite weight")
    if outcome not in OUTCOMES:
        raise ValueError(f"A standing settles one of {OUTCOMES}")
    figures = sorted((day, share(values[0], values[1])) for day, values in measured.items()
                     if values and len(values) == 2 and all(value is not None and math.isfinite(value)
                                                            for value in values))
    if not figures:
        return (), None
    found = []
    for (_, before), (later, after) in zip(figures, figures[1:]):
        index = min(bisect.bisect_left(days, later), len(days) - 1)  # a trajectory's days never go back
        found.append((index, weight * (after - before)))
    end = figures[-1][1]
    if outcome is not None:
        end = 1.0 if outcome == "win" else 0.0
        found.append((len(days) - 1, weight * (end - figures[-1][1])))
    if not found:
        return (), None
    summary = {"paid": round(sum(bonus for _, bonus in found), 6), "count": len(found),
               "first": [figures[0][0], round(figures[0][1], 6)], "last": [figures[-1][0], round(figures[-1][1], 6)],
               "end": round(end, 6), "outcome": outcome}
    return tuple(found), summary
