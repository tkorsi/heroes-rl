"""A bonus for the growth of a seat's whole army, paid on the day it happens, as an optional training reward.

With the engine's line at the start of every day (``Engine.day_lines``), a trained seat's whole army is known on each
day of its game (``heroes.parity.read``: every hero's total strength and every town's own garrison, by VCMI's AI
values). ``bonuses`` pays the change of a potential, ``weight × ln(1 + army / scale)``, between each two days that
have a figure, at the trajectory's first decision on or after the later of the two, or at its last decision when it
has none so late. A day without a figure is skipped: the change is paid from the last day that had one.

What a seat is paid over a game is therefore ``weight × (ln(1 + last / scale) - ln(1 + first / scale))``, its first
and last measured armies: no sequence of days pays more than where it ends. Troops recruited are paid the next
morning; troops lost in a battle cost the next morning; a hero who carries the garrison out changes nothing. The
logarithm pays each doubling of an army alike, small or large, so that the first weeks count as much as the later
ones (journal, 2026-12-04, "A bonus for army growth paid every day").

It reads the seat's own army alone, never the opponent's, and town ownership plays no part in it. Nothing is added
at a game's end: a seat keeps what its last measured day says, and the outcome reward judges the end. The policy is
never shown any of it.
"""
from __future__ import annotations

import math


def potential(army, scale):
    """``ln(1 + army / scale)``, an army below zero counting as none."""
    return math.log1p(max(0.0, army) / scale)


def bonuses(days, measured, weight, scale):
    """``((decision index, bonus), ...)`` for a trajectory whose decisions fall on game ``days``, and a summary of
    what was paid (None without a payment): ``paid`` (the sum), ``count`` (the payments), ``first`` and ``last`` (day
    and army of the first and last measured days), ``most`` and ``least`` (the largest and smallest payment).

    ``measured`` is ``{day: [own army, opponent's]}`` (``heroes.parity.read``); a day whose own figure is None is
    skipped.
    """
    if not weight or not days:
        return (), None
    if not (math.isfinite(weight) and weight > 0):
        raise ValueError("The growth bonus needs a positive, finite weight")
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError("The growth bonus needs a positive, finite scale")
    figures = sorted((day, float(values[0])) for day, values in measured.items()
                     if values and values[0] is not None and math.isfinite(values[0]))
    found = []
    for (_, army), (later, after) in zip(figures, figures[1:]):
        index = next((position for position, decision_day in enumerate(days) if decision_day >= later), len(days) - 1)
        found.append((index, weight * (potential(after, scale) - potential(army, scale))))
    if not found:
        return (), None
    amounts = [bonus for _, bonus in found]
    summary = {"paid": round(sum(amounts), 6), "count": len(found), "first": [figures[0][0], figures[0][1]],
               "last": [figures[-1][0], figures[-1][1]], "most": round(max(amounts), 6), "least": round(min(amounts), 6)}
    return tuple(found), summary
