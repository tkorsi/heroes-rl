"""A bonus for what a seat's heroes gather on the adventure map, as an optional training reward.

A seat's ``heroes.mechanics.tally`` lists its ``pickups``, ``[day, object kind, owner]`` each: the neutral resource
piles and treasure chests its heroes visited, and the mines they visited while no one or the opponent owned them. A
visit that a battle credited to it was lost after is not listed. With a weight above 0, each of the first ``limit``
pickups of a game pays ``weight``, a mine ``MINE_FACTOR`` times as much. As with ``heroes.defeats``, a payment goes to
the trajectory's first decision on a later day than the pickup, since the pickup followed a decision of its own day,
or to the last decision when there is none so late. Without discounting it then enters the return of the decision
that went there and of every decision before it.

Why (journal, 2026-12-05, "The policy's heroes barely move"): most starts give a seat 5 wood and 5 ore, too little
for most first dwellings, and piles of both lie a few tiles from the town. In self-play a seat picks up about four of
a map's thirty piles in a year and takes a mine by day 7 in about one game of a hundred. On the benchmark its heroes
do not step at all on most of the first seven days, and Nullkiller holds a sawmill and an ore pit by day 7 in nearly
every game. Nothing else is read: not what a pile held, not the opponent, not the day. The policy is never shown it.
"""
from __future__ import annotations

from bisect import bisect_right
import math

from .mechanics import MINE

MAX_PAID_PICKUPS = 30  # the first thirty pickups of a game: at most 30 x weight for piles and chests
MINE_FACTOR = 2.0  # a mine's first week yields about what two piles hold


def bonuses(days, pickups, weight, limit=MAX_PAID_PICKUPS):
    """``((decision index, payment), ...)`` for a trajectory whose decisions fall on game ``days``: one for each of
    the first ``limit`` pickups, or for every one with ``limit`` None."""
    if not weight or not days:
        return ()
    if not (math.isfinite(weight) and weight > 0):
        raise ValueError("The gathering bonus needs a positive, finite weight")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("The gathering bonus's limit is a number of pickups, at least 1, or None")
    found = []
    for day, kind, _ in pickups or ():
        if len(found) == limit:
            break
        # The first decision on a later day; days never go back (heroes.learner.ppo.Trajectory).
        index = min(bisect_right(days, day), len(days) - 1)
        found.append((index, weight * (MINE_FACTOR if kind == MINE else 1.0)))
    return tuple(found)
