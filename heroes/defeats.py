"""A penalty for neutral battles lost, as an optional training reward.

A seat's ``heroes.mechanics.tally`` lists the battles its heroes started against neutral stacks, read from the seat's
own visible events: ``neutral_battles``, ``[day, creature id, result]`` each. With a weight above 0, each of the first
``MAX_PENALIZED_DEFEATS`` such battles the seat lost costs ``weight``. The penalty goes to the trajectory's first
decision on a later day than the battle, since the battle followed a decision of its own day, or to the last decision
when there is none so late. Without discounting, it then enters the return of the decision that started the battle and
of every decision before it.

The limit keeps a game's penalties near the size of its outcome: a self-play seat that keeps hiring heroes can lose a
hundred neutral battles in a 365-day game, nearly all after day 28. ``limit`` None lifts it: every such battle then
costs ``weight``, on whatever day (journal, 2026-12-03: with credit by game day a penalty reaches the days around its
battle and no longer every decision before it).

Nothing else is read: not the opponent, not town ownership, not the stack's size or strength. The policy is never
shown it. Journal, 2026-11-30, "A penalty for neutral battles lost (implemented, planned)".
"""
from __future__ import annotations

import math

MAX_PENALIZED_DEFEATS = 4  # the first four lost battles of a game: at most 4 x weight


def penalties(days, neutral_battles, weight, limit=MAX_PENALIZED_DEFEATS):
    """``((decision index, -weight), ...)`` for a trajectory whose decisions fall on game ``days``: one for each of
    the first ``limit`` neutral battles lost, or for every one with ``limit`` None."""
    if not weight or not days:
        return ()
    if not (math.isfinite(weight) and weight > 0):
        raise ValueError("The defeat penalty needs a positive, finite weight")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("The defeat penalty's limit is a number of battles, at least 1, or None")
    found = []
    for day, _, result in neutral_battles or ():
        if result != "lost":
            continue
        if len(found) == limit:
            break
        index = next((position for position, decision_day in enumerate(days) if decision_day > day), len(days) - 1)
        found.append((index, -weight))
    return tuple(found)
