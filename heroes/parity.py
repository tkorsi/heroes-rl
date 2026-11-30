"""Early army parity in training: the engine's start-of-day army record, as telemetry and as an optional bonus.

With the engine's battle record on (``Config.battle_record``, ``Engine.battle_record``), each policy seat writes a
"day" line at the start of days 7, 14 and 28 to ``engine/battles-p<player>.jsonl`` in its game's folder. The line
holds both players' whole armies (every hero's total strength and every town's own garrison, by VCMI's AI values) at
the first turn start of that day (the ExplorerRL plugin's BattleRecord.cpp). ``read`` gives one seat's measurements of
a game. ``bonuses`` turns them into rewards for that seat's trajectory (journal, 2026-11-30, "Early army parity: a
controlled shaping experiment (planned)"): at its first decision on or after each measured day, ``weight × min(1, own
/ scale)``, ``scale`` being that day's reference army. The bonus reads the seat's own army alone, never the
opponent's, and town ownership plays no part in it. The policy is never shown any of it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

DAYS = (7, 14, 28)  # the days whose start the engine measures


def whole(totals):
    """A player's whole army in a day line's totals: its heroes' total strengths and its towns' own garrisons."""
    if not totals or totals.get("hero_total_strength") is None or totals.get("garrison_strength") is None:
        return None
    return totals["hero_total_strength"] + totals["garrison_strength"]


def read(directory, player):
    """``{day: [own whole army, opponent's]}`` from ``player``'s battle record in a game folder, a figure the engine
    could not give being None; empty without the record."""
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
        if line.get("kind") != "day" or line.get("day") not in DAYS or line.get("player") != player:
            continue
        totals = {item.get("player"): item for item in line.get("totals") or ()}
        found.setdefault(line["day"], [whole(totals.get(player)), whole(totals.get(1 - player))])
    return found


def bonuses(days, measured, weight, scales):
    """``((decision index, bonus), ...)`` for a trajectory whose decisions fall on game ``days``.

    Each measured day's bonus, ``weight × min(1, own / scale)``, goes to the trajectory's first decision on or after
    that day, or to its last decision when it has none so late. A day without a measurement or a figure gives none.
    """
    if not weight or not days:
        return ()
    if len(scales) != len(DAYS) or any(not (math.isfinite(scale) and scale > 0) for scale in scales):
        raise ValueError(f"The parity bonus needs a positive reference army for each of days {DAYS}")
    found = []
    for day, scale in zip(DAYS, scales):
        own = (measured.get(day) or (None,))[0]
        if own is None:
            continue
        index = next((position for position, decision_day in enumerate(days) if decision_day >= day), len(days) - 1)
        found.append((index, weight * min(1.0, max(0.0, own) / scale)))
    return tuple(found)
