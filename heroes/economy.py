"""A bonus for the growth of a seat's economy, paid on the day it happens, as an optional training reward.

With the runtime ``claude-nk-econ-v1`` and later, the engine's start-of-day line carries both players' economy
(``engine/ExplorerRL/BattleRecord.cpp``, ``playerEconomy``): the stock of the seven resources, the daily income of
everything the player owns (towns, mines and other ownable objects, before an AI player's bonus), the weekly growth
of its towns' built dwellings valued by the best creature each offers (growth times VCMI's AI value), and its
number of buildings. ``read`` turns a seat's own entries into figures; ``bonuses`` pays a trained seat the change of
a potential between each two days that have a figure,

    ``weights[0] × ln(1 + income / scales[0]) + weights[1] × ln(1 + growth / scales[1])``,

at the trajectory's first decision on or after the later of the two, or at its last decision when it has none so
late. ``income`` is the daily income valued in gold (``PRICES``), ``growth`` the weekly growth value. A day without a
figure is skipped.

As with ``heroes.growth``, what a seat is paid over a game is the potential of its last measured day minus that of
its first. A mine taken pays once, and costs as much when it is lost; a dwelling pays once it stands; a town taken
pays its income and its dwellings, and a town lost costs them. Resources picked up, held or spent pay nothing: the
bonus reads the economy's rates, not its stock, so it cannot be earned by trading or by hoarding (journal,
2026-12-04, "The policy hoards its gold"). It reads the seat's own economy alone and adds nothing at a game's end.
The policy is never shown any of it.
"""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path

# Gold per unit of each resource, in the engine's order: wood, mercury, ore, sulfur, crystal, gems, gold. A sawmill
# (2 wood a day) is then worth half a gold mine (1,000 gold a day), and a mine of a rare resource (1 a day) as much.
PRICES = (250, 500, 250, 500, 500, 500, 1)
GOLD = 6
# The days whose start the game log keeps a seat's economy for (``marks``).
MARKS = (1, 7, 14, 28, 56, 112, 224, 364)


def income_value(income):
    """A daily income, seven amounts in the engine's order, valued in gold by ``PRICES``."""
    return float(sum(price * amount for price, amount in zip(PRICES, income)))


def _figures(entry):
    """``{"income", "growth", "gold", "buildings"}`` from an engine entry, None when it lacks any of them."""
    try:
        income, resources = entry["income"], entry["resources"]
        if len(income) != len(PRICES) or len(resources) != len(PRICES):
            return None
        figures = {"income": income_value(income), "growth": float(entry["growth_value"]),
                   "gold": int(resources[GOLD]), "buildings": int(entry["buildings"])}
    except (TypeError, KeyError, ValueError):
        return None
    return figures if math.isfinite(figures["income"]) and math.isfinite(figures["growth"]) else None


def read(directory, player):
    """``{day: figures}`` of ``player``'s own economy in its battle record in a game folder; empty without the record
    or with an engine that writes no economy. ``figures`` is ``{"income": daily income valued in gold, "growth":
    weekly growth value, "gold": gold held, "buildings": buildings}``, or None for a day whose line has no usable
    entry (the engine could not measure it)."""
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
        if "economy" not in line and "economy_failure" not in line:
            continue  # an engine without the economy, or a day it could not measure at all
        entry = next((item for item in line.get("economy") or () if item.get("player") == player), None)
        found.setdefault(line["day"], None if entry is None else _figures(entry))
    return found


def check(weights, scales):
    """Refuse weights other than two finite ones of zero or more, not both zero, and scales other than two positive
    finite ones."""
    if len(weights) != 2 or any(not (math.isfinite(weight) and weight >= 0) for weight in weights) or not any(weights):
        raise ValueError("The economy bonus needs two weights of zero or more, for income and growth, not both zero")
    if len(scales) != 2 or any(not (math.isfinite(scale) and scale > 0) for scale in scales):
        raise ValueError("The economy bonus needs two positive, finite scales, for income and growth")


def potential(figures, weights, scales):
    """The potential of a day's figures; an income or growth below zero counts as none."""
    return (weights[0] * math.log1p(max(0.0, figures["income"]) / scales[0])
            + weights[1] * math.log1p(max(0.0, figures["growth"]) / scales[1]))


def bonuses(days, measured, weights, scales):
    """``((decision index, bonus), ...)`` for a trajectory whose decisions fall on game ``days`` (in order), and a
    summary of what was paid (None without a payment): ``paid`` (the sum), ``count`` (the payments), ``first`` and
    ``last`` (day, income and growth of the first and last measured days), ``most`` and ``least`` (the largest and
    smallest payment).

    ``measured`` is ``{day: figures}`` (``read``); a day whose figures are None is skipped.
    """
    if not days or not any(weights):
        return (), None
    check(weights, scales)
    figures = sorted((day, entry) for day, entry in measured.items() if entry is not None)
    found = []
    for (_, before), (later, after) in zip(figures, figures[1:]):
        index = min(bisect.bisect_left(days, later), len(days) - 1)
        found.append((index, potential(after, weights, scales) - potential(before, weights, scales)))
    if not found:
        return (), None
    amounts = [bonus for _, bonus in found]
    (first_day, first), (last_day, last) = figures[0], figures[-1]
    summary = {"paid": round(sum(amounts), 6), "count": len(found),
               "first": [first_day, first["income"], first["growth"]], "last": [last_day, last["income"], last["growth"]],
               "most": round(max(amounts), 6), "least": round(min(amounts), 6)}
    return tuple(found), summary


def marks(measured, days=MARKS):
    """``{day: [income, growth, gold, buildings]}`` on the marked ``days`` that have figures, for the game log."""
    return {day: [measured[day]["income"], measured[day]["growth"], measured[day]["gold"], measured[day]["buildings"]]
            for day in days if measured.get(day) is not None}
