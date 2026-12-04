"""The daily bonus for army growth: the engine's start-of-day record read into rewards (heroes.growth)."""
import json
import math

import pytest

from heroes import growth, parity
from heroes.learner.ppo import Trajectory


def _day(day, player, own, other=500):
    totals = [{"player": player, "hero_total_strength": own, "garrison_strength": 100},
              {"player": 1 - player, "hero_total_strength": other, "garrison_strength": 0}]
    return {"kind": "day", "player": player, "day": day, "first_player": 0, "totals": totals}


def test_each_day_pays_the_change_of_the_potential_and_the_sum_is_where_the_army_ends(tmp_path):
    (tmp_path / "engine").mkdir()
    armies = {1: 1180, 2: 1900, 3: 400, 5: 2900, 6: 2900}  # day 4 has no line; the whole army adds the garrison's 100
    lines = [_day(day, 0, army - 100) for day, army in armies.items()] + [_day(9, 1, 7)]
    (tmp_path / "engine" / "battles-p0.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    measured = parity.read(tmp_path, 0, None)
    assert {day: values[0] for day, values in measured.items()} == armies
    days = (1, 1, 2, 3, 3, 5, 5, 6)  # the seat's decisions: none on day 4
    found, summary = growth.bonuses(days, measured, 0.2, 1000)
    # Paid at the first decision on or after the later day of each pair: days 2, 3, 5 (from day 3) and 6.
    assert [index for index, _ in found] == [2, 3, 5, 7]
    expected = [0.2 * (math.log1p(after / 1000) - math.log1p(before / 1000))
                for before, after in ((1180, 1900), (1900, 400), (400, 2900), (2900, 2900))]
    assert [bonus for _, bonus in found] == pytest.approx(expected)
    assert found[1][1] < 0 and found[3][1] == 0  # an army lost costs; an unchanged one pays nothing
    assert summary == {"paid": pytest.approx(0.2 * (math.log1p(2.9) - math.log1p(1.18)), abs=1e-6), "count": 4,
                       "first": [1, 1180.0], "last": [6, 2900.0], "most": pytest.approx(max(expected), abs=1e-6),
                       "least": pytest.approx(min(expected), abs=1e-6)}
    # A day after the trajectory's last decision pays at the last decision; a day without a figure is skipped.
    late, _ = growth.bonuses((1, 2), measured, 0.2, 1000)
    assert [index for index, _ in late] == [1, 1, 1, 1]
    skipped, summary = growth.bonuses(days, {1: [1000, 9], 2: [None, 9], 3: [3000, 9]}, 0.1, 1000)
    assert skipped == ((3, pytest.approx(0.1 * (math.log(4) - math.log(2)))),) and summary["count"] == 1
    # Fewer than two measured days, no weight or no decision: nothing, and no summary.
    assert growth.bonuses(days, {1: [1000, 9]}, 0.2, 1000) == ((), None)
    assert growth.bonuses(days, measured, 0, 1000) == ((), None) and growth.bonuses((), measured, 0.2, 1000) == ((), None)
    for weight, scale in ((-0.1, 1000), (math.inf, 1000), (0.2, 0), (0.2, -5), (0.2, math.nan)):
        with pytest.raises(ValueError, match="growth bonus"):
            growth.bonuses(days, measured, weight, scale)
    assert growth.potential(-50, 1000) == 0 and growth.potential(1000, 1000) == pytest.approx(math.log(2))


def test_growth_payments_reach_the_step_rewards_beside_the_other_extras_and_bad_ones_are_refused():
    trajectory = Trajectory(decisions=(0, 1, 2), log_probs=(0.0, 0.0, 0.0), values=(0.0, 0.0, 0.0), reward=-1,
                            bootstrap=0.0, days=(1, 2, 3))
    trajectory.bonuses = ((1, 0.25),)
    trajectory.penalties = ((2, -0.5),)
    trajectory.growth = ((1, 0.125), (2, -0.0625))
    assert trajectory.step_rewards() == [0.0, 0.375, -1.5625]
    trajectory.growth = ((3, 0.1),)
    with pytest.raises(ValueError, match="at a decision"):
        trajectory.step_rewards()
    with pytest.raises(ValueError, match="at a decision"):
        Trajectory(decisions=(0,), log_probs=(0.0,), values=(0.0,), reward=1, bootstrap=0.0,
                   growth=((0, math.nan),))


def test_the_training_readout_reports_the_growth_paid_per_seat():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))
    import training_readout
    games = [{"status": "truncated", "start": "nk-a", "day": 366, "parity_bonuses": {"red": 0.1, "blue": 0.2},
              "growth": {"red": {"paid": 0.3}, "blue": {"paid": -0.1}}},
             {"status": "completed", "start": "nk-b", "day": 40, "parity_bonuses": {"red": 0.0, "blue": 0.0},
              "growth": {"red": {"paid": 0.2}, "blue": None}},
             {"status": "completed", "start": "other", "day": 40, "growth": {"red": {"paid": 9.0}}}]
    row = training_readout.round_metrics(games, None, "nk-")
    assert row["growth"] == pytest.approx(0.4 / 3)  # the seats of the generated starts that were paid
    assert training_readout.round_metrics(games[:0], None, "nk-")["growth"] is None
