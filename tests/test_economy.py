"""The daily bonus for the economy's growth: the engine's start-of-day economy read into rewards (heroes.economy)."""
import json
import math

import pytest

from heroes import economy
from heroes.learner.ppo import Trajectory


def _line(day, player, income_gold, growth, wood=0, gold=5000, buildings=3):
    """A day line of ``player``'s record with both players' economy, the other player's far larger."""
    entries = [{"player": player, "resources": [5, 0, 5, 0, 0, 0, gold], "income": [wood, 0, 0, 0, 0, 0, income_gold],
                "growth_value": growth, "buildings": buildings},
               {"player": 1 - player, "resources": [0] * 7, "income": [0] * 6 + [9999], "growth_value": 9999,
                "buildings": 9}]
    return {"kind": "day", "player": player, "day": day, "first_player": 0, "totals": [], "economy": entries}


def _phi(income, growth):
    return 0.2 * math.log1p(income / 1000) + 0.1 * math.log1p(growth / 1000)


def test_the_seat_s_own_economy_is_read_and_each_day_pays_the_change_of_the_potential(tmp_path):
    (tmp_path / "engine").mkdir()
    lines = [_line(1, 0, 500, 0), _line(2, 0, 1000, 0, wood=2), _line(3, 0, 1000, 1120),
             {"kind": "day", "player": 0, "day": 4, "totals": []},  # an engine without the economy: skipped
             {"kind": "day", "player": 0, "day": 5, "totals": [], "economy_failure": "no state"},  # not measured
             _line(6, 0, 500, 1120), _line(9, 1, 7, 7)]  # day 9 is the other seat's line
    text = "".join(json.dumps(line) + "\n" for line in lines) + '{"kind": "day", "pla'  # a last line cut off
    (tmp_path / "engine" / "battles-p0.jsonl").write_text(text)
    measured = economy.read(tmp_path, 0)
    assert sorted(measured) == [1, 2, 3, 5, 6] and measured[5] is None
    assert measured[2] == {"income": 1500.0, "growth": 0.0, "gold": 5000, "buildings": 3}  # 2 wood a day: 500 gold
    weights, scales = (0.2, 0.1), (1000.0, 1000.0)
    days = (1, 1, 2, 3, 3, 4, 6, 6)  # the seat's decisions: none on day 5
    found, summary = economy.bonuses(days, measured, weights, scales)
    expected = [_phi(1500, 0) - _phi(500, 0), _phi(1000, 1120) - _phi(1500, 0), _phi(500, 1120) - _phi(1000, 1120)]
    # Paid at the first decision on or after the later day of each pair: days 2, 3 and 6 (from day 3, as day 5 has
    # no figure).
    assert [index for index, _ in found] == [2, 3, 6]
    assert [bonus for _, bonus in found] == pytest.approx(expected)
    assert found[2][1] < 0  # income lost costs
    assert summary == {"paid": pytest.approx(_phi(500, 1120) - _phi(500, 0), abs=1e-6), "count": 3,
                       "first": [1, 500.0, 0.0], "last": [6, 500.0, 1120.0],
                       "most": pytest.approx(max(expected), abs=1e-6), "least": pytest.approx(min(expected), abs=1e-6)}
    # A day after the trajectory's last decision pays at its last decision.
    late, _ = economy.bonuses((1, 2), measured, weights, scales)
    assert [index for index, _ in late] == [1, 1, 1]
    # The marks for the log: the marked days that have figures.
    assert economy.marks(measured, days=(1, 5, 6, 7)) == {1: [500.0, 0.0, 5000, 3], 6: [500.0, 1120.0, 5000, 3]}
    # No weight, no decision, or fewer than two measured days: nothing, and no summary.
    assert economy.bonuses(days, measured, (0, 0), scales) == ((), None)
    assert economy.bonuses((), measured, weights, scales) == ((), None)
    assert economy.bonuses(days, {1: measured[1]}, weights, scales) == ((), None)
    for bad_weights, bad_scales in (((-0.1, 0.1), scales), ((math.inf, 0), scales), ((0.1,), scales),
                                    (weights, (1000.0, 0.0)), (weights, (1000.0,)), (weights, (math.nan, 1.0))):
        with pytest.raises(ValueError, match="economy bonus"):
            economy.bonuses(days, measured, bad_weights, bad_scales)
    assert economy.read(tmp_path / "missing", 0) == {}
    assert economy.income_value([2, 1, 2, 1, 1, 1, 1000]) == 1000 + 250 * 4 + 500 * 4


def test_economy_payments_reach_the_step_rewards_beside_the_other_extras_and_bad_ones_are_refused():
    trajectory = Trajectory(decisions=(0, 1, 2), log_probs=(0.0, 0.0, 0.0), values=(0.0, 0.0, 0.0), reward=1,
                            bootstrap=0.0, days=(1, 2, 3))
    trajectory.growth = ((1, 0.125),)
    trajectory.economy = ((1, 0.25), (2, -0.5))
    assert trajectory.step_rewards() == [0.0, 0.375, 0.5]
    trajectory.economy = ((3, 0.1),)
    with pytest.raises(ValueError, match="at a decision"):
        trajectory.step_rewards()
    with pytest.raises(ValueError, match="at a decision"):
        Trajectory(decisions=(0,), log_probs=(0.0,), values=(0.0,), reward=1, bootstrap=0.0,
                   economy=((0, math.inf),))


def test_the_training_readout_reports_the_economy():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))
    import training_readout
    games = [{"status": "truncated", "start": "nk-a", "day": 366, "parity_bonuses": {"red": 0.1, "blue": 0.2},
              "economy": {"red": {"paid": 0.3}, "blue": {"paid": 0.1}},
              "economy_marks": {"red": {"28": [2000.0, 1500.0, 900, 5], "112": [3000.0, 2500.0, 40000, 9]},
                                "blue": {"28": [1000.0, 500.0, 100, 3]}}},
             {"status": "completed", "start": "other", "day": 40, "economy_marks": {"red": {"28": [9e9, 9e9, 9, 9]}}}]
    row = training_readout.round_metrics(games, None, "nk-")
    assert (row["economy"], row["income28"], row["growth28"], row["gold112"]) == (
        pytest.approx(0.2), 1500.0, 1000.0, 40000)
    assert training_readout.round_metrics(games[1:], None, "nk-")["income28"] is None
