"""The zero-sum standing between the seats: both armies of the engine's start-of-day record read into rewards
(heroes.standing)."""
import json
import math

import pytest

from heroes import parity, standing
from heroes.learner.ppo import Trajectory


def _day(day, player, own, other):
    totals = [{"player": player, "hero_total_strength": own, "garrison_strength": 0},
              {"player": 1 - player, "hero_total_strength": other, "garrison_strength": 0}]
    return {"kind": "day", "player": player, "day": day, "first_player": 0, "totals": totals}


def test_the_standing_is_the_share_of_both_armies_and_its_changes_are_paid_where_they_happen(tmp_path):
    (tmp_path / "engine").mkdir()
    armies = {1: (1000, 1000), 2: (3000, 1000), 3: (1000, 3000), 5: (0, 0), 6: (500, 0)}  # day 4 has no line
    lines = [_day(day, 0, *pair) for day, pair in armies.items()]
    (tmp_path / "engine" / "battles-p0.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    measured = parity.read(tmp_path, 0, None)
    days = (1, 1, 2, 3, 3, 5, 5, 6)  # the seat's decisions: none on day 4
    found, summary = standing.bonuses(days, measured, 2.0)
    # Shares 0.5, 0.75, 0.25, 0.5 (no army on either side), 1.0; paid at the first decision of days 2, 3, 5 and 6.
    assert found == ((2, pytest.approx(0.5)), (3, pytest.approx(-1.0)), (5, pytest.approx(0.5)), (7, pytest.approx(1.0)))
    assert summary == {"paid": pytest.approx(1.0), "count": 4, "first": [1, 0.5], "last": [6, 1.0], "end": 1.0,
                       "outcome": None}
    # What a seat is paid over a game is the weight times where its standing ends minus where it began.
    assert sum(bonus for _, bonus in found) == pytest.approx(2.0 * (1.0 - 0.5))


def test_a_winner_settles_at_one_a_loser_at_zero_and_a_draw_keeps_its_last_standing():
    measured = {1: [1000, 1000], 7: [3000, 1000]}  # share 0.75 on day 7
    days = (1, 4, 7, 9)
    won, summary = standing.bonuses(days, measured, 1.0, "win")
    assert won == ((2, pytest.approx(0.25)), (3, pytest.approx(0.25)))  # day 7's change, then the settlement 1 - 0.75
    assert summary["end"] == 1.0 and summary["paid"] == pytest.approx(0.5) and summary["outcome"] == "win"
    lost, summary = standing.bonuses(days, measured, 1.0, "loss")
    assert lost == ((2, pytest.approx(0.25)), (3, pytest.approx(-0.75)))
    assert summary["end"] == 0.0 and summary["paid"] == pytest.approx(-0.5)
    drawn, summary = standing.bonuses(days, measured, 1.0, None)
    assert drawn == ((2, pytest.approx(0.25)),) and summary["end"] == 0.75
    # The opponent's seat is paid the opposite: the two standings sum to one on every day and at the end.
    mirror = {day: [pair[1], pair[0]] for day, pair in measured.items()}
    for outcome, opposite in (("win", "loss"), ("loss", "win"), (None, None)):
        mine, _ = standing.bonuses(days, measured, 1.5, outcome)
        theirs, _ = standing.bonuses(days, mirror, 1.5, opposite)
        assert sum(b for _, b in mine) == pytest.approx(-sum(b for _, b in theirs))
    # So a loss is never worth more than a draw, nor a draw more than a win, from the same start.
    totals = {outcome: sum(b for _, b in standing.bonuses(days, measured, 1.0, outcome)[0])
              for outcome in ("win", "loss", None)}
    assert totals["loss"] <= totals[None] <= totals["win"]


def test_days_without_both_figures_are_skipped_and_bad_settings_are_refused():
    days = (1, 2, 3)
    found, summary = standing.bonuses(days, {1: [100, 100], 2: [None, 50], 3: [300, 100]}, 1.0)
    assert found == ((2, pytest.approx(0.25)),) and summary["count"] == 1
    # A win measured on one day only still settles; a draw so measured pays nothing.
    found, summary = standing.bonuses(days, {1: [100, 100]}, 1.0, "win")
    assert found == ((2, pytest.approx(0.5)),) and summary["first"] == summary["last"] == [1, 0.5]
    assert standing.bonuses(days, {1: [100, 100]}, 1.0) == ((), None)
    assert standing.bonuses(days, {}, 1.0, "win") == ((), None)
    assert standing.bonuses(days, {1: [1, 1]}, 0) == ((), None) and standing.bonuses((), {1: [1, 1]}, 1) == ((), None)
    for weight in (-0.5, math.inf, math.nan):
        with pytest.raises(ValueError, match="standing bonus"):
            standing.bonuses(days, {1: [1, 1]}, weight)
    with pytest.raises(ValueError, match="settles"):
        standing.bonuses(days, {1: [1, 1]}, 1.0, "draw")
    assert standing.share(-5, 10) == 0 and standing.share(0, 0) == 0.5 and standing.share(30, 10) == 0.75


def test_standing_payments_reach_the_step_rewards_beside_the_other_extras():
    trajectory = Trajectory(decisions=(0, 1, 2), log_probs=(0.0, 0.0, 0.0), values=(0.0, 0.0, 0.0), reward=-1,
                            bootstrap=0.0, days=(1, 2, 3))
    trajectory.growth = ((1, 0.125),)
    trajectory.standing = ((1, 0.25), (2, -0.5))
    assert trajectory.step_rewards() == [0.0, 0.375, -1.5]
    trajectory.standing = ((3, 0.1),)
    with pytest.raises(ValueError, match="at a decision"):
        trajectory.step_rewards()
    with pytest.raises(ValueError, match="at a decision"):
        Trajectory(decisions=(0,), log_probs=(0.0,), values=(0.0,), reward=1, bootstrap=0.0,
                   standing=((0, math.inf),))


def test_the_training_readout_reports_the_lead_and_army_at_the_day_limit():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))
    import training_readout
    games = [{"status": "truncated", "reason": "game_day_limit", "start": "nk-a", "day": 366,
              "parity": {"red": {"7": [10, 10], "364": [3000, 1000]}, "blue": {"7": [10, 10], "364": [1000, 3000]}}},
             {"status": "truncated", "reason": "game_day_limit", "start": "nk-b", "day": 366,
              "parity": {"red": {"364": [500, 500]}, "blue": {"364": [500, 500]}}},
             {"status": "completed", "reason": "natural_terminal", "start": "nk-c", "day": 40,
              "parity": {"red": {"35": [1, 99]}, "blue": {"35": [99, 1]}}}]
    row = training_readout.round_metrics(games, None, "nk-")
    assert row["lead"] == pytest.approx((0.25 + 0.25 + 0 + 0) / 4)  # the decided game is left out
    assert row["army_end"] == pytest.approx((3000 + 1000 + 500 + 500) / 4)
    assert training_readout.round_metrics(games[2:], None, "nk-")["lead"] is None
