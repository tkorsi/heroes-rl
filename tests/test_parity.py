"""The early army-parity bonus: the engine's start-of-day record read into rewards (heroes.parity)."""
import json
import math

import pytest

from heroes import parity
from heroes.learner.ppo import Trajectory


def _day(day, player, own, other):
    totals = [{"player": player, "hero_total_strength": own, "garrison_strength": 0},
              {"player": 1 - player, "hero_total_strength": other, "garrison_strength": 0}]
    return {"kind": "day", "player": player, "day": day, "first_player": 0, "totals": totals}


def test_the_record_is_read_per_seat_and_turned_into_bonuses(tmp_path):
    (tmp_path / "engine").mkdir()
    lines = [{"kind": "start", "ordinal": 1}, _day(7, 1, 2200, 4400), _day(14, 1, 6000, 5000), _day(7, 1, 1, 1),
             _day(9, 1, 5, 5), _day(28, 0, 1, 1), {"kind": "day", "player": 1, "day": 28, "failure": "boom"}]
    (tmp_path / "engine" / "battles-p1.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines)
                                                          + '{"kind": "day", "da')  # cut off when the engine stopped
    measured = parity.read(tmp_path, 1)
    # A day's first line counts; other days, the other seat's lines and the cut-off line do not; a failure has no figure.
    assert measured == {7: [2200, 4400], 14: [6000, 5000], 28: [None, None]}
    assert parity.read(tmp_path, 0) == {} and parity.read(tmp_path / "nothing", 1) == {}
    days = (1, 3, 7, 7, 12, 14, 20)
    found = parity.bonuses(days, measured, 0.2, (4400, 5000, 15500))
    assert [index for index, _ in found] == [2, 5]  # the first decision on or after each day; none for day 28
    assert [bonus for _, bonus in found] == [pytest.approx(0.1), pytest.approx(0.2)]  # capped at the weight
    assert parity.bonuses((1, 2, 3), {7: [4400, 0]}, 0.2, (4400, 5000, 15500)) == ((2, 0.2),)  # no decision so late
    assert parity.bonuses(days, measured, 0, (1, 1, 1)) == () and parity.bonuses((), measured, 0.2, (1, 1, 1)) == ()
    with pytest.raises(ValueError, match="reference army"):
        parity.bonuses(days, measured, 0.2, (1, 2))


def test_bonus_days_can_be_named_and_a_winner_is_paid_the_days_its_game_did_not_reach(tmp_path):
    (tmp_path / "engine").mkdir()
    lines = [_day(day, 0, 1000 * day, 500 * day) for day in range(1, 11)] + [_day(4, 1, 9, 9)]
    (tmp_path / "engine" / "battles-p0.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert parity.read(tmp_path, 0) == {7: [7000, 3500]}  # the engine's three days unless others are asked for
    assert parity.read(tmp_path, 0, (3, 9, 30)) == {3: [3000, 1500], 9: [9000, 4500]}
    measured = parity.read(tmp_path, 0, None)
    assert sorted(measured) == list(range(1, 11)) and measured[4] == [4000, 2000]
    days = (1, 2, 4, 4, 9, 10)  # the seat's decisions; its game ended on day 10
    found = parity.bonuses(days, measured, 0.2, (6000, 9000, 50000), (3, 9, 30))
    assert found == ((2, pytest.approx(0.1)), (4, pytest.approx(0.2)))  # day 30 was not reached: nothing
    won = parity.bonuses(days, measured, 0.2, (6000, 9000, 50000), (3, 9, 30), complete_after=10)
    assert won == (*found, (5, 0.2))  # the winner's last decision gets day 30's whole weight
    # With credit by game day, the unreached day counts as the update would have counted it from the last day.
    decayed = parity.bonuses(days, measured, 0.2, (6000, 9000, 50000), (3, 9, 30), complete_after=10, decay=0.9)
    assert decayed[:2] == found and decayed[2] == (5, pytest.approx(0.2 * 0.9 ** 20))
    assert parity.bonuses(days, measured, 0.2, (6000, 9000, 50000), (3, 9, 30), decay=0.9) == found  # not a winner
    assert parity.bonuses(days, measured, 0.2, (6000, 9000, 50000), (3, 9, 30), complete_after=10, decay=0.0)[2] == (5, 0.0)
    # A day the game reached pays what was measured, also for a winner; a day without a figure pays nothing.
    assert parity.bonuses(days, {3: [None, 1]}, 0.2, (6000, 9000, 50000), (3, 9, 30), complete_after=10) == ((5, 0.2),)
    with pytest.raises(ValueError, match="reference army"):
        parity.bonuses(days, measured, 0.2, (6000, 9000), (3, 9, 30))


def test_the_field_army_is_the_heroes_alone(tmp_path):
    (tmp_path / "engine").mkdir()
    lines = [{"kind": "day", "player": 0, "day": day, "totals": [
        {"player": 0, "hero_total_strength": own, "garrison_strength": home},
        {"player": 1, "hero_total_strength": 700, "garrison_strength": 300}]}
        for day, own, home in ((7, 1000, 4000), (14, 0, 9000))]
    lines.append({"kind": "day", "player": 0, "day": 28, "totals": [{"player": 0, "hero_total_strength": 50}]})
    (tmp_path / "engine" / "battles-p0.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert parity.read(tmp_path, 0) == {7: [5000, 1000], 14: [9000, 1000], 28: [None, None]}
    # The garrison does not count; a seat whose heroes are gone has a field army of zero, not an unknown one.
    measured = parity.read(tmp_path, 0, measure="field")
    assert measured == {7: [1000, 700], 14: [0, 700], 28: [50, None]}
    found = parity.bonuses((7, 14, 28), measured, 0.2, (2000, 5000, 100))
    assert found == ((0, pytest.approx(0.1)), (1, 0.0), (2, pytest.approx(0.1)))
    assert parity.Plan(measure="field").measure == "field" and parity.Plan().measure == "whole"
    with pytest.raises(ValueError, match="reads one of"):
        parity.Plan(measure="garrison")
    with pytest.raises(KeyError):
        parity.read(tmp_path, 0, measure="garrison")


def test_bonus_days_can_have_weights_of_their_own():
    measured = {7: [2000, 1], 14: [2000, 1], 21: [9000, 1]}
    days = (7, 14, 21, 22)  # the seat's decisions; it won on day 22
    found = parity.bonuses(days, measured, (0.5, 0.0, 0.1, 0.05), (4000, 4000, 4000, 4000), (7, 14, 21, 28))
    assert found == ((0, pytest.approx(0.25)), (2, pytest.approx(0.1)))  # day 14 pays nothing; day 28 was not reached
    won = parity.bonuses(days, measured, (0.5, 0.0, 0.1, 0.05), (4000,) * 4, (7, 14, 21, 28), complete_after=22)
    assert won == (*found, (3, 0.05))  # the winner gets the unreached day's own weight
    assert parity.bonuses(days, measured, (0, 0, 0, 0), (4000,) * 4, (7, 14, 21, 28)) == ()
    for bad in ((0.5, 0.1), (0.5, -0.1, 0.1, 0.1), (0.5, math.inf, 0.1, 0.1)):
        with pytest.raises(ValueError, match="weight of zero or more"):
            parity.bonuses(days, measured, bad, (4000,) * 4, (7, 14, 21, 28))
    plan = parity.Plan(0.5, (1, 2, 3, 4), (7, 14, 21, 28), every_day=True, weights=(0.5, 0.0, 0.1, 0.05))
    assert plan.day_weights() == (0.5, 0.0, 0.1, 0.05) and plan.decay == 1.0
    assert parity.Plan(0.2, (1, 2, 3), complete=True, decay=0.95).decay == 0.95
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="decay"):
            parity.Plan(0.2, (1, 2, 3), decay=bad)
    assert parity.Plan(0.2, (1, 2, 3)).day_weights() == (0.2, 0.2, 0.2)
    for bad in ((0.5, 0.1), (0, 0, 0, 0), (0.5, -1, 0, 0), (0.5, math.nan, 0, 0)):
        with pytest.raises(ValueError, match="Bonus weights"):
            parity.Plan(0.5, (1, 2, 3, 4), (7, 14, 21, 28), every_day=True, weights=bad)
    with pytest.raises(ValueError, match="reference army"):
        parity.Plan(0.0, (1, 2), (7, 14, 28), weights=(0.5, 0.5, 0.5))


def test_a_plan_names_ascending_days_the_engine_measures():
    assert parity.Plan().days == parity.DAYS and not parity.Plan().complete
    plan = parity.Plan(0.2, (1, 2, 3, 4), (7, 14, 28, 56), complete=True, every_day=True)
    assert [day for day in range(1, 60) if plan.kept(day)] == [7, 14, 21, 28, 35, 42, 49, 56]
    assert [day for day in range(1, 60) if parity.Plan(0.2, (1, 2), (3, 14), every_day=True).kept(day)] == [
        3, 7, 14, 21, 28, 35, 42, 49, 56]
    assert [day for day in range(1, 60) if parity.Plan().kept(day)] == [7, 14, 28]
    for bad in (dict(days=()), dict(days=(14, 7)), dict(days=(7, 7)), dict(days=(0, 7)), dict(days=(7.0, 14)),
                dict(days=(7, 56)),  # a day the engine writes only with a line for every day
                dict(weight=0.2, scales=(1, 2), days=(7, 14, 28))):
        with pytest.raises(ValueError):
            parity.Plan(**bad)


def test_bonuses_reach_the_step_rewards_and_bad_ones_are_refused():
    trajectory = Trajectory(decisions=(1, 2, 3), log_probs=(0.0,) * 3, values=(0.0,) * 3, reward=-1, bootstrap=0.0,
                            bonuses=((0, 0.1), (2, 0.05)))
    assert trajectory.step_rewards() == [0.1, 0.0, -1 + 0.05]
    with pytest.raises(ValueError, match="bonus"):
        Trajectory(decisions=(1,), log_probs=(0.0,), values=(0.0,), reward=1, bootstrap=0.0, bonuses=((1, 0.1),))
    trajectory.bonuses = ((0, math.nan),)  # set after construction, as heroes.actor.play does
    with pytest.raises(ValueError, match="bonus"):
        trajectory.step_rewards()
