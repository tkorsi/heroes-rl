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


def test_bonuses_reach_the_step_rewards_and_bad_ones_are_refused():
    trajectory = Trajectory(decisions=(1, 2, 3), log_probs=(0.0,) * 3, values=(0.0,) * 3, reward=-1, bootstrap=0.0,
                            bonuses=((0, 0.1), (2, 0.05)))
    assert trajectory.step_rewards() == [0.1, 0.0, -1 + 0.05]
    with pytest.raises(ValueError, match="bonus"):
        Trajectory(decisions=(1,), log_probs=(0.0,), values=(0.0,), reward=1, bootstrap=0.0, bonuses=((1, 0.1),))
    trajectory.bonuses = ((0, math.nan),)  # set after construction, as heroes.actor.play does
    with pytest.raises(ValueError, match="bonus"):
        trajectory.step_rewards()
