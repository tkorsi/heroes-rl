"""The bonus for what a seat's heroes gather: the seats' event tallies read into rewards (heroes.gathering)."""
import json
import math

import pytest

from heroes import gathering, mechanics
from heroes.config import Config
from heroes.game import contract as c
from heroes.learner.ppo import Trajectory
from heroes.__main__ import main


def _visit(kind, owner, subject="object"):
    return c.VisibleEvent("visit", subject=subject, object_kind=kind, object_subtype=0, owner=owner)


def test_the_tally_lists_piles_chests_and_mines_taken_but_not_what_a_lost_battle_kept():
    start, won, lost = c.VisibleEvent("battle_start", side="attacker"), c.VisibleEvent("battle_complete", won=True), \
        c.VisibleEvent("battle_complete", won=False)
    log = [(1, _visit(79, "neutral"), None), (1, _visit(101, "neutral"), None),  # a pile and a chest
           (2, _visit(53, "neutral"), None),  # an unguarded mine
           (3, _visit(53, "neutral"), None), (3, start, None), (3, lost, None),  # its guards kept this one
           (4, _visit(53, "opponent"), None), (4, start, None), (4, won, None),  # taken from the opponent in battle
           (5, _visit(53, "self"), None), (5, _visit(98, "self"), None),  # its own mine and town: nothing taken
           (6, _visit(79, "neutral"), None), (6, c.VisibleEvent("battle_start", side="defender"), None),
           (6, lost, None),  # attacked after the pickup the same day: what was gathered stays gathered
           (7, _visit(79, "neutral"), None), (8, c.VisibleEvent("battle_start", side="defender"), None),
           (8, lost, None),  # attacked on a later day: the same
           (9, _visit(54, "neutral"), None), (9, start, None), (9, lost, None)]  # a lost battle with a stack
    report = mechanics.tally(log)
    assert report["pickups"] == [[1, 79, "neutral"], [1, 101, "neutral"], [2, 53, "neutral"], [4, 53, "opponent"],
                                 [6, 79, "neutral"], [7, 79, "neutral"]]
    assert report["visits"]["mine:neutral"] == 2 and report["battles"]["mine:neutral:lost"] == 1
    assert mechanics.tally([])["pickups"] == []


def test_pickups_become_payments_after_their_day_a_mine_twice_a_pile():
    days = (1, 1, 2, 4, 4, 6)
    pickups = [[1, 79, "neutral"], [2, 101, "neutral"], [3, 53, "neutral"], [6, 79, "neutral"], [9, 53, "opponent"]]
    # The first decision on a later day than each pickup; the last decision when there is none so late.
    assert gathering.bonuses(days, pickups, 0.05) == ((2, 0.05), (3, 0.05), (3, 0.1), (5, 0.05), (5, 0.1))
    assert gathering.bonuses(days, [], 0.05) == () and gathering.bonuses(days, None, 0.05) == ()
    # Only the first ``limit`` pickups of a game pay, so a game's payments stay bounded.
    many = [[day, 79, "neutral"] for day in range(1, 41)]
    assert gathering.MAX_PAID_PICKUPS == 30 and len(gathering.bonuses(days, many, 0.05)) == 30
    assert gathering.bonuses(days, many, 0.05, limit=2) == ((2, 0.05), (3, 0.05))
    assert len(gathering.bonuses(days, many, 0.05, limit=None)) == 40
    for bad in (0, -1, 2.0):
        with pytest.raises(ValueError, match="limit"):
            gathering.bonuses(days, many, 0.05, limit=bad)
    assert gathering.bonuses(days, pickups, 0) == () and gathering.bonuses((), pickups, 0.05) == ()
    for bad in (-0.1, math.inf, math.nan):
        with pytest.raises(ValueError, match="positive"):
            gathering.bonuses(days, pickups, bad)


def test_payments_reach_the_step_rewards_beside_the_other_terms_and_bad_ones_are_refused():
    trajectory = Trajectory(decisions=(1, 2, 3), log_probs=(0.0,) * 3, values=(0.0,) * 3, reward=-1, bootstrap=0.0,
                            penalties=((2, -0.25),), gathering=((1, 0.05), (1, 0.1)))
    assert trajectory.step_rewards() == pytest.approx([0.0, 0.15, -1.25])
    with pytest.raises(ValueError, match="bonus"):
        Trajectory(decisions=(1,), log_probs=(0.0,), values=(0.0,), reward=1, bootstrap=0.0, gathering=((1, 0.1),))
    trajectory.gathering = ((0, math.inf),)  # set after construction, as heroes.actor.play does
    with pytest.raises(ValueError, match="bonus"):
        trajectory.step_rewards()


@pytest.mark.parametrize("native", [False, True])
def test_both_environments_pay_each_trained_seat_for_its_own_pickups(fake_engine, tmp_path, native):
    from heroes import actor, checkpoint
    from heroes.engine.env import Env, Limits, NativeEnv
    from heroes.game import guard
    engine = fake_engine(events=True, pickups=True, days=3)
    if native and not NativeEnv.usable(engine):
        pytest.skip("native seats are not available here")
    model = checkpoint.fresh(learning_rate=3e-4).model.eval()
    games = []
    for weight in (0.0, 0.05):
        env = (NativeEnv if native else Env)(engine, Limits())
        try:
            games.append(actor.play(env, model.freeze() if native else model, actor.Job(1, 7, 0, (1, 2)),
                                    tmp_path / f"game-{weight}", guard=guard.VERSION, both_seats=True,
                                    record="arrays" if native else False, gathering=weight))
        finally:
            env.close()
    plain, paid = games
    for game in games:
        assert game.status == "completed", game.detail
        red, blue = game.mechanics
        assert red["pickups"] == [[1, 79, "neutral"], [1, 101, "neutral"], [2, 53, "neutral"]]
        assert blue["pickups"] == [[2, 79, "neutral"]]  # the guarded mine was lost, its own mine is not taken
        assert blue["battles"]["mine:neutral:lost"] == 1
        assert game.trajectory.days == game.other.days == (1, 2, 3)
    assert plain.gathering is None and plain.trajectory.gathering == plain.other.gathering == ()
    assert paid.trajectory.gathering == ((1, 0.05), (1, 0.05), (2, 0.1))  # red: days 2 and 3; the mine twice
    assert paid.other.gathering == ((2, 0.05),)  # blue: its first decision of day 3
    assert paid.gathering == {"red": {"pickups": 3, "paid": 3, "bonus": 0.2},
                              "blue": {"pickups": 1, "paid": 1, "bonus": 0.05}}
    assert paid.trajectory.step_rewards()[1] == pytest.approx(plain.trajectory.step_rewards()[1] + 0.1)


def test_the_gathering_bonus_reaches_the_log_and_bad_settings_are_refused(fake_engine, tmp_path):
    engine = fake_engine(events=True, pickups=True, days=3)
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats",
          "--gathering-bonus", "0.05", "--gathering-limit", "2", "--state", str(tmp_path / "state"),
          "--legacy", str(tmp_path / "legacy"), "--vcmi", str(engine.binary), "--game-data", str(engine.data),
          "--backend", "torch"])
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    assert records[0]["gathering_bonus"] == 0.05 and records[0]["gathering_limit"] == 2
    assert records[0]["defeat_penalty"] == 0.0 and records[0]["parity_bonus"] == 0.0
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and any(record["event"] == "update" for record in records)
    for game in games:  # red's third pickup, the mine, is past the limit of two
        assert game["gathering"] == {"red": {"pickups": 3, "paid": 2, "bonus": 0.1},
                                     "blue": {"pickups": 1, "paid": 1, "bonus": 0.05}}
        assert game["mechanics"]["red"]["pickups"][0] == [1, 79, "neutral"]
        assert "defeats" not in game  # the rewards' other terms are untouched
    assert Config().gathering_bonus == 0.0 and Config().gathering_limit == 30  # off by default; thirty when on
    for bad in (["--gathering-bonus", "0"], ["--gathering-bonus", "-1"], ["--gathering-bonus", "nan"],
                ["--gathering-bonus", "0.05", "--opponent", "Nullkiller"], ["--gathering-limit", "3"],
                ["--gathering-bonus", "0.05", "--gathering-limit", "-1"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(tmp_path / "unused")])
        assert refused.value.code == 2
