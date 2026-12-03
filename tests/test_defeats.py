"""The penalty for neutral battles lost: the seats' event tallies read into rewards (heroes.defeats)."""
import json
import math

import pytest

from heroes import defeats
from heroes.config import Config
from heroes.learner.ppo import Trajectory
from heroes.__main__ import main


def test_lost_neutral_battles_become_penalties_after_their_day():
    days = (1, 1, 2, 4, 4, 6)
    battles = [[1, 30, "lost"], [2, 31, "won"], [3, 32, "lost"], [4, 0, "unknown"], [6, 33, "lost"], [9, 34, "lost"]]
    # The first decision on a later day than each lost battle; the last decision when there is none so late.
    assert defeats.penalties(days, battles, 0.25) == ((2, -0.25), (3, -0.25), (5, -0.25), (5, -0.25))
    assert defeats.penalties(days, [], 0.25) == () and defeats.penalties(days, None, 0.25) == ()
    # Only the first four lost battles of a game cost anything, so a game's penalties stay within 4 x weight.
    many = [[day, 30, "lost"] for day in (1, 2, 2, 3, 4, 5, 6)]
    assert defeats.penalties(days, many, 0.25) == ((2, -0.25), (3, -0.25), (3, -0.25), (3, -0.25))
    assert defeats.MAX_PENALIZED_DEFEATS == 4 and len(defeats.penalties(days, many, 0.25, limit=2)) == 2
    # Without a limit every lost battle costs the weight, the late ones at the last decision.
    assert defeats.penalties(days, many, 0.25, limit=None) == (
        (2, -0.25), (3, -0.25), (3, -0.25), (3, -0.25), (5, -0.25), (5, -0.25), (5, -0.25))
    for bad in (0, -1, 2.0):
        with pytest.raises(ValueError, match="limit"):
            defeats.penalties(days, many, 0.25, limit=bad)
    assert defeats.penalties(days, battles, 0) == () and defeats.penalties((), battles, 0.25) == ()
    for bad in (-0.1, math.inf, math.nan):
        with pytest.raises(ValueError, match="positive"):
            defeats.penalties(days, battles, bad)


def test_penalties_reach_the_step_rewards_beside_the_bonuses_and_bad_ones_are_refused():
    trajectory = Trajectory(decisions=(1, 2, 3), log_probs=(0.0,) * 3, values=(0.0,) * 3, reward=-1, bootstrap=0.0,
                            bonuses=((0, 0.1),), penalties=((1, -0.25), (2, -0.25)))
    assert trajectory.step_rewards() == [0.1, -0.25, -1 - 0.25]
    with pytest.raises(ValueError, match="bonus"):
        Trajectory(decisions=(1,), log_probs=(0.0,), values=(0.0,), reward=1, bootstrap=0.0, penalties=((1, -0.1),))
    trajectory.penalties = ((0, math.nan),)  # set after construction, as heroes.actor.play does
    with pytest.raises(ValueError, match="bonus"):
        trajectory.step_rewards()


@pytest.mark.parametrize("native", [False, True])
def test_both_environments_give_each_trained_seat_its_own_penalties(fake_engine, tmp_path, native):
    from heroes import actor, checkpoint
    from heroes.engine.env import Env, Limits, NativeEnv
    from heroes.game import guard
    engine = fake_engine(events=True, defeats=True, days=3)
    if native and not NativeEnv.usable(engine):
        pytest.skip("native seats are not available here")
    model = checkpoint.fresh(learning_rate=3e-4).model.eval()
    games = []
    for penalty in (0.0, 0.3):
        env = (NativeEnv if native else Env)(engine, Limits())
        try:
            games.append(actor.play(env, model.freeze() if native else model, actor.Job(1, 7, 0, (1, 2)),
                                    tmp_path / f"game-{penalty}", guard=guard.VERSION, both_seats=True,
                                    record="arrays" if native else False, defeat_penalty=penalty))
        finally:
            env.close()
    plain, penalized = games
    for game in games:
        assert game.status == "completed", game.detail
        red, blue = game.mechanics  # red beat a guard on day 1 and lost to a stack on day 3; blue lost to one on day 1
        assert red["neutral_battles"] == [[1, 0, "won"], [3, 7, "lost"]] and blue["neutral_battles"] == [[1, 7, "lost"]]
        assert blue["battles"] == {"defended:lost": 1, "monster:neutral:lost": 1}  # the defence costs nothing
        assert game.trajectory.days == game.other.days == (1, 2, 3)
    assert plain.defeats is None and plain.trajectory.penalties == plain.other.penalties == ()
    assert penalized.trajectory.penalties == ((2, -0.3),)  # red: no decision after day 3, so the last one
    assert penalized.other.penalties == ((1, -0.3),)  # blue: its first decision of day 2
    assert penalized.defeats == {"red": {"lost": 1, "penalized": 1, "penalty": -0.3},
                                 "blue": {"lost": 1, "penalized": 1, "penalty": -0.3}}
    assert penalized.trajectory.step_rewards()[-1] == pytest.approx(plain.trajectory.step_rewards()[-1] - 0.3)


def test_the_defeat_penalty_reaches_the_log_and_bad_settings_are_refused(fake_engine, tmp_path):
    engine = fake_engine(events=True, defeats=True, days=3)
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats",
          "--defeat-penalty", "0.25", "--state", str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"),
          "--vcmi", str(engine.binary), "--game-data", str(engine.data), "--backend", "torch"])
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    assert records[0]["defeat_penalty"] == 0.25 and records[0]["parity_bonus"] == 0.0
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and any(record["event"] == "update" for record in records)
    for game in games:
        assert game["defeats"] == {"red": {"lost": 1, "penalized": 1, "penalty": -0.25},
                                   "blue": {"lost": 1, "penalized": 1, "penalty": -0.25}}
        assert "parity_bonuses" not in game  # the rewards' other terms are untouched
    assert Config().defeat_penalty == 0.0  # off by default
    assert records[0]["defeat_limit"] == 4 and Config().defeat_limit == 4  # the first four battles, unless told
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats",
          "--defeat-penalty", "0.25", "--defeat-limit", "0", "--state", str(tmp_path / "every"), "--legacy",
          str(tmp_path / "legacy2"), "--vcmi", str(engine.binary), "--game-data", str(engine.data), "--backend", "torch"])
    every = [json.loads(line) for line in (tmp_path / "every" / "log.jsonl").read_text().splitlines()]
    assert every[0]["defeat_limit"] is None  # 0 on the command line: every lost battle
    assert all(game["defeats"]["red"]["penalized"] == 1 for game in every if game["event"] == "game")
    for bad in (["--defeat-penalty", "0"], ["--defeat-penalty", "-1"], ["--defeat-penalty", "nan"],
                ["--defeat-penalty", "0.2", "--opponent", "Nullkiller"], ["--defeat-limit", "3"],
                ["--defeat-penalty", "0.2", "--defeat-limit", "-1"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(tmp_path / "unused")])
        assert refused.value.code == 2
