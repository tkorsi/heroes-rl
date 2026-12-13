"""Neutral stacks' threat levels against each hero, sent for the guard's fights rule: the contract, the engine
option, what the policy is shown and the training command (journal, 2026-12-13, "fights ...")."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from heroes import actor, checkpoint
from heroes.engine import process
from heroes.engine.env import Env, Limits, Request
from heroes.game import contract as c
from heroes.game import guard
from heroes.model import policy

FIGHTS = guard.version(fights=8)


def test_the_contract_carries_per_hero_threat_levels_only_where_they_are_sent():
    shown = c.ObjectView("object-1", (2, 3, 0), 54, 37, "neutral", 4, None, (("object-7", 9), ("object-8", 3)))
    plain = c.ObjectView("object-2", (2, 4, 0), 53, 1, "neutral")
    assert plain.threats is None and "threats" not in c._wire(plain)  # an older stream is unchanged
    assert c._wire(shown)["threats"] == [["object-7", 9], ["object-8", 3]]
    raw = {"handle": "object-1", "position": [2, 3, 0], "kind": 54, "subtype": 37, "owner": "neutral", "quantity": 4,
           "threats": [["object-7", 9], ["object-8", 3]]}
    assert c._decode_object(raw) == shown
    assert c._decode_object(c._wire(plain)) == plain
    for bad in ((("object-7", 0),), (("object-7", 13),), (("object-7", True),), ((" object-7", 3),), (("object-7",),),
                (("object-7", 3), ("object-7", 4)), [("object-7", 3)], (["object-7", 3],)):
        with pytest.raises(ValueError):
            c.ObjectView("object-1", (2, 3, 0), 54, 37, "neutral", threats=bad)
    # The policy is not shown them: neither a window naming the object nor the map features read them.
    assert policy._semantic(shown) == policy._semantic(replace(shown, threats=None))
    assert policy.object_entries((shown,)) == policy.object_entries((replace(shown, threats=None),))


def _engine_with_hero_threats(fake_engine, **script):
    engine = fake_engine(**script)
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir(exist_ok=True)
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_STACK_SIZE EXPLORER_RL_HERO_THREAT")
    process.shows_stack_sizes.cache_clear()
    process.sends_hero_threats.cache_clear()
    return engine


def test_per_hero_threat_levels_need_an_engine_that_sends_them(fake_engine, tmp_path):
    engine = replace(fake_engine(), hero_threats=True)
    process.sends_hero_threats.cache_clear()
    with pytest.raises(RuntimeError, match="cannot send each hero's threat levels"):
        engine.check()
    _engine_with_hero_threats(fake_engine)
    engine.check()
    from heroes.config import Config
    assert Config().engine().hero_threats is False  # off by default
    assert replace(Config(), guard=FIGHTS).engine().hero_threats is True  # on with the fights rule alone
    assert replace(Config(), guard=guard.version(targets=True, restless=2)).engine().hero_threats is False


def test_the_engine_is_asked_for_the_levels_and_each_stack_carries_them(fake_engine, tmp_path):
    engine = _engine_with_hero_threats(fake_engine, days=3, map=8)
    for asked in (False, True):
        env = Env(replace(engine, hero_threats=asked), Limits())
        try:
            request = env.reset(tmp_path / f"game-{asked}", 1, 7)
            assert isinstance(request, Request)
            stacks = [item for item in request.frames[-1].observation.objects if item.kind == guard.MONSTER_OBJECT]
            if asked:
                assert len(stacks) == 2 and all(item.threats and item.threats[0][0] == "hero-0" for item in stacks)
            else:
                assert stacks == []
        finally:
            env.close()


def test_a_game_sent_the_levels_plays_as_one_without_them_where_the_rule_refuses_nothing(fake_engine, tmp_path):
    # The scripted map has no hero on it, so the fights rule has nothing to refuse: what remains is what the policy
    # is shown, which must be the same with the levels sent and without them.
    engine = _engine_with_hero_threats(fake_engine, days=6, map=8, stacks=True)
    model = checkpoint.fresh(learning_rate=3e-4).model.eval()
    games = {}
    for asked, name in ((False, guard.VERSION), (True, FIGHTS)):
        env = Env(replace(engine, hero_threats=asked), Limits())
        try:
            games[asked] = actor.play(env, model, actor.Job(1, 7, 0, (1, 2)), tmp_path / f"game-{asked}", guard=name)
        finally:
            env.close()
    without, sent = games[False], games[True]
    assert without.status == sent.status == "completed", (without.detail, sent.detail)
    for name in ("decisions", "actions", "log_probs", "values"):
        assert getattr(sent.trajectory, name) == getattr(without.trajectory, name), name


def test_training_with_the_fights_rule_logs_the_guard_and_needs_the_engine(fake_engine, tmp_path):
    from heroes.__main__ import main
    engine = fake_engine(days=4, winner=0, map=8)
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--reorders", "2",
                 "--useful-windows", "--tour", "--targets", "--restless", "2", "--fights", "8",
                 "--state", str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"), "--vcmi", str(engine.binary),
                 "--game-data", str(engine.data), "--backend", "torch"]
    process.sends_hero_threats.cache_clear()
    with pytest.raises(RuntimeError, match="cannot send each hero's threat levels"):  # refused before any game
        main(arguments)
    _engine_with_hero_threats(fake_engine, days=4, winner=0, map=8)
    main(arguments)
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    assert records[0]["event"] == "start"
    assert records[0]["guard"] == guard.version(reorders=2, useful_windows=True, tour=True, targets=True, restless=2,
                                                fights=8)
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and all(game["status"] != "failed" for game in games)
    assert any(record["event"] == "update" for record in records)
    with pytest.raises(SystemExit):
        main(arguments[:-2] + ["--fights", "1", "--backend", "torch"])  # a level from 2 to 12
