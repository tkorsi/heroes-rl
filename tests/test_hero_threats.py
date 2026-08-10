"""Neutral stacks' threat levels against each hero, sent with each decision for the guard's fights rule: the
contract, the engine option, what the policy is shown and the training command (journal, 2026-12-13, "fights ...")."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from heroes import actor, checkpoint
from heroes.engine import process, protocol
from heroes.engine.env import Env, Limits, Request
from heroes.game import contract as c
from heroes.game import guard
from heroes.model import policy

FIGHTS = guard.version(fights=8)


SCHEMA = c.profile_for(c.EXPANDED_ENVIRONMENT)
MAP = c.Observation((3, 3, 1), tuple(c.Tile((x, y, 0), 2, 0, False, False) for y in range(3) for x in range(3)),
                    (c.ObjectView("object-1", (2, 2, 0), 54, 37, "neutral"),), (0,) * 7,
                    (c.Hero("object-7", (0, 0, 0), 1500, 1500, False),), (),
                    army_information=c.OWN_ARMY_INFORMATION, own_armies=(c.OwnArmy("object-7", "hero", ()),))
OFFERS = c.Offers.from_observation(MAP, schema=SCHEMA.action_schema)


def _decision(levels):
    return c.Frame("1", 0, 3, 1, "decision", observation=MAP, offers=OFFERS, revision=0, hero_threats=levels,
                   schema=SCHEMA.history_schema)


def test_a_decision_carries_per_hero_threat_levels_only_where_they_are_sent():
    levels = (("object-1", "object-7", 9), ("object-1", "object-8", 3))
    shown, plain = _decision(levels), _decision(None)
    assert plain.hero_threats is None
    wired = c.encode_frame(shown)
    assert wired["hero_threats"] == [["object-1", "object-7", 9], ["object-1", "object-8", 3]]
    assert c.decode_frame(json.loads(json.dumps(wired))) == shown
    assert c.decode_frame(json.loads(json.dumps(c.encode_frame(plain)))) == plain
    for bad in ((("object-1", "object-7", 0),), (("object-1", "object-7", 13),), (("object-1", "object-7", True),),
                ((" object-1", "object-7", 3),), (("object-1", "object-7"),), [("object-1", "object-7", 3)],
                (["object-1", "object-7", 3],), (("object-1", "object-7", 3), ("object-1", "object-7", 4))):
        with pytest.raises(ValueError):
            _decision(bad)
    with pytest.raises(ValueError, match="come with a decision"):
        c.Frame("1", 0, 4, 1, "view", observation=MAP, hero_threats=levels, schema=SCHEMA.history_schema)
    # The engine's decision record may carry them; no other record may.
    assert protocol._EXACT_FIELDS["decision", True, True] == protocol._EXACT_FIELDS["decision", True, False] | {
        "hero_threats"}
    assert "hero_threats" not in protocol._EXACT_FIELDS["view", False, False]
    # The policy is not shown them: it encodes a decision the same with them and without them.
    assert policy.ContextualEncoder().encode(shown).semantics == policy.ContextualEncoder().encode(plain).semantics


def _engine_with_hero_threats(fake_engine, towns=False, **script):
    engine = fake_engine(**script)
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir(exist_ok=True)
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_STACK_SIZE EXPLORER_RL_HERO_THREAT"
                                                  + (b" EXPLORER_RL_TOWN_THREAT" if towns else b""))
    process.shows_stack_sizes.cache_clear()
    process.sends_hero_threats.cache_clear()
    process.sends_town_threats.cache_clear()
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
    # The towns rule's levels need an engine that sends them for neutral towns too.
    engine = replace(engine, town_threats=True)
    with pytest.raises(RuntimeError, match="cannot send each hero's levels against neutral towns"):
        engine.check()
    _engine_with_hero_threats(fake_engine, towns=True)
    engine.check()
    assert Config().engine().town_threats is False
    assert replace(Config(), guard=guard.version(towns=8)).engine().town_threats is True
    assert replace(Config(), guard=FIGHTS).engine().town_threats is False


def test_the_engine_is_asked_for_the_levels_and_each_decision_carries_them(fake_engine, tmp_path):
    engine = _engine_with_hero_threats(fake_engine, days=3, map=8)
    for asked in (False, True):
        env = Env(replace(engine, hero_threats=asked), Limits())
        try:
            request = env.reset(tmp_path / f"game-{asked}", 1, 7)
            assert isinstance(request, Request)
            decision = request.frames[-1]
            stacks = [item.handle for item in decision.observation.objects if item.kind == guard.MONSTER_OBJECT]
            if asked:
                assert decision.kind == "decision" and stacks == ["stack-0", "stack-1"]
                assert [(stack, hero) for stack, hero, _ in decision.hero_threats] == [("stack-0", "hero-0"),
                                                                                        ("stack-1", "hero-0")]
                assert all(frame.hero_threats is None for frame in request.frames[:-1])  # views carry none
            else:
                assert stacks == [] and decision.hero_threats is None
        finally:
            env.close()
    # With the towns' levels asked for too, a neutral town is shown and each decision carries its level last; asked
    # for alone, its level alone.
    engine = _engine_with_hero_threats(fake_engine, towns=True, days=3, map=8)
    for stacks_too in (True, False):
        env = Env(replace(engine, hero_threats=stacks_too, town_threats=True), Limits())
        try:
            request = env.reset(tmp_path / f"towns-{stacks_too}", 1, 7)
            decision = request.frames[-1]
            towns = [item.handle for item in decision.observation.objects if item.kind == guard.TOWN_OBJECT]
            assert towns == ["neutral-town"]
            assert [(subject, hero) for subject, hero, _ in decision.hero_threats] == (
                [("stack-0", "hero-0"), ("stack-1", "hero-0")] if stacks_too else []) + [("neutral-town", "hero-0")]
            assert all(frame.hero_threats is None for frame in request.frames[:-1])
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
    # With the towns rule too, on an engine that sends the towns' levels.
    towns = arguments[:-2] + ["--towns", "8", "--state", str(tmp_path / "towns"), "--backend", "torch"]
    with pytest.raises(RuntimeError, match="levels against neutral towns"):  # refused before any game
        main(towns)
    _engine_with_hero_threats(fake_engine, towns=True, days=4, winner=0, map=8)
    main(towns)
    records = [json.loads(line) for line in (tmp_path / "towns" / "log.jsonl").read_text().splitlines()]
    assert records[0]["guard"] == guard.version(reorders=2, useful_windows=True, tour=True, targets=True, restless=2,
                                                fights=8, towns=8)
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and all(game["status"] != "failed" for game in games)
