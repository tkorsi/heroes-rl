"""The environment and the actor against the scripted engine."""
from pathlib import Path

import pytest

from heroes.engine.env import Env, Limits, Request
from heroes.game import contract


def test_a_natural_game_scores_only_the_last_action(play_fake):
    for learner, reward in ((0, 1), (1, -1)):
        game = play_fake(learner=learner, days=3, winner=0)
        assert (game.status, game.outcomes) == ("completed", ("win", "loss"))
        assert game.choices == (3, 3) and game.day == 3
        trajectory = game.trajectory
        assert len(trajectory.decisions) == 3 and trajectory.reward == reward and trajectory.bootstrap == 0
        assert [trajectory.frames[seq].kind for seq in trajectory.decisions] == ["decision"] * 3


def test_an_action_closed_by_the_terminal_still_owns_the_reward(play_fake):
    # Blue's last action is consumed by the engine but ends in the terminal instead of a result.
    game = play_fake(learner=1, days=3, winner=1, end="closure")
    assert game.status == "completed" and game.trajectory.reward == 1
    assert len(game.trajectory.decisions) == 3
    assert not any(frame.kind == "result" and frame.decision_seq == game.trajectory.decisions[-1]
                   for frame in game.trajectory.frames)


def test_a_game_past_the_day_limit_is_stopped_and_bootstrapped(play_fake):
    # Red meets the limit at its own decision: every action it finished counts,
    # and the value of that unanswered decision stands in for the rest.
    red = play_fake(learner=0, limits=Limits(max_days=4), end="endless")
    assert (red.status, red.reason, red.outcomes) == ("truncated", "game_day_limit", None)
    assert len(red.trajectory.decisions) == 4 and red.trajectory.reward == 0 and red.trajectory.bootstrap != 0
    # Blue was waiting for its next turn: its last action has no following decision and is left out.
    blue = play_fake(learner=1, limits=Limits(max_days=4), end="endless")
    assert blue.status == "truncated" and len(blue.trajectory.decisions) == 3


def test_the_action_limit_stops_a_game(play_fake):
    game = play_fake(limits=Limits(max_actions=2), end="endless")
    assert (game.status, game.reason) == ("truncated", "agent_action_limit")


def test_a_crashed_engine_is_a_failed_game(play_fake):
    game = play_fake(end="crash")
    assert (game.status, game.reason, game.trajectory) == ("failed", "unclean_exit", None)


def test_an_engine_that_dies_before_connecting_reports_its_own_error(play_fake):
    game = play_fake(end="abort")
    assert (game.status, game.reason) == ("failed", "engine_error")
    assert "Headless game start failed" in game.detail


def test_a_relative_game_folder_still_reaches_the_engine(fake_engine, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the engine runs somewhere else
    env = Env(fake_engine())
    try:
        assert isinstance(env.reset(Path("state") / "game", 1, 7), Request)
        assert (tmp_path / "state" / "game" / "logs" / "process.log").is_file()
    finally:
        env.close()


def test_a_silent_engine_fails_when_an_idle_limit_is_set(play_fake):
    game = play_fake(limits=Limits(idle_seconds=0.5), end="hang")
    assert (game.status, game.reason, game.trajectory) == ("failed", "engine_silent", None)


def test_a_game_can_be_stopped_while_a_decision_is_open(fake_engine, tmp_path):
    env = Env(fake_engine())
    try:
        assert isinstance(env.reset(tmp_path / "game", 1, 7), Request)
        assert env.stop("game_day_limit").status == "truncated"
        # The same environment plays the next game.
        request = env.reset(tmp_path / "again", 2, 7)
        assert isinstance(request, Request) and request.frames[-1].kind == "decision"
    finally:
        env.close()


def test_an_action_the_decision_does_not_offer_is_refused(fake_engine, tmp_path):
    env = Env(fake_engine())
    try:
        request = env.reset(tmp_path / "game", 1, 7)
        decision = request.frames[-1]
        with pytest.raises(ValueError):
            env.step(contract.Action("move_to", "hero-1", 0, 0, schema=decision.offers.schema))
        # The refused action changed nothing: the same decision can still be answered.
        following = env.step(contract.Action("end_turn", schema=decision.offers.schema))
        assert isinstance(following, Request) and following.player == 1
    finally:
        env.close()


def _latest_view(frames, decision):
    return next(frame for frame in reversed(frames[:decision.seq]) if frame.kind == "view")


def test_a_decision_shares_the_observation_of_its_view(play_fake):
    # The engine sends what a seat sees once, as a view. The decision after it carries no copy.
    frames = play_fake(days=4, map=8).trajectory.frames
    decisions = [frame for frame in frames if frame.kind == "decision"]
    assert len(decisions) == 4
    assert all(decision.observation is _latest_view(frames, decision).observation for decision in decisions)


def test_an_engine_that_repeats_the_observation_plays_the_same_game(play_fake):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perf"))
    from profile_game import digest
    from heroes import actor
    games = [play_fake(days=6, map=8, repeat=repeat) for repeat in (False, True)]
    for game in games:
        assert game.status == "completed" and len(game.trajectory.decisions) == 6
    repeated = games[1].trajectory.frames
    decision = next(frame for frame in repeated if frame.kind == "decision")
    view = _latest_view(repeated, decision)
    assert decision.observation == view.observation and decision.observation is not view.observation
    # Everything the learner reads is the same: actions, probabilities, values and the compiled recipe.
    assert len({digest(actor.compile_recipe(play_fake.model, game.trajectory)) for game in games}) == 1


def test_a_view_that_left_the_map_as_it_was_keeps_the_map_of_the_view_before(play_fake):
    # Only the resources change from day to day, so every view after the first arrives without tiles and objects.
    frames = play_fake(days=5, map=8, still=True).trajectory.frames
    views = [frame.observation for frame in frames if frame.kind == "view"]
    assert len(views) == 5 and len({view.resources for view in views}) == 5
    assert all(view.tiles is views[0].tiles and view.objects is views[0].objects for view in views)
    assert len(views[0].tiles) == 64 and len(views[0].objects) == 14


@pytest.mark.parametrize("still", (True, False))
def test_an_engine_that_repeats_the_map_plays_the_same_game(play_fake, still):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perf"))
    from profile_game import digest
    from heroes import actor
    games = [play_fake(days=6, map=8, still=still, repeat_map=repeat) for repeat in (False, True)]
    for game in games:
        assert game.status == "completed" and len(game.trajectory.decisions) == 6
    told = [[(frame.kind, frame.day, frame.observation, frame.action) for frame in game.trajectory.frames] for game in games]
    assert told[0] == told[1]
    repeated = [frame.observation for frame in games[1].trajectory.frames if frame.kind == "view"]
    assert repeated[1].objects == repeated[0].objects or not still
    assert repeated[1].objects is not repeated[0].objects  # each view of this engine brought its own copy
    # Everything the learner reads is the same: actions, probabilities, values and the compiled recipe.
    assert len({digest(actor.compile_recipe(play_fake.model, game.trajectory)) for game in games}) == 1


@pytest.mark.parametrize("still", (True, False))
def test_a_view_that_changed_some_tiles_brings_only_those(play_fake, still):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perf"))
    from profile_game import digest
    from heroes import actor
    games = [play_fake(days=6, map=8, still=still, flicker=True, repeat_map=repeat) for repeat in (False, True)]
    told = [[(frame.kind, frame.day, frame.observation, frame.action) for frame in game.trajectory.frames] for game in games]
    assert told[0] == told[1]
    changed, whole = ([frame.observation for frame in game.trajectory.frames if frame.kind == "view"] for game in games)
    assert len({view.tiles for view in changed}) == 6  # the map differs every day
    # Sixty-two or more of the sixty-four tiles of a view are the objects of the view before; a whole map brings its own.
    assert all(sum(a is b for a, b in zip(view.tiles, before.tiles)) >= 60 for before, view in zip(changed, changed[1:]))
    assert len({digest(actor.compile_recipe(play_fake.model, game.trajectory)) for game in games}) == 1


def test_tile_changes_must_fit_the_previous_view(fake_engine):
    producer, envelope = _ready(fake_engine)
    tiles = tuple(contract.Tile((x, 0, 0), 1, 0, False, False) for x in range(2))
    observation = contract.Observation((2, 2, 1), tiles, (), (0,) * 7, (), (),
                                       army_information=producer.army_information, own_armies=())
    whole = contract.encode_observation(observation, schema=producer.profile.history_schema)
    bare = {name: value for name, value in whole.items() if name != "tiles"}
    blocked = {**whole["tiles"][1], "blocked": True}

    def view(day, **parts):
        return producer.ingest({**envelope, "records": [{"kind": "view", "day": day, "observation": {**bare, **parts}}]})[0]

    with pytest.raises(ValueError, match="need the previous view"):  # nothing to change yet
        view(1, tile_changes=[blocked])
    first = view(1, tiles=whole["tiles"])
    second = view(2, tile_changes=[blocked])
    assert second.observation.tiles == (tiles[0], contract.Tile((1, 0, 0), 1, 0, True, False))
    assert second.observation.tiles[0] is first.observation.tiles[0]
    assert view(3, tile_changes=[]).observation.tiles is second.observation.tiles  # only the objects could differ
    for bad in ([{**blocked, "position": [1, 1, 0]}], [blocked, whole["tiles"][1]], [{**blocked, "terrain": True}], {}):
        with pytest.raises(ValueError):
            view(4, tile_changes=bad)
    with pytest.raises(ValueError, match="need the previous view"):
        view(4, tile_changes=[blocked], tiles=whole["tiles"])
    with pytest.raises(ValueError, match="need the previous view"):
        producer.ingest({**envelope, "records": [{"kind": "view", "day": 4, "observation": {
            name: value for name, value in {**bare, "tile_changes": [blocked]}.items() if name != "objects"}}]})


def _ready(fake_engine):
    from heroes.engine.protocol import Producer
    engine = fake_engine()
    producer = Producer("1", 0, interface=engine.interface, army_information=engine.army_information)
    envelope = {"protocol_version": producer.profile.protocol, "episode": "1", "player": 0}
    producer.ingest({**envelope, "type": "ready", "interface": producer.profile.environment,
                     "history_schema": producer.profile.history_schema, "action_schema": producer.profile.action_schema,
                     "army_information": engine.army_information})
    return producer, {**envelope, "type": "contextual"}


def test_a_view_without_a_map_needs_an_earlier_view_and_leaves_out_both_parts(fake_engine):
    producer, envelope = _ready(fake_engine)
    observation = contract.Observation((2, 2, 1), (contract.Tile((0, 0, 0), 1, 0, False, False),), (), (0,) * 7, (), (),
                                       army_information=producer.army_information, own_armies=())
    whole = contract.encode_observation(observation, schema=producer.profile.history_schema)
    bare = {name: value for name, value in whole.items() if name not in ("tiles", "objects")}
    with pytest.raises(ValueError, match="Incomplete observation"):  # the first view has nothing to keep
        producer.ingest({**envelope, "records": [{"kind": "view", "day": 1, "observation": bare}]})
    first, = producer.ingest({**envelope, "records": [{"kind": "view", "day": 1, "observation": whole}]})
    for part in ("tiles", "objects"):  # one part alone is no unchanged map
        with pytest.raises(ValueError, match="Incomplete observation"):
            producer.ingest({**envelope, "records": [{"kind": "view", "day": 1, "observation": {**bare, part: whole[part]}}]})
    second, = producer.ingest({**envelope, "records": [{"kind": "view", "day": 2, "observation": bare}]})
    assert second.observation == first.observation and second.observation.tiles is first.observation.tiles


def test_a_checked_tile_tuple_is_checked_again_for_another_map_size():
    tiles = (contract.Tile((0, 0, 0), 1, 0, False, False), contract.Tile((3, 3, 0), 1, 0, False, False))
    contract.Observation((4, 4, 1), tiles, (), (0,) * 7, (), ())
    contract.Observation((4, 4, 1), tiles, (), (0,) * 7, (), ())  # the same tuple again: checked once
    with pytest.raises(ValueError, match="outside public map bounds"):
        contract.Observation((3, 3, 1), tiles, (), (0,) * 7, (), ())
    with pytest.raises(ValueError, match="visible tile"):  # an object beside the checked tiles is still found
        contract.Observation((4, 4, 1), tiles, (contract.ObjectView("object-0", (1, 1, 0), 5, 0, "neutral"),),
                             (0,) * 7, (), ())


def test_a_decision_without_an_observation_needs_a_view(fake_engine):
    from heroes.engine.protocol import Producer
    engine = fake_engine()
    producer = Producer("1", 0, interface=engine.interface, army_information=engine.army_information)
    envelope = {"protocol_version": producer.profile.protocol, "episode": "1", "player": 0}
    producer.ingest({**envelope, "type": "ready", "interface": producer.profile.environment,
                     "history_schema": producer.profile.history_schema, "action_schema": producer.profile.action_schema,
                     "army_information": engine.army_information})
    with pytest.raises(ValueError, match="needs an earlier view"):
        producer.ingest({**envelope, "type": "contextual",
                         "records": [{"kind": "decision", "day": 1, "decision_id": 0, "revision": 0}]})


def test_a_mirrored_seat_reaches_the_engine_only_from_an_engine_that_can_mirror(fake_engine, tmp_path, monkeypatch):
    from dataclasses import replace
    import subprocess
    from heroes.engine import process
    engine = replace(fake_engine(days=3), mirrored=(1,))
    with pytest.raises(RuntimeError, match="cannot mirror"):  # an engine without the switch would ignore it
        engine.check()
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0")
    process.mirrors.cache_clear()
    engine.check()
    launched = []

    class Started:
        def __init__(self, command, env, **_):
            launched.append(env)

    monkeypatch.setattr(subprocess, "Popen", Started)
    with open(tmp_path / "log", "w") as log:
        engine.launch(tmp_path / "game", "1", 7, (1, 2), log)
        replace(engine, mirrored=()).launch(tmp_path / "plain", "2", 7, (1, 2), log)
    mirrored, plain = launched
    assert mirrored["EXPLORER_RL_MIRROR_1"] == "1" and "EXPLORER_RL_MIRROR_0" not in mirrored
    assert not any(key.startswith("EXPLORER_RL_MIRROR_") for key in plain)


def test_a_turned_seat_reaches_the_engine_only_from_an_engine_that_can_turn(fake_engine, tmp_path, monkeypatch):
    from dataclasses import replace
    import subprocess
    from heroes.engine import process
    engine = replace(fake_engine(days=3), views=((1, "s"),))
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0")
    process.turns.cache_clear()
    with pytest.raises(RuntimeError, match="cannot turn"):  # a mirror-only engine would ignore the variable
        engine.check()
    (plugins / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0EXPLORER_RL_VIEW_\0")
    process.turns.cache_clear()
    process.mirrors.cache_clear()
    engine.check()
    with pytest.raises(ValueError, match="not both"):
        replace(engine, seat_relative=True).check()
    with pytest.raises(ValueError, match="once per player"):
        replace(engine, views=((1, "z"),)).check()
    with pytest.raises(ValueError, match="once per player"):
        replace(engine, views=((1, "s"), (1, "x"))).check()
    launched = []

    class Started:
        def __init__(self, command, env, **_):
            launched.append(env)

    monkeypatch.setattr(subprocess, "Popen", Started)
    with open(tmp_path / "log", "w") as log:
        engine.launch(tmp_path / "game", "1", 7, (5,), log, players=(1,))
        replace(engine, views=((0, "xys"),)).launch(tmp_path / "other", "2", 7, (5,), log, players=(1,))
        with pytest.raises(ValueError, match="not recorded"):
            engine.launch(tmp_path / "teacher", "3", 7, (5,), log, players=(1,), teacher=True)
    turned, opponent = launched
    assert turned["EXPLORER_RL_VIEW_1"] == "s" and not any(key.startswith("EXPLORER_RL_MIRROR_") for key in turned)
    # The built-in opponent's seat reads the engine's own map: only the policy's seat is ever turned.
    assert not any(key.startswith("EXPLORER_RL_VIEW_") for key in opponent)


def test_shown_place_follows_the_engines_order_mirrors_then_swap():
    from heroes.engine.process import VIEW_CODES, shown_place
    assert shown_place("", 36, 36, 5, 7) == (5, 7) and shown_place("x", 36, 36, 5, 7) == (30, 7)
    assert shown_place("y", 36, 36, 5, 7) == (5, 28) and shown_place("s", 36, 36, 5, 7) == (7, 5)
    assert shown_place("xs", 36, 36, 5, 7) == (7, 30) and shown_place("xys", 36, 36, 5, 7) == (28, 30)
    # The eight views are the eight symmetries of the square: all distinct, each a bijection of the tiles.
    tiles = [(x, y) for x in range(4) for y in range(4)]
    images = {code: tuple(shown_place(code, 4, 4, *tile) for tile in tiles) for code in ("", *VIEW_CODES)}
    assert len(set(images.values())) == 8 and all(sorted(image) == tiles for image in images.values())


def _vmap(path, towns, width=36):
    """A map file whose header gives each color in ``towns`` a main town at that x."""
    import json
    import zipfile
    players = {color: {"canPlay": "PlayerOrAI", "mainTown": {"x": x, "y": 10, "l": 0}} for color, x in towns.items()}
    header = {"mapLevels": {"surface": {"width": width, "height": width, "index": 0}}, "players": players}
    with zipfile.ZipFile(path, "w") as archive:  # VCMI's writer may put a mod's name on a comment line
        archive.writestr("header.json", "{\n\t// game\n" + json.dumps(header)[1:])
    return path


def test_seat_relative_mirrors_in_each_game_the_seats_whose_town_is_right_of_the_middle(fake_engine, tmp_path,
                                                                                         monkeypatch):
    from dataclasses import replace
    import subprocess
    from heroes.engine import process
    right_red = _vmap(tmp_path / "right-red.vmap", {"red": 27, "blue": 4})
    left_red = _vmap(tmp_path / "left-red.vmap", {"red": 4, "blue": 31})
    both_left = _vmap(tmp_path / "both-left.vmap", {"red": 17, "blue": 3})  # 17 is left of 17.5, the middle
    assert process.own_start_on_right(right_red) == (0,) and process.own_start_on_right(left_red) == (1,)
    assert process.own_start_on_right(both_left) == ()
    with pytest.raises(ValueError, match="only on a .vmap"):
        process.own_start_on_right(tmp_path / "map.h3m")
    engine = replace(fake_engine(days=3), seat_relative=True)
    with pytest.raises(RuntimeError, match="cannot mirror"):
        engine.check()
    with pytest.raises(ValueError, match="not both"):
        replace(engine, mirrored=(1,)).check()
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0")
    process.mirrors.cache_clear()
    engine.check()
    launched = []

    class Started:
        def __init__(self, command, env, **_):
            launched.append(env)

    monkeypatch.setattr(subprocess, "Popen", Started)
    with open(tmp_path / "log", "w") as log:
        for number, game_map in enumerate((right_red, left_red, both_left)):
            engine.launch(tmp_path / f"game-{number}", str(number), 7, (1, 2), log, game_map=game_map)
    shown = [sorted(key for key in env if key.startswith("EXPLORER_RL_MIRROR_")) for env in launched]
    assert shown == [["EXPLORER_RL_MIRROR_0"], ["EXPLORER_RL_MIRROR_1"], []]


def _against_builtin(env, directory, seat, number=1):
    """Play one game with the policy on ``seat`` against the built-in opponent, always ending the turn."""
    request = env.reset(directory, number, 7, players=(seat,))
    asked = []
    while isinstance(request, Request):
        asked.append(request.player)
        if request.limit is not None:
            request = env.stop(request.limit)
            break
        request = env.step(contract.Action("end_turn", schema=request.frames[-1].offers.schema))
    return request, asked


@pytest.mark.parametrize("seat", (0, 1))
def test_a_game_against_the_builtin_opponent_asks_only_the_policy_seat(fake_engine, tmp_path, seat):
    for winner in (0, 1):
        env = Env(fake_engine(days=3, winner=winner, events=True))
        try:
            end, asked = _against_builtin(env, tmp_path / f"game-{winner}", seat)
            outcomes = ("win", "loss") if winner == 0 else ("loss", "win")
            assert (end.status, end.reason, end.outcomes) == ("completed", "natural_terminal", outcomes)
            assert asked == [seat] * 3 and env.day == 3 and len(env.sides) == 1
            tally, = env.mechanics()
            # Red's scripted visit to blue's town on day 2 is a capture red saw; blue saw none.
            assert tally["enemy_town_captures"] == ([2] if seat == 0 else [])
        finally:
            env.close()


def test_a_builtin_game_past_the_day_limit_is_truncated(fake_engine, tmp_path):
    env = Env(fake_engine(end="endless"), Limits(max_days=4))
    try:
        end, asked = _against_builtin(env, tmp_path / "game", 1)
        assert (end.status, end.reason, end.outcomes) == ("truncated", "game_day_limit", None)
        assert asked == [1] * 5
    finally:
        env.close()


def test_a_builtin_game_whose_engine_log_disagrees_with_the_socket_fails(fake_engine, tmp_path):
    env = Env(fake_engine(days=2, winner=0, native_winner=1))
    try:
        end, _ = _against_builtin(env, tmp_path / "game", 0)
        assert (end.status, end.reason, end.outcomes) == ("failed", "unverified_terminal", None)
    finally:
        env.close()


def test_the_builtin_opponent_is_launched_for_one_policy_seat_only(fake_engine, tmp_path, monkeypatch):
    from dataclasses import replace
    import subprocess
    from heroes.engine import process
    engine = replace(fake_engine(days=3), mirrored=(0, 1))
    launched = []

    class Started:
        def __init__(self, command, env, **_):
            launched.append(env)

    monkeypatch.setattr(subprocess, "Popen", Started)
    with open(tmp_path / "log", "w") as log:
        engine.launch(tmp_path / "self-play", "1", 7, (11, 12), log, sockets=("/s0", "/s1"))
        engine.launch(tmp_path / "blue", "2", 7, (13,), log, sockets=("/s1",), players=(1,))
        for players, ports in (((0, 1), (1,)), ((2,), (1,)), ((1, 0), (1, 2))):
            with pytest.raises(ValueError):
                engine.launch(tmp_path / "bad", "3", 7, ports, log, players=players)
    plain, blue = launched
    assert (plain["EXPLORER_RL_PLAYERS"], plain["EXPLORER_RL_PORT_0"], plain["EXPLORER_RL_PORT_1"]) == ("0,1", "11", "12")
    assert (plain["EXPLORER_RL_SOCKET_0"], plain["EXPLORER_RL_SOCKET_1"]) == ("/s0", "/s1")
    assert "EXPLORER_RL_BUILTIN_OPPONENT" not in plain
    assert (blue["EXPLORER_RL_PLAYERS"], blue["EXPLORER_RL_PORT_1"], blue["EXPLORER_RL_SOCKET_1"]) == ("1", "13", "/s1")
    assert blue["EXPLORER_RL_BUILTIN_OPPONENT"] == process.BUILTIN_OPPONENT == "Nullkiller"
    # Only the policy's seat is mirrored; the built-in opponent reads the engine's own map.
    assert not any(key in blue for key in ("EXPLORER_RL_PORT_0", "EXPLORER_RL_SOCKET_0", "EXPLORER_RL_MIRROR_0"))
    assert blue["EXPLORER_RL_MIRROR_1"] == "1"
    settings = engine.settings(7)
    assert settings["general"]["lastDifficulty"] == 0  # Pawn, the only difficulty the engine accepts for it


def test_the_native_game_loop_refuses_a_builtin_opponent(fake_engine, tmp_path):
    from heroes.engine.env import NativeEnv
    env = NativeEnv(fake_engine())
    with pytest.raises(ValueError, match="both seats"):
        env.reset(tmp_path / "game", 1, 7, players=(0,))
    with pytest.raises(ValueError, match="both seats or one"):
        Env(fake_engine()).reset(tmp_path / "other", 1, 7, players=(0, 0))
