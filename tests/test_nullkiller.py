"""The Nullkiller benchmark tool against the scripted engine, whose built-in opponent's turns pass in silence."""
import json
import math
from pathlib import Path
import stat
import sys
import zipfile

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "tools" / "experiments"))
import nullkiller  # noqa: E402


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """A scripted runtime and game data, found by the tool's workers through HEROES_VCMI and HEROES_ARTIFACTS."""
    binary = tmp_path / "runtime" / "bin" / "vcmiclient"
    (binary.parent / "AI").mkdir(parents=True)
    binary.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{REPOSITORY / "tests" / "fake_vcmi.py"}" "$@"\n')
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    (binary.parent / "AI" / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0")
    (binary.parent / "AI" / "libNullkiller.dylib").write_bytes(b"opponent")
    (tmp_path / "artifacts" / "game-data" / "Data").mkdir(parents=True)
    monkeypatch.setenv("HEROES_ARTIFACTS", str(tmp_path / "artifacts"))
    monkeypatch.setenv("HEROES_VCMI", str(binary))
    return binary


def _vmap(path, red_x, blue_x, width=36, red_y=10, blue_y=10):
    players = {color: {"canPlay": "PlayerOrAI", "mainTown": {"x": x, "y": y, "l": 0}}
               for color, x, y in (("red", red_x, red_y), ("blue", blue_x, blue_y))}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("header.json", json.dumps({"mapLevels": {"surface": {"width": width, "height": width}},
                                                    "players": players}))
    return path


def _checkpoints(tmp_path):
    from heroes import checkpoint
    return [checkpoint.save(tmp_path / f"policy-{index}", checkpoint.fresh(learning_rate=3e-4, seed=index))
            for index in range(2)]


def test_each_map_is_played_on_both_sides_by_every_policy(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"days": 3, "winner": 1, "events": True}))
    folder = tmp_path / "maps"
    folder.mkdir()
    _vmap(folder / "left-red.vmap", 4, 31)  # blue's town is right of the middle: blue is shown the map mirrored
    first, second = _checkpoints(tmp_path)
    out = tmp_path / "bench"
    nullkiller.main(["--policy", f"a={first}", "--policy", f"b={second}", "--maps", str(folder), "--seed", "5",
                     "--out", str(out), "--seat-relative", "--workers", "4"])
    rows = [json.loads(line) for line in (out / "games.jsonl").read_text().splitlines()]
    assert sorted((row["policy"], row["focal"]) for row in rows) == [("a", "blue"), ("a", "red"), ("b", "blue"), ("b", "red")]
    assert len({(row["engine_seed"], row["policy_seed"]) for row in rows}) == 1  # one pair of seeds per map
    for row in rows:
        blue = row["focal"] == "blue"
        assert (row["status"], row["result"], row["day"], row["decisions"]) == ("completed", "win" if blue else "loss", 3, 3)
        assert row["mirrored"] is blue
        # Red's scripted walk into blue's town on day 2 is a town taken from the opponent.
        assert row["enemy_town_captures"] == ([] if blue else [2])
    summary = json.loads((out / "summary.json").read_text())
    for name in ("a", "b"):
        policy = summary["policies"][name]
        assert (policy["games"], policy["wins"], policy["losses"], policy["cutoffs"], policy["failed"]) == (2, 1, 1, 0, 0)
        assert policy["by_side"]["blue"]["win"] == 1 and policy["by_side"]["red"]["loss"] == 1
        assert policy["enemy_town_captured_games"] == 1 and policy["enemy_town_captured_by_side"] == {"red": 1, "blue": 0}
    assert summary["paired"] == {"a vs b": {"better": 0, "worse": 0, "same": 2, "with_a_failed_game": 0}}
    plan = json.loads((out / "plan.json").read_text())
    assert plan["spec"]["opponent"]["difficulty_name"] == "pawn"
    assert set(plan["identities"]["runtime"]) == {"vcmiclient", "AI/libExplorerRL.dylib", "AI/libNullkiller.dylib"}
    assert plan["identities"]["checkpoints"]["a"]["file_sha256"] == nullkiller.sha256(first)
    assert not (out / "work").exists()


def test_a_game_that_reaches_the_day_limit_is_a_cutoff(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"end": "endless"}))
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    first, _ = _checkpoints(tmp_path)
    out = tmp_path / "bench"
    nullkiller.main(["--policy", f"a={first}", "--maps", str(game_map), "--seed", "5", "--out", str(out),
                     "--max-days", "2", "--workers", "2"])
    summary = json.loads((out / "summary.json").read_text())["policies"]["a"]
    assert (summary["games"], summary["cutoffs"], summary["cutoff_reasons"]["game_day_limit"]) == (2, 2, 2)
    assert "paired" not in json.loads((out / "summary.json").read_text())


def test_a_policy_can_be_played_at_another_sampling_temperature(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"days": 3, "winner": 1, "events": True}))
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    first, _ = _checkpoints(tmp_path)
    out = tmp_path / "bench"
    nullkiller.main(["--policy", f"a={first}", "--policy", f"cold={first}", "--policy", f"cool={first}",
                     "--maps", str(game_map), "--seed", "5", "--out", str(out), "--workers", "2",
                     "--temperature", "cold=0", "--temperature", "0.5", "--temperature", "a=1"])
    plan = json.loads((out / "plan.json").read_text())
    assert plan["spec"]["temperatures"] == {"a": 1.0, "cold": 0.0, "cool": 0.5}  # a bare number is for every policy
    assert json.loads((out / "summary.json").read_text())["temperatures"] == plan["spec"]["temperatures"]
    rows = [json.loads(line) for line in (out / "games.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and all(row["status"] == "completed" for row in rows)
    # In this process: each policy's seat is built with its temperature.
    from heroes import actor
    built, original = [], actor.Seat

    def seat(*arguments, **settings):
        built.append(settings["temperature"])
        return original(*arguments, **settings)
    monkeypatch.setattr(actor, "Seat", seat)
    spec = dict(plan["spec"], work=str(tmp_path / "again"))
    for job in plan["jobs"][:3]:
        assert nullkiller._play((spec, job))["status"] == "completed"
    assert [job["policy"] for job in plan["jobs"][:3]] == ["a", "cold", "cool"] and built == [1.0, 0.0, 0.5]
    # A plan written before the option existed plays every policy at one.
    del spec["temperatures"]
    assert nullkiller._play((spec, plan["jobs"][1]))["status"] == "completed" and built[-1] == 1.0


def test_a_temperature_names_a_policy_of_the_run_and_is_a_number_from_zero():
    policies = {"a": "a.pt", "b": "b.pt"}
    assert nullkiller.temperatures_of([], policies) == {}
    assert nullkiller.temperatures_of(["b=0.25", "2"], policies) == {"a": 2.0, "b": 0.25}
    for item, message in (("c=0.5", "not given with --policy"), ("a=-1", "zero or more"), ("a=inf", "zero or more"),
                          ("a=warm", "not a number"), ("nan", "zero or more")):
        with pytest.raises(SystemExit, match=message):
            nullkiller.temperatures_of([item], policies)


def test_results_order_and_intervals():
    row = {"focal": "blue", "status": "completed", "outcomes": ["loss", "win"]}
    assert nullkiller.result_of(row) == "win" and nullkiller.result_of({**row, "focal": "red"}) == "loss"
    assert nullkiller.result_of({"focal": "red", "status": "truncated"}) == "cutoff"
    assert nullkiller.result_of({"focal": "red", "status": "failed"}) == "failed"
    rows = [{"map": "m", "focal": side, "policy": policy, "result": result}
            for side, policy, result in (("red", "x", "win"), ("red", "y", "cutoff"), ("blue", "x", "loss"),
                                         ("blue", "y", "failed"))]
    assert nullkiller.paired(rows, "x", "y") == {"better": 1, "worse": 0, "same": 0, "with_a_failed_game": 1}
    assert nullkiller.wilson(0, 48)[0] == 0.0 and nullkiller.wilson(0, 0) is None
    low, high = nullkiller.wilson(24, 48)
    assert low < 0.5 < high


def test_a_town_taken_from_nullkiller_is_named_by_the_starting_gates_of_the_map_record(runtime, tmp_path, monkeypatch):
    # Red's walk into blue's town on day 2 makes the town red's on day 3; red then wins on day 4.
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"days": 4, "winner": 0, "events": True, "captured": True}))
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    analysis = {"width": 36, "players": {"red": {"town_gate": [5, 5]}, "blue": {"town_gate": [0, 0]}}}
    game_map.with_suffix(".json").write_text(json.dumps({"seed": 1, "analysis": analysis}))
    first, _ = _checkpoints(tmp_path)
    out = tmp_path / "bench"
    nullkiller.main(["--policy", f"a={first}", "--maps", str(game_map), "--seed", "5", "--out", str(out),
                     "--seat-relative", "--workers", "2"])
    rows = {row["focal"]: row for row in map(json.loads, (out / "games.jsonl").read_text().splitlines())}
    red, blue = rows["red"], rows["blue"]
    assert (red["result"], red["gates_shown"]) == ("win", {"own": [5, 5], "enemy": [0, 0]})
    assert red["town_changes"] == [[3, "town-blue", [0, 0], "opponent", "self"]]
    assert (red["enemy_home_taken_days"], red["own_home_retaken_days"], red["other_town_taken_days"]) == ([3], [], [])
    # Blue is shown the map mirrored: its gates move, and its own town turning red's is a loss, not a capture.
    assert (blue["result"], blue["gates_shown"]) == ("loss", {"own": [35, 0], "enemy": [30, 5]})
    assert blue["town_changes"] == [[3, "town-blue", [0, 0], "self", "opponent"]] and not blue["enemy_home_taken_days"]
    summary = json.loads((out / "summary.json").read_text())["policies"]["a"]
    assert summary["enemy_home_taken_games"] == 1 and summary["enemy_home_taken_by_side"] == {"red": 1, "blue": 0}
    assert summary["median_first_enemy_home_taken_day"] == 3


def test_a_win_counts_as_taking_the_starting_town_when_no_view_showed_it():
    towns = nullkiller.Towns({"own": [5, 5], "enemy": [0, 0]})
    assert towns.taken(won_day=40) == {"enemy_home_taken_days": [40], "own_home_retaken_days": [],
                                       "other_town_taken_days": []}
    assert nullkiller.Towns(None).taken(won_day=40)["enemy_home_taken_days"] == []


def test_a_failed_game_keeps_its_engine_logs(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"end": "crash"}))
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    first, _ = _checkpoints(tmp_path)
    out = tmp_path / "bench"
    nullkiller.main(["--policy", f"a={first}", "--maps", str(game_map), "--seed", "5", "--out", str(out), "--workers", "2"])
    rows = [json.loads(line) for line in (out / "games.jsonl").read_text().splitlines()]
    assert [(row["result"], row["reason"]) for row in rows] == [("failed", "unclean_exit")] * 2
    kept = sorted(path.name for path in (out / "failed-games").iterdir())
    assert kept == [f"game-{row['number']:07d}" for row in sorted(rows, key=lambda row: row["number"])]
    assert all((out / "failed-games" / name / "process.log").is_file() for name in kept)
    assert json.loads((out / "summary.json").read_text())["policies"]["a"]["failed"] == 2


def test_nullkillers_turns_are_read_from_each_games_engine_log(runtime, tmp_path, monkeypatch):
    turn = "[2026-Nov-29 03:06:01.000000] INFO [NKAI::AIGateway::makingTurn] {} - Player 1 (blue) {}"
    # Day 2 begins before day 1's thread looks again; with engine patch 0036 that thread does not end day 2.
    lines = [turn.format("ai", "starting turn, day 1"), turn.format("ai", "ends turn"),
             turn.format("ai", "starting turn, day 2"),
             turn.format("ai", "did not repeat its end of turn: its next turn has begun"),
             turn.format("global", "ended turn")]
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"days": 3, "winner": 1, "client_log": lines}))
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    first, _ = _checkpoints(tmp_path)
    out = tmp_path / "bench"
    nullkiller.main(["--policy", f"a={first}", "--maps", str(game_map), "--seed", "5", "--out", str(out), "--workers", "2"])
    rows = [json.loads(line) for line in (out / "games.jsonl").read_text().splitlines()]
    assert [row["opponent_turns"] for row in rows] == [{"turns": 2, "overlaps": 1, "refused": 0, "avoided": 1}] * 2
    summary = json.loads((out / "summary.json").read_text())["policies"]["a"]["opponent_turns"]
    assert summary == {"games": 2, "turns": 4, "overlaps": 2, "refused": 0, "avoided": 2,
                       "games_with_overlaps": 2, "games_with_refused": 0, "games_with_avoided": 2}


def test_a_turn_puts_nullkillers_start_to_the_right_and_keeps_a_view_that_already_does():
    across = {"width": 36, "red": [4, 12], "blue": [31, 12]}  # towns left and right
    assert nullkiller.turn_toward(across, "red", "") == "" and nullkiller.turn_toward(across, "blue", "x") == "x"
    above = {"width": 36, "red": [5, 7], "blue": [6, 32]}  # towns one above the other
    assert nullkiller.turn_toward(above, "red", "") == "s"  # down becomes right
    assert nullkiller.turn_toward(above, "blue", "") == "ys"  # up becomes right
    # Diagonal but mostly to the right: the usual view stays.
    assert nullkiller.turn_toward({"width": 36, "red": [5, 30], "blue": [28, 25]}, "red", "") == ""
    # The other start to the left, as when both towns stand left of the middle: a mirror turns it right.
    assert nullkiller.turn_toward({"width": 36, "red": [3, 12], "blue": [16, 14]}, "blue", "") == "x"


def test_a_turned_policy_is_shown_each_map_with_nullkillers_start_to_its_right(runtime, tmp_path, monkeypatch):
    seen = tmp_path / "engine-views"
    binary = runtime
    # Record each game's view variables before the scripted engine starts.
    binary.write_text("#!/bin/sh\n"
                      f'env | grep "^EXPLORER_RL_\\(VIEW\\|MIRROR\\)_" > "{seen}-$EXPLORER_RL_EPISODE" || true\n'
                      f'exec "{sys.executable}" "{REPOSITORY / "tests" / "fake_vcmi.py"}" "$@"\n')
    (binary.parent / "AI" / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0EXPLORER_RL_VIEW_\0")
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"days": 3, "winner": 1}))
    folder = tmp_path / "maps"
    folder.mkdir()
    vertical = _vmap(folder / "a-vertical.vmap", 5, 6, red_y=5, blue_y=30)
    across = _vmap(folder / "b-across.vmap", 4, 31)
    for game_map, gates in ((vertical, {"red": [5, 7], "blue": [6, 32]}), (across, {"red": [4, 12], "blue": [31, 12]})):
        players = {color: {"town_gate": gate} for color, gate in gates.items()}
        game_map.with_suffix(".json").write_text(json.dumps({"seed": 1, "analysis": {"width": 36, "players": players}}))
    first, _ = _checkpoints(tmp_path)
    out = tmp_path / "bench"
    nullkiller.main(["--policy", f"usual={first}", "--policy", f"turned={first}", "--turned", "turned",
                     "--maps", str(folder), "--seed", "5", "--out", str(out), "--seat-relative", "--workers", "4"])
    rows = {(row["map"], row["focal"], row["policy"]): row
            for row in map(json.loads, (out / "games.jsonl").read_text().splitlines())}
    assert all(row["result"] == ("win" if row["focal"] == "blue" else "loss") for row in rows.values())

    def engine_saw(row):
        return sorted((seen.parent / f"{seen.name}-{row['number']}").read_text().split())
    # On the map with the towns one above the other, the turned seat sees the other start to its right.
    red, blue = rows[(vertical.name, "red", "turned")], rows[(vertical.name, "blue", "turned")]
    assert (red["view"], red["turned"], blue["view"], blue["turned"]) == ("s", True, "ys", True)
    assert red["gates_shown"] == {"own": [7, 5], "enemy": [32, 6]} and blue["gates_shown"] == {"own": [3, 6], "enemy": [28, 5]}
    assert engine_saw(red) == ["EXPLORER_RL_VIEW_0=s"] and engine_saw(blue) == ["EXPLORER_RL_VIEW_1=ys"]
    # The same games of the usual policy keep its usual view.
    assert [rows[(vertical.name, side, "usual")]["view"] for side in ("red", "blue")] == ["", ""]
    assert engine_saw(rows[(vertical.name, "red", "usual")]) == []
    # Where the usual view already puts the other start to the right, the turned policy plays exactly the usual game:
    # the same view through the same mirror.
    for side, view, variables in (("red", "", []), ("blue", "x", ["EXPLORER_RL_MIRROR_1=1"])):
        usual, turned = rows[(across.name, side, "usual")], rows[(across.name, side, "turned")]
        assert (usual["view"], turned["view"], turned["turned"]) == (view, view, False)
        assert engine_saw(usual) == engine_saw(turned) == variables
        assert usual["gates_shown"] == turned["gates_shown"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["policies"]["turned"]["turned_games"] == 2 and summary["policies"]["usual"]["turned_games"] == 0
    assert json.loads((out / "plan.json").read_text())["spec"]["turned"] == ["turned"]


def test_a_turned_policy_needs_maps_with_town_gates_and_an_engine_that_can_turn(runtime, tmp_path):
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    first, _ = _checkpoints(tmp_path)
    with pytest.raises(SystemExit, match="cannot turn"):
        nullkiller.main(["--policy", f"a={first}", "--turned", "a", "--maps", str(game_map), "--seed", "5",
                         "--out", str(tmp_path / "one"), "--seat-relative"])
    (runtime.parent / "AI" / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0EXPLORER_RL_VIEW_\0")
    from heroes.engine import process
    process.turns.cache_clear()
    with pytest.raises(SystemExit, match="town gates"):
        nullkiller.main(["--policy", f"a={first}", "--turned", "a", "--maps", str(game_map), "--seed", "5",
                         "--out", str(tmp_path / "two"), "--seat-relative"])
    with pytest.raises(SystemExit, match="not given"):
        nullkiller.main(["--policy", f"a={first}", "--turned", "b", "--maps", str(game_map), "--seed", "5",
                         "--out", str(tmp_path / "three"), "--seat-relative"])


def test_the_trace_is_off_by_default_and_leaves_the_rows_unchanged(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"days": 3, "winner": 1, "events": True}))
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    players = {"red": {"town_gate": [5, 5]}, "blue": {"town_gate": [0, 0]}}
    game_map.with_suffix(".json").write_text(json.dumps({"seed": 1, "analysis": {"width": 36, "players": players}}))
    first, _ = _checkpoints(tmp_path)
    runs = {}
    for name, extra in (("plain", []), ("traced", ["--trace"])):
        out = tmp_path / name
        nullkiller.main(["--policy", f"a={first}", "--maps", str(game_map), "--seed", "5", "--out", str(out),
                         "--seat-relative", "--workers", "2", *extra])
        runs[name] = out
    assert not (runs["plain"] / "traces.jsonl").exists()
    assert json.loads((runs["plain"] / "plan.json").read_text())["spec"]["trace"] is False
    assert json.loads((runs["traced"] / "plan.json").read_text())["spec"]["trace"] is True

    def rows(out):
        return {row["number"]: {key: value for key, value in row.items() if key != "seconds"}
                for row in map(json.loads, (out / "games.jsonl").read_text().splitlines())}
    assert rows(runs["plain"]) == rows(runs["traced"])  # the result rows do not change with a trace
    traces = {trace["number"]: trace for trace in map(json.loads, (runs["traced"] / "traces.jsonl").read_text().splitlines())}
    assert set(traces) == set(rows(runs["traced"]))
    by_side = {trace["focal"]: trace for trace in traces.values()}
    red, blue = by_side["red"], by_side["blue"]
    assert red["gates"] == {"own": [5, 5], "enemy": [0, 0]} and red["engine_seed"] == blue["engine_seed"]
    # Red's scripted day 1: a visit to a neutral stack and the battle it won; day 2: blue's town, last seen at (0, 0).
    assert [event[1:9] for event in red["events"]] == [
        [1, "visit", "guard", None, None, 54, "neutral", 0], [1, "battle_start", None, "attacker", None, None, None, None],
        [1, "battle_complete", None, None, True, None, None, None], [2, "visit", "town-blue", None, None, 98, "opponent", 0]]
    assert red["events"][3][9:11] == [0, 0] and red["events"][0][9:] == [None, None, None]
    assert [event[2:6] for event in blue["events"]] == [["battle_start", None, "defender", None],
                                                       ["battle_complete", None, None, False]]
    for trace in (red, blue):
        sequence = [event[0] for event in trace["events"]]
        assert sequence == sorted(sequence) and trace["end"][0] >= sequence[-1] and trace["end"][1] == 3
        assert trace["moves"] == [] and trace["end"][2] == []  # the scripted engine shows no heroes


def _frame(seq, day, heroes=None, objects=None, event=None):
    from types import SimpleNamespace as N
    observation = None if heroes is None else N(heroes=tuple(N(handle=h, position=(x, y, 0)) for h, x, y in heroes),
                                                objects=objects)
    return N(seq=seq, day=day, observation=observation, event=event)


def _event(kind, subject=None, side=None, won=None, object_kind=None, owner=None, object_subtype=None):
    from types import SimpleNamespace as N
    return N(kind=kind, subject=subject, side=side, won=won, object_kind=object_kind, owner=owner,
             object_subtype=object_subtype)


def test_a_trace_orders_moves_battles_and_losses_by_frame_and_keeps_last_positions():
    from types import SimpleNamespace as N
    world = (N(handle="nk", kind=34, owner="opponent", position=(9, 9, 0)),
             N(handle="stack", kind=54, owner="neutral", position=(5, 5, 0)))
    moved = (N(handle="nk", kind=34, owner="opponent", position=(8, 9, 0)), world[1])
    trace = nullkiller.Trace({"own": [1, 1], "enemy": [10, 10]})
    frames = [_frame(0, 1, [("h1", 1, 1), ("h2", 2, 2)], world),
              _frame(1, 1, event=_event("visit", "stack", object_kind=54, owner="neutral", object_subtype=85)),
              _frame(2, 1, event=_event("battle_start", side="attacker")),
              _frame(3, 1, event=_event("battle_complete", won=True)),
              _frame(4, 1, [("h1", 5, 5), ("h2", 2, 2)], world),  # the same map objects: not scanned again
              _frame(5, 2, [("h1", 8, 8), ("h2", 2, 2)], moved),
              _frame(6, 2, event=_event("battle_start", side="defender")),
              _frame(7, 2, event=_event("battle_complete", won=False)),
              _frame(8, 2, event=_event("hero_lost", "h1")),
              _frame(9, 2, [("h2", 2, 2)], moved),
              _frame(10, 2, event=_event("notice"))]  # not traced
    for frame in frames:
        trace.see(frame)
    data = trace.data()
    assert data["moves"] == [[0, 1, "h1", 1, 1], [0, 1, "h2", 2, 2], [4, 1, "h1", 5, 5], [5, 2, "h1", 8, 8]]
    assert data["seen"] == [[0, 1, "nk", 9, 9], [5, 2, "nk", 8, 9]]
    assert data["events"] == [[1, 1, "visit", "stack", None, None, 54, "neutral", 85, 5, 5, 0],
                              [2, 1, "battle_start", None, "attacker", None, None, None, None, None, None, None],
                              [3, 1, "battle_complete", None, None, True, None, None, None, None, None, None],
                              [6, 2, "battle_start", None, "defender", None, None, None, None, None, None, None],
                              [7, 2, "battle_complete", None, None, False, None, None, None, None, None, None],
                              [8, 2, "hero_lost", "h1", None, None, None, None, None, 8, 8, 5]]
    assert data["end"] == [10, 2, [["h2", 2, 2, 9]]]
    assert json.loads(json.dumps(data)) == data  # plain JSON


def _trace(moves, events=(), end=None, gates=(("own", [2, 20]), ("enemy", [30, 20]))):
    """A trace with gates 28 tiles apart (half way: 14) whose route was cleared at frame 20 on day 5."""
    cleared = [[10, 2, "visit", "s1", None, None, 54, "neutral", 118, 9, 20, 9], [11, 2, "battle_start", None, "attacker"] + [None] * 7,
               [12, 2, "battle_complete", None, None, True] + [None] * 6,
               [18, 5, "visit", "s2", None, None, 54, "neutral", 85, 12, 20, 17], [19, 5, "battle_start", None, "attacker"] + [None] * 7,
               [20, 5, "battle_complete", None, None, True] + [None] * 6]
    return {"gates": dict(gates) if gates else None, "moves": [[1, 1, "h1", 3, 20], [15, 4, "h1", 11, 20], *moves],
            "seen": [], "events": cleared + list(events), "end": end}


def test_route_clearance_and_the_post_clearance_cases():
    lost = lambda seq, day, x, y, seen=30: [seq, day, "hero_lost", "h1", None, None, None, None, None, x, y, seen]  # noqa: E731
    battle = lambda seq, day, side: [seq, day, "battle_start", None, side] + [None] * 7  # noqa: E731
    done = lambda seq, day, won: [seq, day, "battle_complete", None, None, won] + [None] * 6  # noqa: E731
    town = lambda seq, day, x: [seq, day, "visit", "t", None, None, 98, "opponent", 0, x, 20, seq - 1]  # noqa: E731
    alive = lambda x, seq=99: [[["h1", x, 20, seq]]]  # noqa: E731
    base = _trace([], end=[100, 30, *alive(11)])
    assert nullkiller.route_cleared_seq(base, [118, 85]) == 20 and nullkiller.route_cleared_seq(base, [118, 85, 85]) is None
    assert nullkiller.route_cleared_seq(base, []) == -1
    cases = {
        "never_advanced": base,
        "unresolved:ended_soon": _trace([], end=[30, 6, *alive(11)]),
        "intercepted": _trace([[30, 8, "h1", 18, 20]], [battle(40, 9, "defender"), done(41, 9, False), lost(42, 9, 18, 20)],
                              [50, 30, []]),
        "lost_attacking": _trace([[30, 8, "h1", 18, 20]], [battle(40, 9, "attacker"), done(41, 9, False), lost(42, 9, 18, 20)],
                                 [50, 30, []]),
        # the only lost battle was before the hero was last seen (frame 30): not the one that cost it
        "unresolved:loss_without_battle": _trace([[30, 8, "h1", 18, 20]], [battle(25, 7, "defender"), done(26, 7, False),
                                                                           lost(42, 9, 18, 20)], [50, 30, []]),
        "reached_no_attack": _trace([[30, 12, "h1", 28, 20]], [town(40, 13, 2)], [100, 30, *alive(28)]),  # a retake at home
        "reached_attacked": _trace([[30, 12, "h1", 28, 20]], [town(60, 13, 30), [61, 13, "battle_start", None, "attacker"]
                                   + [None] * 7, [62, 13, "battle_complete", None, None, True] + [None] * 6], [100, 30, *alive(30)]),
        "turned_back": _trace([[30, 8, "h1", 18, 20], [35, 12, "h1", 5, 20]], end=[100, 30, *alive(5)]),
        "stalled_en_route": _trace([[30, 8, "h1", 18, 20]], end=[100, 30, *alive(18)]),
        "unresolved:en_route_at_end": _trace([[30, 28, "h1", 18, 20]], end=[100, 29, *alive(18)]),
    }
    for expected, trace in cases.items():
        label, details = nullkiller.post_clearance_case(trace, nullkiller.route_cleared_seq(trace, [118, 85]))
        assert label == expected, (expected, label, details)
    label, details = nullkiller.post_clearance_case(_trace([[30, 29, "h1", 28, 20]], end=[100, 30, *alive(28)]), 20)
    assert (label, details["reach"]) == ("unresolved:ended_soon", [30, 29, "h1"])  # reached the day before the end
    unopposed = _trace([[30, 12, "h1", 28, 20]], [town(60, 13, 30)], [100, 30, *alive(30)])
    assert nullkiller.post_clearance_case(unopposed, 20)[1]["attack"] == [60, 13, "unopposed"]
    assert nullkiller.post_clearance_case(cases["intercepted"], 20)[1]["loss"] == [42, 9, "h1", 18, 20]
    assert set(nullkiller.CASES) <= set(cases)
    # No gates, no end, no clearance, or no hero left after it: nothing to settle.
    assert nullkiller.post_clearance_case(_trace([], end=[100, 30, []], gates=None), 20)[0] == "unresolved:no_trace"
    assert nullkiller.post_clearance_case(base, None)[0] == "unresolved:no_trace"
    gone = _trace([], [lost(16, 4, 11, 20)], [100, 30, []])  # lost before the clearance
    assert nullkiller.post_clearance_case(gone, 20)[0] == "unresolved:no_trace"


def test_battles_are_put_down_to_a_lost_hero_only_from_its_last_sighting_and_a_gate_visit_is_a_reach():
    """A battle event names no hero, and the visit into a town can come before any view of the hero near it."""
    def event(seq, day, kind, subject=None, side=None, won=None, object_kind=None, owner=None, subtype=None, x=None, seen=None):
        return [seq, day, kind, subject, side, won, object_kind, owner, subtype, x, None if x is None else 20, seen]
    battle = lambda seq, day, side: event(seq, day, "battle_start", side=side)  # noqa: E731
    done = lambda seq, day, won: event(seq, day, "battle_complete", won=won)  # noqa: E731
    lost = lambda seq, day, hero, x, seen: event(seq, day, "hero_lost", hero, x=x, seen=seen)  # noqa: E731
    gate = lambda seq, day: event(seq, day, "visit", "t", object_kind=98, owner="opponent", subtype=0, x=30, seen=seq - 1)  # noqa: E731
    away = [[30, 8, "h1", 18, 20]]  # h1 half way and more toward the enemy gate
    cases = [
        # another hero's defended battle earlier that day, before h1 was last seen (frame 43): not h1's
        ("unresolved:loss_without_battle", _trace(away + [[31, 8, "h2", 4, 20]], [battle(40, 9, "defender"), done(41, 9, False),
                                                lost(42, 9, "h2", 4, 39), lost(46, 9, "h1", 18, 43)], [60, 30, []]), None),
        # a battle h1 won after its last sighting did not cost it
        ("unresolved:loss_without_battle", _trace(away, [battle(44, 9, "attacker"), done(45, 9, True), lost(46, 9, "h1", 18, 43)],
                                                  [60, 30, []]), None),
        ("unresolved:ambiguous_battle", _trace(away, [battle(44, 9, "attacker"), done(45, 9, False), battle(46, 9, "defender"),
                                                      done(47, 9, False), lost(48, 9, "h1", 18, 43)], [60, 30, []]), None),
        ("intercepted", _trace(away, [battle(44, 9, "defender"), done(45, 9, False), lost(46, 9, "h1", 18, 43)], [60, 30, []]), None),
        # the engine's own order: the battle starts, a view still shows the hero, its loss, then the battle's end
        ("intercepted", _trace(away, [battle(44, 9, "defender"), lost(46, 9, "h1", 18, 45), done(48, 9, False)], [60, 30, []]), None),
        ("lost_attacking", _trace(away, [battle(44, 9, "attacker"), lost(46, 9, "h1", 18, 45), done(48, 9, False)], [60, 30, []]), None),
        # the capture's visit precedes the first view of h1 at the gate
        ("reached_attacked", _trace([[30, 12, "h1", 20, 20], [51, 13, "h1", 30, 20]], [gate(50, 13)],
                                    [99, 30, [["h1", 30, 20, 98]]]), [50, 13, "unopposed"]),
        # an assault from 13 tiles in one move that cost the hero: never seen near the gate
        ("reached_attacked", _trace([[30, 12, "h1", 17, 20]], [gate(50, 13), battle(51, 13, "attacker"), done(52, 13, False),
                                                               lost(53, 13, "h1", 17, 49)], [99, 30, []]), [50, 13, False]),
        # an assault from beyond half way in one move
        ("reached_attacked", _trace([[30, 12, "h1", 13, 20], [53, 13, "h1", 30, 20]], [gate(50, 13), battle(51, 13, "attacker"),
                                    done(52, 13, True)], [99, 30, [["h1", 30, 20, 98]]]), [50, 13, True]),
        # an unopposed capture, then an unrelated battle that day: the capture stays unopposed
        ("reached_attacked", _trace([[30, 12, "h1", 28, 20]], [gate(50, 13), battle(55, 13, "defender"), done(56, 13, False)],
                                    [99, 30, [["h1", 30, 20, 98]]]), [50, 13, "unopposed"]),
        # another hero's loss recorded between the visit and its battle does not part them
        ("reached_attacked", _trace([[30, 12, "h1", 28, 20], [31, 12, "h2", 4, 20]], [gate(50, 13), lost(51, 13, "h2", 4, 40),
                                    battle(52, 13, "attacker"), done(53, 13, False)], [99, 30, []]), [50, 13, False]),
    ]
    for expected, trace, attack in cases:
        label, details = nullkiller.post_clearance_case(trace, nullkiller.route_cleared_seq(trace, [118, 85]))
        assert (label, details.get("attack")) == (expected, attack), (expected, label, details)
    # A guard that fled or joined (no battle right after its visit) is not beaten by a later battle of the day.
    fled = _trace([], end=[99, 30, []])
    fled["events"] = fled["events"][:3] + [event(18, 5, "visit", "s2", object_kind=54, owner="neutral", subtype=85, x=12, seen=17),
                                           battle(19, 5, "defender"), done(20, 5, True)]
    assert nullkiller.route_cleared_seq(fled, [118, 85]) is None
    started_late = _trace([], end=[99, 30, []])
    started_late["events"][4][1] = 6  # the second guard's battle on another day than its visit
    assert nullkiller.route_cleared_seq(started_late, [118, 85]) is None


def test_the_battle_record_reaches_the_trace_and_leaves_the_rows_unchanged(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"days": 3, "winner": 1, "events": True}))
    (runtime.parent / "AI" / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0EXPLORER_RL_BATTLE_RECORD\0")
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    players = {"red": {"town_gate": [5, 5]}, "blue": {"town_gate": [0, 0]}}
    game_map.with_suffix(".json").write_text(json.dumps({"seed": 1, "analysis": {"width": 36, "players": players}}))
    first, _ = _checkpoints(tmp_path)
    runs = {}
    for name, extra in (("traced", []), ("recorded", ["--battles"])):
        out = tmp_path / name
        nullkiller.main(["--policy", f"a={first}", "--maps", str(game_map), "--seed", "5", "--out", str(out),
                         "--seat-relative", "--workers", "2", "--trace", *extra])
        runs[name] = out
    assert [json.loads((runs[name] / "plan.json").read_text())["spec"]["battles"] for name in ("traced", "recorded")] == [False, True]

    def rows(out):
        return {row["number"]: {key: value for key, value in row.items() if key != "seconds"}
                for row in map(json.loads, (out / "games.jsonl").read_text().splitlines())}

    def traces(out):
        return {trace["number"]: trace for trace in map(json.loads, (out / "traces.jsonl").read_text().splitlines())}
    assert rows(runs["traced"]) == rows(runs["recorded"])  # the policy's games do not change with the record
    plain, recorded = traces(runs["traced"]), traces(runs["recorded"])
    assert all("battles" not in trace for trace in plain.values())
    assert {number: {key: value for key, value in trace.items() if not key.startswith("battles")}
            for number, trace in recorded.items()} == plain
    by_side = {trace["focal"]: trace for trace in recorded.values()}
    for side, battle_side, won in (("red", "attacker", True), ("blue", "defender", False)):
        trace = by_side[side]
        assert [line["kind"] for line in trace["battles"]] == ["start", "end"] and trace["battles_unreadable"] == 0
        battles, problems = nullkiller.join_battles(trace)
        assert problems == [] and len(battles) == 1
        assert (battles[0]["side"], battles[0]["won"], battles[0]["record"]["side"], battles[0]["end"]["won"]) == (
            battle_side, won, battle_side, won)
    assert not (runs["recorded"] / "work").exists()


def test_battles_need_the_trace_and_an_engine_that_records_them(runtime, tmp_path):
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    first, _ = _checkpoints(tmp_path)
    with pytest.raises(SystemExit, match="cannot record battles"):
        nullkiller.main(["--policy", f"a={first}", "--maps", str(game_map), "--seed", "5", "--out", str(tmp_path / "one"),
                         "--trace", "--battles"])
    (runtime.parent / "AI" / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0EXPLORER_RL_BATTLE_RECORD\0")
    from heroes.engine import process
    process.records_battles.cache_clear()
    with pytest.raises(SystemExit, match="give --trace"):
        nullkiller.main(["--policy", f"a={first}", "--maps", str(game_map), "--seed", "5", "--out", str(tmp_path / "two"),
                         "--battles"])
    assert not (tmp_path / "one").exists() and not (tmp_path / "two").exists()
    engine = process.Engine(runtime, tmp_path, game_map, battle_record=True)
    (tmp_path / "Data").mkdir()
    engine.check()  # this engine records battles
    (runtime.parent / "AI" / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0")
    process.records_battles.cache_clear()
    with pytest.raises(RuntimeError, match="cannot record battles"):
        engine.check()


def _start(ordinal, day, side, own=800, other=2400, whole=(1000, 3000), hero="h1", opponent="nk", relation="opponent",
           delivered=True, siege=None):
    """A start line of the battle record for seat 0: its hero ``hero`` of total strength ``own`` against ``other``."""
    seat = {"relation": "self", "army_strength": own, "hero": {"total_strength": own, "army_strength": own}}
    hostile = {"relation": relation, "army_strength": other,
               "hero": {"total_strength": other, "army_strength": other} if relation == "opponent" else None}
    totals = [{"player": player, "towns": 1, "hero_total_strength": strength, "garrison_strength": 0}
              for player, strength in enumerate(whole)]
    return {"kind": "start", "ordinal": ordinal, "delivered": delivered, "player": 0, "day": day, "side": side,
            "siege": siege, "sides": [seat, hostile] if side == "attacker" else [hostile, seat], "totals": totals,
            "handles": [None, hero, None, opponent] if side == "attacker" else [None, opponent, None, hero]}


def _end(ordinal, won):
    return {"kind": "end", "ordinal": ordinal, "won": won, "handles": None}


def test_the_record_joins_the_trace_by_order_and_every_disagreement_is_named():
    def event(seq, day, kind, side=None, won=None, subject=None):
        return [seq, day, kind, subject, side, won, None, None, None, None, None, None]
    events = [event(10, 2, "battle_start", "attacker"), event(11, 2, "battle_complete", won=True),
              event(20, 3, "battle_start", "defender"), event(21, 3, "hero_lost", subject="h1"),
              event(22, 3, "battle_complete", won=False), event(30, 4, "battle_start", "attacker")]  # the game ended in it
    records = [_start(1, 2, "attacker", relation="neutral"), _end(1, True), _start(2, 3, "defender", delivered=False),
               _start(3, 3, "defender"), _end(3, False), _start(4, 4, "attacker")]
    battles, problems = nullkiller.join_battles({"events": events, "battles": records})
    assert problems == []  # the start the engine did not deliver (it was stopping) is no battle of the trace
    assert [(b["start"], b["complete"], b["won"], b["record"]["ordinal"], (b["end"] or {}).get("ordinal")) for b in battles] == [
        (10, 11, True, 1, 1), (20, 22, False, 3, 3), (30, None, None, 4, None)]
    assert nullkiller.join_battles({"events": events}) == ([], ["no_record"])
    cases = {
        "battles: trace 3, record 2": records[:5],
        "#3: day and side 3 defender in the trace, 4 defender in the record": records[:3] + [{**records[3], "day": 4}] + records[4:],
        "#1: won True in the trace, False in the record": [records[0], _end(1, False)] + records[2:],
        "#3: won False in the trace, None in the record": records[:4] + records[5:],
        "#1: start not described (boom)": [{"kind": "start", "ordinal": 1, "delivered": True, "failure": "boom"}] + records[1:],
    }
    for expected, lines in cases.items():
        assert expected in nullkiller.join_battles({"events": events, "battles": lines})[1], expected
    assert nullkiller.join_battles({"events": events, "battles": records, "battles_unreadable": 1})[1] == ["unreadable lines: 1"]


def test_a_loss_is_put_down_to_the_battle_the_record_names_its_hero_in_and_strengths_are_compared():
    battle = {"start": 20, "complete": 22, "record": _start(3, 3, "defender"), "end": _end(3, False)}
    lost = lambda seq, hero: [seq, 3, "hero_lost", hero] + [None] * 8  # noqa: E731
    assert nullkiller.battle_of_loss(lost(21, "h1"), [battle]) is battle
    assert nullkiller.battle_of_loss(lost(21, "h2"), [battle]) is None  # the record names h1
    assert nullkiller.battle_of_loss(lost(23, "h1"), [battle]) is None  # recorded after the battle had completed
    assert nullkiller.battle_of_loss(lost(21, "h1"), [{**battle, "end": _end(3, True)}]) is None  # a battle the seat won
    assert nullkiller.battle_of_loss(lost(21, "h1"), [battle, dict(battle)]) is None  # two candidates: none is named
    named_late = {**battle, "record": {**battle["record"], "handles": [None, "nk", None, None]},
                  "end": {**_end(3, False), "handles": [None, "nk", None, "h1"]}}
    assert nullkiller.battle_of_loss(lost(21, "h1"), [named_late]) is named_late  # a handle given during the battle
    case = lambda **change: nullkiller.strength_case(_start(1, 1, "defender", **change))  # noqa: E731
    assert case() == ("outgrown", {"local": 3.0, "army": 3.0, "whole": 2.4, "players": 3.0})
    assert case(other=1200, whole=(2000, 3000))[0] == "outnumbered_locally"
    assert case(other=600)[0] == "not_outmatched"
    record = _start(1, 1, "defender")
    record["totals"][0]["hero_total_strength"] = None  # a hero whose total strength the engine could not give
    assert nullkiller.strength_case(record)[0] is None
    assert [nullkiller.opponent_kind(_start(1, 1, "attacker", **change)) for change in (
        {}, {"relation": "neutral"}, {"siege": {"town": 5, "fort_level": 1}})] == ["hero", "neutral", "siege"]


def _intercepted(number, own=800, other=2400, whole=(1000, 3000), named="h1"):
    """A trace with the route cleared at frame 20, then h1 half way and intercepted on day 9 by Nullkiller's hero."""
    trace = _trace([[30, 8, "h1", 18, 20]],
                   [[40, 9, "battle_start", None, "defender"] + [None] * 7, [42, 9, "hero_lost", "h1"] + [None] * 5 + [18, 20, 30],
                    [44, 9, "battle_complete", None, None, False] + [None] * 6], [60, 30, []])
    trace["seen"] = [[35, 8, "nk", 20, 20]]
    trace["battles"] = [_start(1, 2, "attacker", relation="neutral"), _end(1, True), _start(2, 5, "attacker", relation="neutral"),
                        _end(2, True), _start(3, 9, "defender", own=own, other=other, whole=whole, hero=named), _end(3, False)]
    trace["battles"] += [_day(day, *whole) for day in nullkiller.PARITY_DAYS]
    return {"number": number, **trace}


def _day(day, seat, other, player=0):
    """A start-of-day line of the battle record: the seat's whole army ``seat``, Nullkiller's ``other``."""
    totals = [{"player": player, "towns": 1, "hero_total_strength": seat, "garrison_strength": 0},
              {"player": 1 - player, "towns": 1, "hero_total_strength": other, "garrison_strength": 0}]
    return {"kind": "day", "player": player, "day": day, "first_player": 0, "totals": totals}


def test_the_fatal_battles_after_the_clearance():
    trace = _intercepted(1)
    battles, problems = nullkiller.join_battles(trace)
    assert problems == []
    losses = nullkiller.fatal_battles(trace, nullkiller.route_cleared_seq(trace, [118, 85]), battles)
    assert len(losses) == 1
    loss = losses[0]
    assert (loss["hero"], loss["loss"], loss["where"], loss["opponent"], loss["case"]) == ("h1", [42, 9, 18, 20], "way", "hero", "outgrown")
    assert (loss["opponent_handle"], loss["seen_before"], loss["battle"]["start"]) == ("nk", 35, 40)
    unnamed = _intercepted(2, named="h9")  # the record names another hero: the loss has no battle
    assert nullkiller.fatal_battles(unnamed, 20, nullkiller.join_battles(unnamed)[0])[0]["battle"] is None


def _run_folder(out, traces, turned=(), day=30):
    """A finished run of the tool with these traces, one usual game each (or the turned policy's, by number), each
    lost on ``day``."""
    out.mkdir()
    jobs = [{"number": trace["number"], "policy": "turned" if trace["number"] in turned else "usual", "focal": "red",
             "map": "m.vmap"} for trace in traces]
    (out / "plan.json").write_text(json.dumps({"spec": {"trace": True, "battles": True, "turned": ["turned"]}, "jobs": jobs}))
    (out / "games.jsonl").write_text("".join(json.dumps({**job, "result": "loss", "day": day, "turned": job["number"] in turned,
                                                         "opponent_turns": {"turns": 9, "refused": 0}}) + "\n" for job in jobs))
    (out / "traces.jsonl").write_text("".join(json.dumps(trace) + "\n" for trace in traces))
    (out / "summary.json").write_text("{}")
    return out


def test_the_battle_report_reads_the_primary_set(tmp_path):
    import battle_report
    maps = tmp_path / "maps"
    maps.mkdir()
    (maps / "m.json").write_text(json.dumps({"analysis": {"route_between_towns": {"stacks": [{"creature": "a"}, {"creature": "b"}]}}}))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps({"a": 118, "b": 85}))

    def run(name, traces):
        return _run_folder(tmp_path / name, traces)
    lines = []
    games = [_intercepted(number) for number in range(1, 12)] + [_intercepted(12, named="h9")]
    code, data = battle_report.report([run("good", games)], maps, json.loads(ids.read_text()), out=lines.append)
    assert code == 0 and data["invalid"] == [] and data["excluded"] == []
    assert data["reading"] == "army growth before advancing (outgrown 11/11)", "\n".join(lines)
    assert "  hero    " + "".join(f"{cell:>14}" for cell in ("0/0", "0/0", "0/0", "0/0", "0/12", "0/0")) in lines
    assert [item["start"] is None for item in data["losses"]].count(True) == 1 and len(data["losses"]) == 12
    assert any(line.endswith("11 resolved, 1 unresolved") for line in lines)  # the record named another hero
    few = battle_report.report([run("few", games[:3])], maps, json.loads(ids.read_text()), out=lines.append)[1]["reading"]
    assert few == "too few to read: 3 resolved battles"
    unrecorded = games[:11] + [{key: value for key, value in games[11].items() if key != "battles"}]
    code, data = battle_report.report([run("bad", unrecorded)], maps, json.loads(ids.read_text()), out=lines.append)
    assert code == 2 and any("without the engine's battle record" in line for line in data["invalid"])



def test_the_smoke_check_needs_every_game_joined_and_a_turned_game(tmp_path):
    import battle_report
    games = [_intercepted(1), _intercepted(2)]
    lines = []
    assert battle_report.smoke(_run_folder(tmp_path / "good", games, turned={2}), out=lines.append)
    assert lines[-1].endswith("battles joined 6, with both players' totals 6, with every figure 6, days measured 6, "
                              "missing 0, without a figure 0, irregular day lines 0: passed")
    assert not battle_report.smoke(_run_folder(tmp_path / "unturned", games), out=lines.append)
    broken = [games[0], {**games[1], "battles": games[1]["battles"][:4]}]  # the record lacks the third battle
    assert not battle_report.smoke(_run_folder(tmp_path / "broken", broken, turned={2}), out=lines.append)
    assert "battles: trace 3, record 2" in lines[-1]
    townless = [{**game, "battles": [{**line, "totals": [{**item, "towns": 0} for item in line.get("totals", ())]}
                                     for line in game["battles"]]} for game in games]
    assert not battle_report.smoke(_run_folder(tmp_path / "townless", townless, turned={2}), out=lines.append)
    no_day_14 = [games[0], {**games[1], "battles": [line for line in games[1]["battles"] if line.get("day") != 14
                                                     or line["kind"] != "day"]}]
    assert not battle_report.smoke(_run_folder(tmp_path / "no-day-14", no_day_14, turned={2}), out=lines.append)
    assert "missing 1," in lines[-1]  # the game went on to day 30 without its day-14 line
    assert battle_report.smoke(_run_folder(tmp_path / "short", no_day_14, turned={2}, day=10), out=lines.append)
    twice = [games[0], {**games[1], "battles": games[1]["battles"] + [_day(7, 1000, 3000)]}]  # day 7 written twice
    assert not battle_report.smoke(_run_folder(tmp_path / "twice", twice, turned={2}), out=lines.append)
    assert lines[-1].endswith("irregular day lines 1: NOT passed")
    other_seat = [games[0], {**games[1], "battles": games[1]["battles"][:-1] + [_day(28, 1000, 3000, player=1)]}]
    assert not battle_report.smoke(_run_folder(tmp_path / "other-seat", other_seat, turned={2}), out=lines.append)
    dayless = [{**game, "battles": [line for line in game["battles"] if line["kind"] != "day"]} for game in games]
    assert not battle_report.smoke(_run_folder(tmp_path / "all-early", dayless, turned={2}, day=5), out=lines.append)
    assert "days measured 0," in lines[-1]  # nothing reached day 7: the day record went untested
    assert battle_report.main(["--smoke", str(tmp_path / "good")]) == 0
    assert battle_report.main(["--smoke", str(tmp_path / "broken")]) == 1



def test_the_record_measures_both_armies_at_the_start_of_days_7_14_and_28(runtime, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"days": 15, "winner": 1}))
    (runtime.parent / "AI" / "libExplorerRL.dylib").write_bytes(b"\0EXPLORER_RL_MIRROR_\0EXPLORER_RL_BATTLE_RECORD\0")
    game_map = _vmap(tmp_path / "map.vmap", 4, 31)
    first, _ = _checkpoints(tmp_path)
    out = tmp_path / "bench"
    nullkiller.main(["--policy", f"a={first}", "--maps", str(game_map), "--seed", "5", "--out", str(out), "--workers", "2",
                     "--trace", "--battles"])
    rows = {row["number"]: row for row in map(json.loads, (out / "games.jsonl").read_text().splitlines())}
    seen = set()
    for trace in map(json.loads, (out / "traces.jsonl").read_text().splitlines()):
        row = rows[trace["number"]]
        assert [line["day"] for line in trace["battles"] if line["kind"] == "day"] == [7, 14]  # the game ended on day 15
        outcome = {day: nullkiller.parity_outcome(row, trace, day) for day in nullkiller.PARITY_DAYS}
        # The scripted armies: red 1100 + 100 a day, blue 900 + 150 a day; blue wins on day 15.
        red = row["focal"] == "red"
        assert outcome[7][0] == ("behind" if red else "ahead") and outcome[7][1] == pytest.approx(1950 / 1800 if red else 1800 / 1950)
        assert outcome[14][0] == ("behind" if red else "ahead") and outcome[14][1] == pytest.approx(3000 / 2500 if red else 2500 / 3000)
        assert outcome[28] == (("lost_before" if red else "won_before"), None)  # an early result, never a measurement
        seen.add(row["focal"])
    assert seen == {"red", "blue"}


def test_parity_outcomes_keep_early_results_cutoffs_and_missing_lines_apart():
    trace = {"battles": [_day(7, 1000, 800), _day(14, 1000, 1500), _day(28, 0, 10)]}
    row = {"result": "loss", "day": 40}
    assert nullkiller.parity_outcome(row, trace, 7) == ("ahead", 0.8)
    assert nullkiller.parity_outcome(row, trace, 14) == ("behind", 1.5)
    assert nullkiller.parity_outcome(row, trace, 28) == ("behind", math.inf)  # a seat with no army left at all
    assert nullkiller.parity_outcome({"result": "loss", "day": 14}, trace, 14) == ("behind", 1.5)  # measured, then lost that day
    assert nullkiller.parity_outcome(row, {"battles": [_day(7, 1000, 800, player=1)]}, 7) == ("ahead", 0.8)  # blue's seat
    for result, expected in (("win", "won_before"), ("loss", "lost_before"), ("cutoff", "cut_before")):
        assert nullkiller.parity_outcome({"result": result, "day": 10}, {"battles": []}, 14) == (expected, None)
        assert nullkiller.parity_outcome({"result": result, "day": 14}, {"battles": []}, 14) == (expected, None)  # as it began
    assert nullkiller.parity_outcome({"result": "loss", "day": 15}, {"battles": []}, 14) == ("missing", None)
    assert nullkiller.parity_outcome({"result": "loss", "day": 15}, {}, 14) == ("missing", None)  # no record at all
    assert nullkiller.parity_outcome({"result": "failed", "day": 40}, trace, 7) == ("failed", None)
    failed_line = {"kind": "day", "player": 0, "day": 7, "first_player": 0, "failure": "boom"}
    assert nullkiller.parity_outcome(row, {"battles": [failed_line]}, 7) == ("no_figure", None)
    assert set(nullkiller.PARITY_OUTCOMES) == {"ahead", "behind", "won_before", "lost_before", "cut_before", "failed",
                                               "missing", "no_figure"}


def test_the_parity_comparison_pairs_map_sides_and_counts_early_defeats_as_failures():
    import battle_report

    def game(map_name, policy, outcome, turned=False):
        return {"run": 0, "map": map_name, "focal": "red", "policy": policy, "turned": turned,
                "parity": {day: [outcome, None] for day in nullkiller.PARITY_DAYS}}
    games = [game("m1", "old", "behind"), game("m1", "new", "ahead"),
             game("m2", "old", "lost_before"), game("m2", "new", "won_before"),  # an early defeat fails, an early win succeeds
             game("m3", "old", "ahead"), game("m3", "new", "ahead"),
             game("m4", "old", "behind"), game("m4", "new", "missing"),  # a missing line is no measurement
             game("m5", "old", "cut_before"), game("m5", "new", "behind")]  # a cutoff is neither
    assert dict(battle_report.parity_pairs(games, "old", "new", 14)["all"]) == {"new better": 2, "same": 1, "left out": 2}
    assert battle_report.sign_test(5, 0) == pytest.approx(0.0625) and battle_report.sign_test(3, 3) == 1.0
    assert battle_report.sign_test(0, 0) is None
    turned = [game("m1", "usual", "behind"), game("m1", "turned", "ahead", turned=True),
              game("m2", "usual", "behind"), game("m2", "turned", "behind")]  # the same setup as the usual game
    split = battle_report.parity_pairs(turned, "usual", "turned", 7, turned_policies={"turned"})
    assert dict(split["turned"]) == {"turned better": 1} and dict(split["same setup"]) == {"same": 1}
    lines = []
    battle_report.parity_table(games, lines.append)
    assert "  new (5 games)" in lines
    assert any(line.startswith("    day 14: ahead 2, behind 1, won before 1, lost before 0, cut before 0, failed 0, "
                               "missing 1, no figure 0 | at or above parity 3/4") for line in lines)
