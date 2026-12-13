"""The whole loop against the scripted engine: play, update, save, resume."""
from dataclasses import replace
import fcntl
import io
import json
import os
import signal
import time

import pytest

from heroes import checkpoint
from heroes.actor import Job
from heroes.config import Config
from heroes.__main__ import main
from heroes.model.policy import weights_sha256
from heroes.train import Log, Pool, train
from test_checkpoint import write_legacy


@pytest.fixture
def config(fake_engine, tmp_path):
    engine = fake_engine(days=3)
    return Config(vcmi=engine.binary, game_data=engine.data, game_map=engine.game_map, state=tmp_path / "state",
                  legacy=tmp_path / "legacy", workers=2, games_per_update=2, backend="torch")


def _log(config):
    return [json.loads(line) for line in (config.state / "log.jsonl").read_text().splitlines()]


def test_training_plays_updates_saves_and_resumes(config):
    with pytest.raises(SystemExit, match="--fresh"):
        train(config, 2, out=io.StringIO())  # nothing to continue from
    out = io.StringIO()
    state = train(config, 4, fresh=True, out=out)
    assert state.progress["updates"] == 2 and state.progress["games"] == 4
    assert state.progress["decisions"] == 12 and state.progress["optimizer_steps"] == 2
    assert sorted(path.name for path in (config.state / "checkpoints").iterdir()) == [
        "update-000000.pt", "update-000001.pt", "update-000002.pt"]
    records = _log(config)
    games = [record for record in records if record["event"] == "game"]
    assert [record["event"] for record in records].count("update") == 2
    assert sorted(record["number"] for record in games) == [1, 2, 3, 4]
    assert {record["status"] for record in games} == {"completed"}
    assert {record["learner"] for record in games} == {"red", "blue"}  # the learner's seat alternates
    assert [record["update"] for record in sorted(games, key=lambda record: record["number"])] == [1, 1, 2, 2]
    assert not any((config.state / "games").iterdir())  # game folders are deleted once read
    assert "update 2 saved" in out.getvalue()

    # A second run continues from the saved state: same weights, next game numbers, next update.
    assert weights_sha256(checkpoint.load_model(checkpoint.latest(config.state))) == weights_sha256(state.model)
    resumed = train(config, 2, out=io.StringIO())
    assert resumed.progress["updates"] == 3 and resumed.progress["games"] == 6
    assert weights_sha256(resumed.model) != weights_sha256(state.model)
    assert [record["number"] for record in _log(config) if record["event"] == "game"][-2:] in ([5, 6], [6, 5])


def test_training_continues_from_the_previous_pipelines_checkpoint(config):
    original = write_legacy(config.legacy, updates=1784)
    state = train(config, 2, out=io.StringIO())
    assert state.origin == "legacy checkpoint update-001784"
    assert state.progress == {"updates": 1785, "games": 9824, "decisions": 12926536, "optimizer_steps": 406885}
    # The imported state was saved untouched as this folder's first checkpoint.
    imported = checkpoint.load_model(config.state / "checkpoints" / "update-001784.pt")
    assert weights_sha256(imported) == weights_sha256(original.model)
    assert [record["number"] for record in _log(config) if record["event"] == "game"] in ([9823, 9824], [9824, 9823])


def test_a_state_folder_that_lost_its_pointer_is_not_started_over(config):
    # A first save that was cut short left only its own file; that run simply starts again.
    checkpoint.save(config.state, checkpoint.fresh(learning_rate=3e-4))
    (config.state / "latest.json").unlink()
    train(replace(config, keep_game_files=True), 2, fresh=True, out=io.StringIO())
    kept = sorted(folder.name for folder in (config.state / "kept-games").iterdir())
    assert kept == ["game-0000001", "game-0000002"]

    # Later checkpoints without the pointer are someone's training: refuse, change nothing.
    (config.state / "latest.json").unlink()
    before = {path.name: path.read_bytes() for path in (config.state / "checkpoints").iterdir()}
    with pytest.raises(SystemExit, match="update-000001.pt but no latest.json"):
        train(config, 2, fresh=True, out=io.StringIO())
    assert {path.name: path.read_bytes() for path in (config.state / "checkpoints").iterdir()} == before
    assert not (config.state / "latest.json").exists()

    # Naming the newest checkpoint again is enough to continue. Kept game folders are left alone.
    (config.state / "latest.json").write_text('{"checkpoint": "checkpoints/update-000001.pt"}')
    assert train(config, 2, out=io.StringIO()).progress["updates"] == 2
    assert sorted(folder.name for folder in (config.state / "kept-games").iterdir()) == kept
    assert not any((config.state / "games").iterdir())


def test_check_reports_the_start_and_writes_nothing(config, capsys):
    paths = ["--state", str(config.state), "--legacy", str(config.legacy), "--vcmi", str(config.vcmi),
             "--game-data", str(config.game_data), "--backend", "torch"]
    with pytest.raises(SystemExit, match="--fresh"):
        main(["check", *paths])
    write_legacy(config.legacy, updates=1784)
    main(["check", *paths])
    report = capsys.readouterr().out
    assert "starts from legacy checkpoint update-001784" in report and "'updates': 1784" in report
    assert not config.state.exists()
    with pytest.raises(SystemExit) as refused:
        main(["train", "2", "--workers", "0", *paths])
    assert refused.value.code == 2 and not config.state.exists()
    for bad in (["--learning-rate", "0"], ["--windows-per-minibatch", "4", "--windows-per-game", "3"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, *paths])
        assert refused.value.code == 2 and not config.state.exists()


def test_the_minibatch_settings_reach_the_update_and_the_log(config):
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--learning-rate", "8.5e-4",
          "--windows-per-minibatch", "4", "--windows-per-game", "2",
          "--state", str(config.state), "--legacy", str(config.legacy), "--vcmi", str(config.vcmi),
          "--game-data", str(config.game_data), "--backend", "torch"])
    records = _log(config)
    assert records[0]["event"] == "start" and records[0]["ppo"]["learning_rate"] == 8.5e-4
    assert (records[0]["ppo"]["windows_per_minibatch"], records[0]["ppo"]["windows_per_game"]) == (4, 2)
    update = next(record for record in records if record["event"] == "update")
    assert (update["samples"], update["optimizer_steps"]) == (6, 1)  # two games of one window each
    # The rate is the one the optimizer steps with, also after the checkpoint is read back.
    from heroes.train import restore
    faster = replace(config, ppo=replace(config.ppo, learning_rate=8.5e-4))
    assert [restore(item).optimizer.param_groups[0]["lr"] for item in (config, faster)] == [3e-4, 8.5e-4]


def test_the_day_discount_reaches_the_update_and_the_log(config):
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--day-discount", "0.98",
          "--day-lambda", "0.9", "--win-discount", "0.99", "--state", str(config.state), "--legacy", str(config.legacy),
          "--vcmi", str(config.vcmi), "--game-data", str(config.game_data), "--backend", "torch"])
    records = _log(config)
    assert (records[0]["ppo"]["day_discount"], records[0]["ppo"]["day_lambda"], records[0]["ppo"]["win_discount"]) == \
        (0.98, 0.9, 0.99)
    update = next(record for record in records if record["event"] == "update")
    # The update's record carries the readout of the values it started from (heroes.learner.ppo.value_readout).
    assert update["value_readout"]["decisions"] == update["trajectory_samples"] and "explained" in update["value_readout"]
    for bad in (["--day-discount", "0"], ["--day-discount", "1.5"], ["--day-lambda", "-0.1"], ["--win-discount", "0"],
                ["--win-discount", "1.01"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(config.state.with_name("unused"))])
        assert refused.value.code == 2


def test_the_step_size_follows_the_measured_kl():
    from heroes.learner.ppo import PPOConfig
    from heroes.train import step_size
    band = Config(ppo=PPOConfig(learning_rate=1e-3), kl_band=(0.002, 0.006), kl_factor=1.5)
    assert step_size(replace(band, kl_band=()), {"learning_rate": 5e-3, "approximate_kl": 0.0}) == 1e-3
    assert step_size(band, {"updates": 7}) == 1e-3  # a checkpoint made without the band
    assert step_size(band, {"learning_rate": 2e-3, "approximate_kl": 0.001}) == pytest.approx(3e-3)  # below: farther
    assert step_size(band, {"learning_rate": 3e-3, "approximate_kl": 0.002}) == 3e-3  # inside, ends included
    assert step_size(band, {"learning_rate": 3e-3, "approximate_kl": 0.006}) == 3e-3
    assert step_size(band, {"learning_rate": 3e-3, "approximate_kl": 0.01}) == pytest.approx(2e-3)  # above: less far
    assert step_size(band, {"learning_rate": 9e-3, "approximate_kl": 0.0}) == pytest.approx(1e-2)  # ten times at most
    assert step_size(band, {"learning_rate": 1.2e-4, "approximate_kl": 0.5}) == pytest.approx(1e-4)  # a tenth at least
    assert step_size(band, {"learning_rate": 3e-3, "approximate_kl": float("nan")}) == 1e-3


def test_the_kl_band_carries_the_step_size_from_update_to_update_and_run_to_run(config):
    arguments = ["--games-per-update", "2", "--workers", "2", "--learning-rate", "1e-3", "--state", str(config.state),
                 "--legacy", str(config.legacy), "--vcmi", str(config.vcmi), "--game-data", str(config.game_data),
                 "--backend", "torch"]
    main(["train", "6", "--fresh", "--kl-band", "0.002,0.006", "--kl-factor", "2", *arguments])
    records = _log(config)
    assert (records[0]["kl_band"], records[0]["kl_factor"]) == ([0.002, 0.006], 2.0)
    updates = [record for record in records if record["event"] == "update"]
    # The scripted games leave the policy one choice a decision, so no update moves it: every KL is below the band
    # and each update steps twice as far as the one before it.
    assert all(record["approximate_kl"] < 0.002 for record in updates)
    assert [record["learning_rate"] for record in updates] == pytest.approx([1e-3, 2e-3, 4e-3])
    progress = checkpoint.load(checkpoint.latest(config.state), learning_rate=1e-3).progress
    assert progress["learning_rate"] == pytest.approx(4e-3) and progress["approximate_kl"] < 0.002
    # A later run goes on from what the checkpoint kept, up to ten times --learning-rate.
    main(["train", "4", "--kl-band", "0.002,0.006", "--kl-factor", "2", *arguments])
    updates = [record for record in _log(config) if record["event"] == "update"]
    assert [record["learning_rate"] for record in updates[3:]] == pytest.approx([8e-3, 1e-2])
    # Without the band every update steps with --learning-rate, and the checkpoint keeps no rate.
    main(["train", "2", *arguments])
    assert [record for record in _log(config) if record["event"] == "update"][-1]["learning_rate"] == 1e-3
    assert "learning_rate" not in checkpoint.load(checkpoint.latest(config.state), learning_rate=1e-3).progress
    assert (Config().kl_band, Config().kl_factor) == ((), 1.5)
    for bad in (["--kl-band", "0.006,0.002"], ["--kl-band", "0,0.1"], ["--kl-band", "0.1"], ["--kl-band", "a,b"],
                ["--kl-band", "0.002,0.006", "--kl-factor", "1"], ["--kl-factor", "2"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(config.state.with_name("unused"))])
        assert refused.value.code == 2


def test_clipping_the_value_head_apart_reaches_the_update_and_the_log(config):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("the MLX update needs an Apple GPU")
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--games-per-minibatch", "1",
                 "--legacy", str(config.legacy), "--vcmi", str(config.vcmi), "--game-data", str(config.game_data),
                 "--backend", "mlx"]
    main([*arguments, "--state", str(config.state)])
    apart = replace(config, state=config.state.with_name("apart"))
    main([*arguments, "--clip-apart", "--state", str(apart.state)])
    plain, parted = _log(config), _log(apart)
    assert (plain[0]["ppo"]["clip_apart"], parted[0]["ppo"]["clip_apart"]) == (False, True)
    plain, parted = (next(record for record in records if record["event"] == "update") for records in (plain, parted))
    assert "clip_groups" not in plain and len(parted["clip_groups"]) == len(parted["steps"]) == 2
    # These scripted games leave the policy one choice a decision, so only the value head has a gradient.
    for (rest, head), step in zip(parted["clip_groups"], parted["steps"]):
        assert rest >= 0 and head > 0 and (rest ** 2 + head ** 2) ** 0.5 == pytest.approx(step[-1], rel=1e-4)


def test_the_step_kl_stop_and_the_adam_update_limit_reach_the_update_and_the_log(config):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("the MLX update needs an Apple GPU")
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--games-per-minibatch", "1",
                 "--legacy", str(config.legacy), "--vcmi", str(config.vcmi), "--game-data", str(config.game_data),
                 "--backend", "mlx"]
    main([*arguments, "--step-kl-stop", "0.03", "--adam-update-limit", "1", "--state", str(config.state)])
    records = _log(config)
    assert (records[0]["ppo"]["step_kl_stop"], records[0]["ppo"]["adam_update_limit"]) == (0.03, 1.0)
    update = next(record for record in records if record["event"] == "update")
    # These scripted games leave the policy one choice a decision, so no step's KL reaches the stop.
    assert "stopped" not in update and len(update["adam_caps"]) == update["optimizer_steps"] == 2
    for bad in (["--step-kl-stop", "0"], ["--adam-update-limit", "-1"], ["--step-kl-stop", "0.03", "--backend", "torch"],
                ["--adam-update-limit", "1", "--backend", "torch"],
                ["--adam-update-limit", "1", "--windows-per-minibatch", "2"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(config.state.with_name("unused"))])
        assert refused.value.code == 2


def test_the_tour_rule_trains_on_python_seats_and_reaches_the_log(config):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("the MLX update needs an Apple GPU")
    from heroes.game import guard
    # The MLX update by whole games would play on native seats; with the tour the Python seats play (native.seat
    # refuses the rule, so a game played on them would fail).
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--games-per-minibatch", "1",
          "--legacy", str(config.legacy), "--vcmi", str(config.vcmi), "--game-data", str(config.game_data),
          "--backend", "mlx", "--reorders", "2", "--useful-windows", "--tour", "--state", str(config.state)])
    records = _log(config)
    assert records[0]["guard"] == guard.version(reorders=2, useful_windows=True, tour=True)
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and all(game["status"] != "failed" for game in games)
    # The fake engine's seats own no town: nothing is walked, and the count says so.
    assert all(game["tour_steps"] == {"red": 0, "blue": 0} for game in games)
    assert any(record["event"] == "update" for record in records)


def test_the_targets_rule_trains_on_python_seats_and_reaches_the_log(config):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("the MLX update needs an Apple GPU")
    from heroes.game import guard
    # As the tour, the targets rule is played by the Python seats (native.seat refuses it).
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--games-per-minibatch", "1",
          "--legacy", str(config.legacy), "--vcmi", str(config.vcmi), "--game-data", str(config.game_data),
          "--backend", "mlx", "--reorders", "2", "--useful-windows", "--tour", "--targets",
          "--state", str(config.state)])
    records = _log(config)
    assert records[0]["guard"] == guard.version(reorders=2, useful_windows=True, tour=True, targets=True)
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and all(game["status"] != "failed" for game in games)
    assert any(record["event"] == "update" for record in records)


@pytest.mark.parametrize("option, form", [(["--restless"], 1), (["--restless", "2"], 2)])
def test_the_restless_rule_trains_on_python_seats_and_reaches_the_log(config, option, form):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("the MLX update needs an Apple GPU")
    from heroes.game import guard
    # As the tour and the targets rule, the restless rule is played by the Python seats (native.seat refuses it).
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--games-per-minibatch", "1",
          "--legacy", str(config.legacy), "--vcmi", str(config.vcmi), "--game-data", str(config.game_data),
          "--backend", "mlx", "--reorders", "2", "--useful-windows", "--tour", "--targets", *option,
          "--state", str(config.state)])
    records = _log(config)
    assert records[0]["guard"] == guard.version(reorders=2, useful_windows=True, tour=True, targets=True,
                                                restless=form)
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and all(game["status"] != "failed" for game in games)
    assert any(record["event"] == "update" for record in records)


def test_a_frozen_opponent_plays_the_other_seat_and_is_not_trained_on_in_a_draw(fake_engine, tmp_path, monkeypatch):
    from heroes import actor
    from heroes.engine.env import Env, Limits
    from heroes.game import guard
    learner = checkpoint.fresh(learning_rate=3e-4).model.eval()
    frozen = checkpoint.fresh(learning_rate=3e-4).model.eval()
    monkeypatch.setattr(actor, "TRAINING_DAY_LIMIT", 3)  # the training deadline, reached on a short scripted game

    def draw(seat, learner_only):
        env = Env(fake_engine(end="endless"), Limits(max_days=3))
        try:
            players = (learner, frozen) if seat == 0 else (frozen, learner)
            return actor.play(env, players, Job(seat + 1, 7, seat, (1, 2)), tmp_path / f"draw-{seat}-{learner_only}",
                              guard=guard.VERSION, learner_only=learner_only)
        finally:
            env.close()

    for seat in (0, 1):  # the learner plays either colour; both seats decide
        game = draw(seat, True)
        assert (game.status, game.reason) == ("truncated", "game_day_limit") and all(game.choices)
        assert game.trajectory is not None and game.other is None and len(game.trajectories) == 1
    # The same pair as self-play: a 365-day draw trains both seats.
    assert draw(0, False).other is not None


def test_the_frozen_opponent_reaches_the_actors_and_the_log(config, tmp_path):
    first = train(replace(config, state=tmp_path / "first"), 2, fresh=True, out=io.StringIO())
    frozen = checkpoint.latest(tmp_path / "first")
    base = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--state", str(config.state),
            "--legacy", str(config.legacy), "--vcmi", str(config.vcmi), "--game-data", str(config.game_data),
            "--backend", "torch"]
    for wrong in (["--frozen-opponent", str(tmp_path / "missing.pt")],
                  ["--frozen-opponent", str(frozen), "--both-seats"],
                  ["--frozen-opponent", str(frozen), "--opponent", "nullkiller"]):
        with pytest.raises(SystemExit):
            main(base + wrong)
    assert not (config.state / "log.jsonl").exists()
    main(base + ["--frozen-opponent", str(frozen)])
    records = _log(config)
    assert records[0]["frozen_opponent"] == str(frozen.resolve())
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and {game["learner"] for game in games} == {"red", "blue"}
    expected = weights_sha256(checkpoint.load_model(frozen))
    assert expected == weights_sha256(first.model)
    for game in games:
        assert game["opponent_weights"] == expected and set(game["training_rewards"]) == {game["learner"]}
    assert any(record["event"] == "update" for record in records)
    # Without the option the log names no frozen opponent and no game carries one.
    assert Config().frozen_opponent is None


def test_mirror_blue_reaches_the_engine_and_the_log(config):
    from pathlib import Path
    from heroes.engine import process
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--mirror-blue", "--state",
                 str(config.state), "--legacy", str(config.legacy), "--vcmi", str(config.vcmi), "--game-data",
                 str(config.game_data), "--backend", "torch"]
    with pytest.raises(RuntimeError, match="cannot mirror"):  # refused before any game
        main(arguments)
    assert not (config.state / "log.jsonl").exists()
    plugins = Path(config.vcmi).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_MIRROR_")
    process.mirrors.cache_clear()
    main(arguments)
    records = _log(config)
    assert records[0]["mirror_blue"] is True
    assert any(record["event"] == "update" for record in records)
    assert Config().mirror_blue is False and Config().engine().mirrored == ()


def test_seat_relative_reaches_the_engine_and_the_log_and_excludes_mirror_blue(config, capsys):
    from pathlib import Path
    from heroes.engine import process
    base = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--state", str(config.state),
            "--legacy", str(config.legacy), "--vcmi", str(config.vcmi), "--game-data", str(config.game_data),
            "--backend", "torch"]
    with pytest.raises(SystemExit) as refused:
        main([*base, "--seat-relative", "--mirror-blue"])
    assert refused.value.code == 2 and "not both" in capsys.readouterr().err
    plugins = Path(config.vcmi).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_MIRROR_")
    process.mirrors.cache_clear()
    main([*base, "--seat-relative"])
    records = _log(config)
    assert records[0]["seat_relative"] is True and records[0]["mirror_blue"] is False
    assert any(record["event"] == "update" for record in records)
    assert Config().seat_relative is False and Config().engine().seat_relative is False


def test_both_seats_of_a_game_are_trained_on(config, play_fake, fake_engine, tmp_path):
    from heroes import actor
    from heroes.engine.env import Env
    from heroes.game import guard
    env = Env(fake_engine(days=3, winner=1))
    try:
        game = actor.play(env, play_fake.model, Job(1, 7, 0, (1, 2)), tmp_path / "both", guard=guard.VERSION,
                          both_seats=True)
    finally:
        env.close()
    assert len(game.trajectories) == 2 and (game.trajectory.reward, game.other.reward) == (-1, 1)
    assert len(game.trajectory.decisions) == len(game.other.decisions) == 3
    assert play_fake(days=3).other is None  # one seat unless asked
    fake_engine(days=3)
    state = train(replace(config, both_seats=True), 2, fresh=True, out=io.StringIO())
    records = _log(config)
    assert records[0]["both_seats"] is True
    assert [record["samples"] for record in records if record["event"] == "game"] == [6, 6]
    assert state.progress["games"] == 2 and state.progress["decisions"] == 12


def test_with_both_seats_a_game_counts_when_either_seat_has_a_trajectory(config, play_fake, fake_engine, tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perf"))
    from profile_game import digest
    from heroes import actor
    from heroes.engine.env import Env, Limits
    from heroes.game import guard
    count = iter(range(100))

    def play(learner, both_seats):
        # Stopped at red's decision of day 2. Red finished one action and saw what followed it;
        # blue's one action has no decision after it, so blue gives no trajectory.
        env = Env(fake_engine(days=4), Limits(max_days=1))
        try:
            return actor.play(env, play_fake.model, Job(5, 7, learner, (1, 2)), tmp_path / f"either-{next(count)}",
                              guard=guard.VERSION, both_seats=both_seats)
        finally:
            env.close()

    as_red, as_blue = play(0, True), play(1, True)
    for game in (as_red, as_blue):
        assert (game.status, game.reason, game.choices) == ("truncated", "game_day_limit", (1, 1))
        assert len(game.trajectories) == 1 and game.detail == "blue: this seat completed no action"
    # Red's trajectory stays red's: it is the learner's in one game and the opponent's in the other.
    assert as_red.other is None and as_blue.trajectory is None
    assert as_red.trajectory.actions == as_blue.other.actions and len(as_red.trajectory.decisions) == 1
    assert (digest(actor.compile_recipe(play_fake.model, as_red.trajectory))
            == digest(actor.compile_recipe(play_fake.model, as_blue.other)))
    # With one seat the rule is what it was: a learner without a trajectory is a failed game.
    alone = play(1, False)
    assert (alone.status, alone.reason, alone.detail, alone.trajectories) == (
        "failed", "unusable_trajectory", "this seat completed no action", ())
    assert play(0, False).status == "truncated"

    # The training loop takes such games: every second one has blue as its learner.
    fake_engine(days=4)
    state = train(replace(config, both_seats=True, limits=Limits(max_days=1)), 2, fresh=True, out=io.StringIO())
    records = _log(config)
    games = [record for record in records if record["event"] == "game"]
    assert [(record["number"], record["learner"], record["status"], record["samples"]) for record in sorted(
        games, key=lambda record: record["number"])] == [(1, "blue", "truncated", 1), (2, "red", "truncated", 1)]
    update = next(record for record in records if record["event"] == "update")
    assert (update["games"], update["truncated"], update["failed"], update["samples"]) == (2, 2, 0, 2)
    assert state.progress["games"] == 2 and state.progress["decisions"] == 2


def test_the_next_batch_is_begun_while_the_update_runs(config):
    def order(play_during_update, state):
        train(replace(config, state=state, play_during_update=play_during_update), 6, fresh=True, out=io.StringIO())
        records = [json.loads(line) for line in (state / "log.jsonl").read_text().splitlines()]
        games = [record for record in records if record["event"] == "game"]
        assert sorted(record["number"] for record in games) == [1, 2, 3, 4, 5, 6]
        assert [record["update"] for record in sorted(games, key=lambda record: record["number"])] == [1, 1, 2, 2, 3, 3]
        assert [record["progress"]["games"] for record in records if record["event"] == "update"] == [2, 4, 6]
        events = [(record["event"], record.get("number", record.get("update"))) for record in records]
        return events.index(("job", 3)) < events.index(("update", 1)), events.index(("job", 5)) < events.index(("update", 2))

    assert order(False, config.state) == (False, False)
    assert order(True, config.state.with_name("overlapped")) == (True, True)


def test_playing_during_the_update_is_refused_with_the_mlx_update(config):
    # The MLX update checks its first minibatch against the weights it starts from; games begun during the
    # previous update were played by older ones, and the second update would stop there.
    with pytest.raises(SystemExit, match="--backend torch only"):
        train(replace(config, backend="mlx", play_during_update=True), 4, fresh=True, out=io.StringIO())
    assert not config.state.exists()
    with pytest.raises(SystemExit, match="--backend torch only"):
        main(["train", "4", "--fresh", "--play-during-update", "--state", str(config.state), "--vcmi", str(config.vcmi),
              "--game-data", str(config.game_data)])
    assert not config.state.exists()


def test_a_failing_next_batch_does_not_cost_the_update_that_was_running(config, fake_engine, monkeypatch):
    from heroes.learner import ppo
    fake_engine(days=3, abort_from=3)  # the two games of the first batch are fine, every later one fails
    reference = ppo.update

    def slow_update(*arguments, progress, **options):
        # This update "runs" until the next batch was handed out and failed three times, and a little longer.
        deadline, after = time.monotonic() + 30, 0
        while time.monotonic() < deadline and after < 10:
            progress(0, 1)
            time.sleep(0.05)
            after += sum(record["event"] == "game" and record["status"] == "failed" for record in _log(config)) >= 3
        return reference(*arguments, progress=progress, **options)

    monkeypatch.setattr(ppo, "update", slow_update)
    with pytest.raises(RuntimeError, match="games failed"):
        train(replace(config, play_during_update=True), 4, fresh=True, out=io.StringIO())
    # The update that was running finished and was saved before the failure was reported.
    assert checkpoint.latest(config.state).name == "update-000001.pt"
    records = _log(config)
    assert [record["update"] for record in records if record["event"] == "update"] == [1]
    assert sum(record["event"] == "game" and record["status"] == "failed" for record in records) >= 3
    # A restart finds it.
    fake_engine(days=3)
    assert train(config, 2, out=io.StringIO()).progress["updates"] == 2


def test_the_training_changes_are_settings_of_a_run(config):
    from heroes.game import guard
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats", "--play-during-update",
          "--stack-moves", "8", "--windows", "6", "--decisions", "40",
          "--state", str(config.state), "--legacy", str(config.legacy), "--vcmi", str(config.vcmi),
          "--game-data", str(config.game_data), "--backend", "torch"])
    records = _log(config)
    assert records[0]["guard"] == guard.VERSION + "+stack-moves-8+windows-6+decisions-40"
    assert records[0]["limits"]["max_days"] == 365 and records[0]["both_seats"] is True
    assert [record["samples"] for record in records if record["event"] == "game"] == [6, 6]
    with pytest.raises(SystemExit) as refused:
        main(["train", "2", "--decisions", "0", "--state", str(config.state.with_name("unused"))])
    assert refused.value.code == 2


def test_a_game_number_is_never_handed_out_twice(tmp_path):
    log = Log(tmp_path / "log.jsonl")
    assert log.last_game == 0
    log.write("job", number=41)
    log.write("game", number=7, status="failed")
    log.stream.write('{"event": "job", "numb')  # the run died inside this line
    log.stream.close()
    log = Log(tmp_path / "log.jsonl")
    assert log.last_game == 41
    log.write("job", number=42)
    assert json.loads((tmp_path / "log.jsonl").read_text().splitlines()[-1])["number"] == 42


def test_training_stops_when_every_game_fails(config, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"end": "crash"}))
    with pytest.raises(RuntimeError, match="unclean_exit"):
        train(config, 2, fresh=True, out=io.StringIO())
    # Nothing was learned, so the state is still the initial checkpoint.
    assert json.loads((config.state / "latest.json").read_text())["updates"] == 0
    failed = [record["number"] for record in _log(config) if record["event"] == "game"]

    # The next run does not reuse the numbers of the failed games.
    monkeypatch.setenv("FAKE_VCMI", "{}")
    assert train(config, 2, out=io.StringIO()).progress["games"] == 2
    numbers = [record["number"] for record in _log(config) if record["event"] == "game"]
    assert len(set(numbers)) == len(numbers) and min(numbers[len(failed):]) > max(failed)


def test_one_state_folder_serves_one_run_at_a_time(config):
    config.state.mkdir()
    with (config.state / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="Another training run"):
            train(config, 2, fresh=True, out=io.StringIO())
    assert not (config.state / "latest.json").exists()


def test_an_actor_that_dies_is_replaced(config, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"end": "hang"}))
    path = checkpoint.save(config.state, checkpoint.fresh(learning_rate=3e-4))
    pool = Pool(config)

    def wait_until(reached, seconds=30):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            value = reached()
            if value:
                return value
        raise AssertionError("the actors did not get there in time")

    def started(number):
        return wait_until(lambda: (config.state / "games" / f"game-{number:07d}" / "logs" / "process.log").exists()
                          or time.sleep(0.05))

    try:
        for number in (1, 2):
            pool.submit(path, Job(number, 7, number % 2, (1, 2)))
        index = next(index for index, job in pool.busy.items() if job.number == 1)
        started(1), started(2)
        # Killed in the middle of a game: the game comes back as failed.
        os.kill(pool.processes[index].pid, signal.SIGKILL)
        _, died, game = wait_until(lambda: next((message for message in [pool.next()]
                                                 if message is not None and message[0] == "game"), None))
        assert (died, game.job.number, game.reason) == (index, 1, "actor_died")
        assert pool.idle == [index] and list(pool.busy) == [1 - index]
        # Killed while waiting for a game: its replacement still receives the next one.
        os.kill(pool.processes[index].pid, signal.SIGKILL)
        pool.processes[index].join()
        wait_until(lambda: pool.next() is None)
        assert pool.idle == [index]
        pool.submit(path, Job(3, 7, 1, (1, 2)))
        started(3)
        assert pool.busy[index].number == 3
    finally:
        pool.shutdown()
    # Actors that were told to stop in the middle of a game removed its folder.
    assert sorted(folder.name for folder in (config.state / "games").iterdir()) == ["game-0000001"]


def test_a_stopped_game_is_trained_on_with_a_bootstrap(config, monkeypatch):
    monkeypatch.setenv("FAKE_VCMI", json.dumps({"end": "endless"}))
    from heroes.engine.env import Limits
    state = train(replace(config, limits=Limits(max_days=3)), 2, fresh=True, out=io.StringIO())
    games = [record for record in _log(config) if record["event"] == "game"]
    assert {(record["status"], record["reason"]) for record in games} == {("truncated", "game_day_limit")}
    assert state.progress["updates"] == 1


def test_the_parity_bonus_reaches_the_rewards_and_the_log(fake_engine, tmp_path):
    from pathlib import Path
    from heroes.engine import process
    engine = fake_engine(days=15, winner=1)  # the scripted record: red 1100 + 100 a day, blue 900 + 150
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats",
                 "--parity-bonus", "0.2", "--parity-scales", "3600,5000,9000", "--state", str(tmp_path / "state"),
                 "--legacy", str(tmp_path / "legacy"), "--vcmi", str(engine.binary), "--game-data", str(engine.data),
                 "--backend", "torch"]
    with pytest.raises(RuntimeError, match="cannot record battles"):  # refused before any game
        main(arguments)
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD")
    process.records_battles.cache_clear()
    main(arguments)
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    assert (records[0]["battle_record"], records[0]["parity_bonus"], records[0]["parity_scales"]) == (True, 0.2,
                                                                                                    [3600, 5000, 9000])
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and any(record["event"] == "update" for record in records)
    for game in games:  # the game ended on day 15: days 7 and 14 measured
        assert game["parity"] == {"red": {"7": [1800, 1950], "14": [2500, 3000]},
                                  "blue": {"7": [1950, 1800], "14": [3000, 2500]}}
        assert game["parity_bonuses"]["red"] == pytest.approx(0.2 * 1800 / 3600 + 0.2 * 2500 / 5000, abs=1e-5)
        assert game["parity_bonuses"]["blue"] == pytest.approx(0.2 * 1950 / 3600 + 0.2 * 3000 / 5000, abs=1e-5)
    assert Config().battle_record is False and Config().parity_bonus == 0.0  # off by default
    for bad in (["--parity-bonus", "0", "--parity-scales", "1,2,3"], ["--parity-bonus", "0.2"],
                ["--parity-scales", "1,2,3"], ["--parity-bonus", "0.2", "--parity-scales", "1,2"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(tmp_path / "unused")])
        assert refused.value.code == 2


def test_bonus_days_through_the_game_need_a_line_for_every_day_and_complete_for_the_winner(fake_engine, tmp_path):
    from pathlib import Path
    from heroes.engine import process
    engine = fake_engine(days=15, winner=1)  # blue wins on day 15; the record: red 1100 + 100 a day, blue 900 + 150
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats",
                 "--parity-bonus", "0.2", "--parity-days", "3,7,21", "--parity-scales", "2800,3600,9000",
                 "--parity-complete", "--state", str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"),
                 "--vcmi", str(engine.binary), "--game-data", str(engine.data), "--backend", "torch"]
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD")
    process.records_battles.cache_clear()
    process.records_every_day.cache_clear()
    with pytest.raises(RuntimeError, match="cannot record every day"):  # refused before any game
        main(arguments)
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD\0EXPLORER_RL_DAY_LINES")
    process.records_every_day.cache_clear()
    main(arguments)
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    start = records[0]
    assert (start["parity_days"], start["parity_scales"], start["parity_complete"], start["day_lines"]) == (
        [3, 7, 21], [2800, 3600, 9000], True, True)
    assert start["parity_complete_decay"] == 1.0
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and any(record["event"] == "update" for record in records)
    for game in games:
        assert game["outcomes"] == ["loss", "win"] and game["day"] == 15
        # The log keeps the bonus days the game reached, the engine's own days and each week's start.
        assert game["parity"]["red"] == {"3": [1400, 1350], "7": [1800, 1950], "14": [2500, 3000]}
        assert game["parity_bonuses"]["red"] == pytest.approx(0.2 * 1400 / 2800 + 0.2 * 1800 / 3600, abs=1e-5)
        # Blue won before day 21: that day's whole bonus is its own.
        assert game["parity_bonuses"]["blue"] == pytest.approx(0.2 * 1350 / 2800 + 0.2 * 1950 / 3600 + 0.2, abs=1e-5)
    # A weight for each bonus day in place of the one weight: day 3 pays 0.4, day 7 nothing, day 21 0.1.
    weighted = [item for item in arguments if item not in ("--parity-bonus", "0.2")]
    weighted[weighted.index(str(tmp_path / "state"))] = str(tmp_path / "weighted")
    main([*weighted, "--parity-weights", "0.4,0,0.1"])
    records = [json.loads(line) for line in (tmp_path / "weighted" / "log.jsonl").read_text().splitlines()]
    assert (records[0]["parity_weights"], records[0]["parity_bonus"]) == ([0.4, 0.0, 0.1], 0.4)
    for game in (record for record in records if record["event"] == "game"):
        assert game["parity_bonuses"]["red"] == pytest.approx(0.4 * 1400 / 2800, abs=1e-5)
        assert game["parity_bonuses"]["blue"] == pytest.approx(0.4 * 1350 / 2800 + 0.1, abs=1e-5)
    # With credit by game day the winner's unreached day counts as the update would have counted it from the game's
    # last day: day 21 is six days after day 15.
    credited = list(arguments)
    credited[credited.index(str(tmp_path / "state"))] = str(tmp_path / "credited")
    main([*credited, "--day-lambda", "0.9"])
    records = [json.loads(line) for line in (tmp_path / "credited" / "log.jsonl").read_text().splitlines()]
    assert records[0]["parity_complete_decay"] == pytest.approx(0.9)
    for game in (record for record in records if record["event"] == "game"):
        assert game["parity_bonuses"]["red"] == pytest.approx(0.2 * 1400 / 2800 + 0.2 * 1800 / 3600, abs=1e-5)
        assert game["parity_bonuses"]["blue"] == pytest.approx(0.2 * 1350 / 2800 + 0.2 * 1950 / 3600 + 0.2 * 0.9 ** 6,
                                                               abs=1e-5)
    for bad in (["--parity-days", "7,14,28"], ["--parity-complete"],
                ["--parity-bonus", "0.2", "--parity-weights", "0.1,0.1,0.1", "--parity-scales", "1,2,3"],
                ["--parity-weights", "0.1,0.1", "--parity-scales", "1,2,3"],
                ["--parity-weights", "0,0,0", "--parity-scales", "1,2,3"],
                ["--parity-weights", "0.1,x,0.1", "--parity-scales", "1,2,3"],
                ["--parity-bonus", "0.2", "--parity-days", "14,7", "--parity-scales", "1,2"],
                ["--parity-bonus", "0.2", "--parity-days", "7,x", "--parity-scales", "1,2"],
                ["--parity-bonus", "0.2", "--parity-days", "7,14,28,56", "--parity-scales", "1,2,3"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(tmp_path / "unused")])
        assert refused.value.code == 2


def test_the_bonus_can_read_the_field_army_and_the_log_keeps_both(fake_engine, tmp_path):
    from pathlib import Path
    from heroes.engine import process
    engine = fake_engine(days=15, winner=1)  # the scripted record: heroes red 1000 + 100 a day, blue 800 + 150; 100 at home
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD")
    process.records_battles.cache_clear()
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats", "--parity-bonus", "0.2",
          "--parity-scales", "3400,4800,9000", "--parity-measure", "field", "--state", str(tmp_path / "state"),
          "--legacy", str(tmp_path / "legacy"), "--vcmi", str(engine.binary), "--game-data", str(engine.data),
          "--backend", "torch"])
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    assert records[0]["parity_measure"] == "field" and Config().parity_measure == "whole"
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and any(record["event"] == "update" for record in records)
    for game in games:
        assert game["parity"]["red"] == {"7": [1800, 1950], "14": [2500, 3000]}
        assert game["field"] == {"red": {"7": [1700, 1850], "14": [2400, 2900]},
                                 "blue": {"7": [1850, 1700], "14": [2900, 2400]}}
        assert game["parity_bonuses"]["red"] == pytest.approx(0.2 * 1700 / 3400 + 0.2 * 2400 / 4800, abs=1e-5)
        assert game["parity_bonuses"]["blue"] == pytest.approx(0.2 * 1850 / 3400 + 0.2 * 2900 / 4800, abs=1e-5)
    for bad in (["--parity-measure", "field"], ["--parity-bonus", "0.2", "--parity-scales", "1,2,3",
                                                "--parity-measure", "garrison"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(tmp_path / "unused")])
        assert refused.value.code == 2


def test_the_growth_bonus_pays_every_day_and_reaches_the_log(fake_engine, tmp_path):
    import math
    from pathlib import Path
    from heroes.engine import process
    engine = fake_engine(days=15, winner=1)  # the scripted record: whole armies red 1100 + 100 a day, blue 900 + 150
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD")
    process.records_battles.cache_clear()
    process.records_every_day.cache_clear()
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats",
                 "--growth-bonus", "0.2", "--state", str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"),
                 "--vcmi", str(engine.binary), "--game-data", str(engine.data), "--backend", "torch"]
    with pytest.raises(RuntimeError, match="cannot record every day"):  # refused before any game
        main(arguments)
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD\0EXPLORER_RL_DAY_LINES")
    process.records_every_day.cache_clear()
    main(arguments)
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    start = records[0]
    assert (start["growth_bonus"], start["growth_scale"], start["battle_record"], start["day_lines"],
            start["parity_bonus"]) == (0.2, 1000.0, True, True, 0.0)
    assert Config().growth_bonus == 0
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and any(record["event"] == "update" for record in records)
    for game in games:
        assert set(game["parity_bonuses"].values()) == {0}  # the parity bonus stays off
        for seat, (base, step) in (("red", (1100, 100)), ("blue", (900, 150))):
            paid = game["growth"][seat]
            (first_day, first), (last_day, last) = paid["first"], paid["last"]
            assert (first_day, first, last) == (1, base + step, base + step * last_day) and last_day >= 14
            assert paid["count"] == last_day - first_day and paid["least"] > 0  # the armies grow every day
            assert paid["paid"] == pytest.approx(0.2 * (math.log1p(last / 1000) - math.log1p(first / 1000)), abs=1e-5)
    for bad in (["--growth-scale", "500"], ["--growth-bonus", "0"], ["--growth-bonus", "-1"],
                ["--growth-bonus", "0.2", "--growth-scale", "0"], ["--growth-bonus", "0.2", "--opponent", "nullkiller"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(tmp_path / "unused")])
        assert refused.value.code == 2


@pytest.mark.parametrize("walk", [[], ["--tour"]], ids=["", "with-the-tour"])
def test_the_standing_bonus_pays_both_seats_opposite_amounts_and_settles_the_winner(fake_engine, tmp_path, walk):
    from pathlib import Path
    from heroes.engine import process
    from heroes.game import guard
    engine = fake_engine(days=15, winner=1)  # the scripted record: whole armies red 1100 + 100 a day, blue 900 + 150
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD\0EXPLORER_RL_DAY_LINES")
    process.records_battles.cache_clear()
    process.records_every_day.cache_clear()
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats",
          "--standing-bonus", "2", "--state", str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"),
          "--vcmi", str(engine.binary), "--game-data", str(engine.data), "--backend", "torch", *walk])
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    start = records[0]
    # With the guard's tour (tourstand1-1) the Python seats play and the standing is paid as without it.
    assert guard.tour(start["guard"]) == bool(walk)
    assert all(("tour_steps" in record) == bool(walk) for record in records if record["event"] == "game")
    assert (start["standing_bonus"], start["battle_record"], start["day_lines"], start["parity_bonus"],
            start["growth_bonus"]) == (2.0, True, True, 0.0, 0.0)
    assert Config().standing_bonus == 0
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and any(record["event"] == "update" for record in records)

    def share(day):
        red, blue = 1100 + 100 * day, 900 + 150 * day
        return red / (red + blue)

    for game in games:
        assert game["outcomes"] == ["loss", "win"]
        red, blue = game["standing"]["red"], game["standing"]["blue"]
        assert red["outcome"] == "loss" and blue["outcome"] == "win" and (red["end"], blue["end"]) == (0.0, 1.0)
        first_day, last_day = red["first"][0], red["last"][0]
        assert red["first"][1] == pytest.approx(share(first_day), abs=1e-6)
        assert red["last"][1] == pytest.approx(share(last_day), abs=1e-6)
        assert red["paid"] == pytest.approx(2 * (0 - share(first_day)), abs=1e-5)
        assert blue["paid"] == pytest.approx(2 * (1 - (1 - share(first_day))), abs=1e-5)
        assert red["paid"] == pytest.approx(-blue["paid"], abs=1e-5)  # zero-sum
    for bad in (["--standing-bonus", "0"], ["--standing-bonus", "-1"],
                ["--standing-bonus", "1", "--opponent", "nullkiller"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(tmp_path / "unused")])
        assert refused.value.code == 2


def test_the_economy_bonus_pays_every_day_and_reaches_the_log(fake_engine, tmp_path):
    import math
    from pathlib import Path
    from heroes.engine import process
    # The scripted record: daily income red 500 + 50 gold a day, blue 750 + 50, both 2 wood (500 gold) a day from
    # day 5; weekly growth value red 300 a day, blue 200; gold held 5000 + 100 a day; buildings 1 + day // 3.
    engine = fake_engine(days=15, winner=1, economy=True)
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD\0EXPLORER_RL_DAY_LINES")
    for probe in (process.records_battles, process.records_every_day, process.records_economy):
        probe.cache_clear()
    arguments = ["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--both-seats",
                 "--economy-bonus", "0.2,0.1", "--state", str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"),
                 "--vcmi", str(engine.binary), "--game-data", str(engine.data), "--backend", "torch"]
    with pytest.raises(RuntimeError, match="cannot record the economy"):  # refused before any game
        main(arguments)
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD\0EXPLORER_RL_DAY_LINES\0growth_value")
    process.records_economy.cache_clear()
    main(arguments)
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    start = records[0]
    assert (start["economy_bonus"], start["economy_scales"], start["battle_record"], start["day_lines"],
            start["growth_bonus"], start["parity_bonus"]) == ([0.2, 0.1], [1000.0, 1000.0], True, True, 0.0, 0.0)
    assert Config().economy_bonus == ()
    games = [record for record in records if record["event"] == "game"]
    assert len(games) == 2 and any(record["event"] == "update" for record in records)

    def phi(income, growth):
        return 0.2 * math.log1p(income / 1000) + 0.1 * math.log1p(growth / 1000)

    for game in games:
        assert set(game["parity_bonuses"].values()) == {0} and "growth" not in game
        for seat, gold, growth in (("red", 500, 300), ("blue", 750, 200)):
            def income(day):
                return gold + 50 * day + 500 * (day >= 5)
            paid = game["economy"][seat]
            last_day = paid["last"][0]
            assert paid["first"] == [1, income(1), growth] and paid["last"] == [last_day, income(last_day), growth * last_day]
            assert last_day >= 14 and paid["count"] == last_day - 1 and paid["least"] > 0
            assert paid["paid"] == pytest.approx(phi(income(last_day), growth * last_day) - phi(income(1), growth),
                                                 abs=1e-5)
            assert game["economy_marks"][seat]["7"] == [income(7), growth * 7, 5700, 3]
    # A line every day alone logs the economy's marks on such an engine, and pays nothing for it.
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--day-lines", "--state",
          str(tmp_path / "plain"), "--legacy", str(tmp_path / "legacy2"), "--vcmi", str(engine.binary), "--game-data",
          str(engine.data), "--backend", "torch"])
    plain = [json.loads(line) for line in (tmp_path / "plain" / "log.jsonl").read_text().splitlines()]
    assert plain[0]["economy_bonus"] == []
    for game in (record for record in plain if record["event"] == "game"):
        assert "economy" not in game and game["economy_marks"]["blue"]["14"] == [750 + 700 + 500, 2800, 6400, 5]
    with pytest.raises(ValueError, match="part of the record's day lines"):
        replace(engine, economy=True, battle_record=True).check()
    for bad in (["--economy-scales", "500,500"], ["--economy-bonus", "0,0"], ["--economy-bonus", "-1,0"],
                ["--economy-bonus", "0.2"], ["--economy-bonus", "0.2,0.1", "--economy-scales", "0,1"],
                ["--economy-bonus", "0.2,x"], ["--economy-bonus", "0.2,0.1", "--opponent", "nullkiller"]):
        with pytest.raises(SystemExit) as refused:
            main(["train", "2", *bad, "--state", str(tmp_path / "unused")])
        assert refused.value.code == 2


def test_a_line_for_every_day_alone_logs_each_week_without_changing_rewards(fake_engine, tmp_path):
    from pathlib import Path
    from heroes.engine import process
    engine = fake_engine(days=16, winner=0)
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD\0EXPLORER_RL_DAY_LINES")
    process.records_battles.cache_clear()
    process.records_every_day.cache_clear()
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--day-lines", "--state",
          str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"), "--vcmi", str(engine.binary), "--game-data",
          str(engine.data), "--backend", "torch"])
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    assert (records[0]["battle_record"], records[0]["day_lines"], records[0]["parity_bonus"]) == (True, True, 0.0)
    for game in (record for record in records if record["event"] == "game"):
        assert sorted(game["parity"]["red"], key=int) == ["7", "14"] and set(game["parity_bonuses"].values()) == {0}
    with pytest.raises(ValueError, match="part of the battle record"):
        replace(engine, day_lines=True).check()
    replace(engine, day_lines=True, battle_record=True).check()


def test_the_battle_record_alone_logs_parity_without_changing_rewards(fake_engine, tmp_path):
    from pathlib import Path
    engine = fake_engine(days=8, winner=0)
    plugins = Path(engine.binary).parent / "AI"
    plugins.mkdir()
    (plugins / "libExplorerRL.dylib").write_bytes(b"EXPLORER_RL_BATTLE_RECORD")
    main(["train", "2", "--fresh", "--games-per-update", "2", "--workers", "2", "--battle-record", "--state",
          str(tmp_path / "state"), "--legacy", str(tmp_path / "legacy"), "--vcmi", str(engine.binary), "--game-data",
          str(engine.data), "--backend", "torch"])
    records = [json.loads(line) for line in (tmp_path / "state" / "log.jsonl").read_text().splitlines()]
    assert (records[0]["battle_record"], records[0]["parity_bonus"]) == (True, 0.0)
    for game in (record for record in records if record["event"] == "game"):
        assert game["parity"]["red"] == {"7": [1800, 1950]} and set(game["parity_bonuses"].values()) == {0}


def test_the_pipeline_driver_gives_replicate_arms_seeds_of_their_own():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))
    import pipeline
    assert pipeline.seed_offsets(["B=20", "C=40"], ["A", "B", "C"]) == {"B": 20, "C": 40}
    assert pipeline.seed_offsets([], ["A"]) == {}
    with pytest.raises(SystemExit):
        pipeline.seed_offsets(["Z=1"], ["A"])


def test_runs_side_by_side_share_play_slots_and_take_turns_updating(config, tmp_path, monkeypatch):
    """What tools/experiments/pipeline.py asks of a trainer: the records it waits for, slots and the update's turn."""
    from heroes.train import _PlaySlot, _UpdateTurn
    monkeypatch.setenv("HEROES_PLAY_SLOTS", f"{tmp_path / 'slots'}:2")
    monkeypatch.setenv("HEROES_UPDATE_LOCK", str(tmp_path / "update.lock"))
    monkeypatch.setenv("HEROES_ACTOR_NICE", "1")
    state = train(config, 4, fresh=True, out=io.StringIO())
    assert state.progress["updates"] == 2 and state.progress["games"] == 4
    events = [record["event"] for record in _log(config)]
    # Every batch says when its last game was handed out and when its games were played, in that order.
    for update in (1, 2):
        marks = [record["event"] for record in _log(config)
                 if record.get("update") == update and record["event"] in ("handed", "collected", "update")]
        assert marks == ["handed", "collected", "update"]
    assert events.count("handed") == 2 and sorted(path.name for path in (tmp_path / "slots").iterdir()) == [
        "slot-00", "slot-01"]

    # Two slots: a third game waits until one is free.
    first, second, third = _PlaySlot(), _PlaySlot(), _PlaySlot()
    first.__enter__()
    second.__enter__()
    held = {first.stream.name, second.stream.name}
    assert len(held) == 2
    import threading
    entered = threading.Event()
    waiter = threading.Thread(target=lambda: (third.__enter__(), entered.set()), daemon=True)
    waiter.start()
    assert not entered.wait(0.6)  # both slots are taken
    first.__exit__()
    assert entered.wait(5) and third.stream.name in held
    second.__exit__()
    third.__exit__()

    # One update at a time: a second run's update waits for the first one's.
    order = []
    with _UpdateTurn() as turn:
        assert turn.waited < 1

        def other():
            with _UpdateTurn() as later:
                order.append(("second", later.waited))
        second_run = threading.Thread(target=other, daemon=True)
        second_run.start()
        time.sleep(0.5)
        order.append(("first", 0.0))
    second_run.join(5)
    assert [name for name, _ in order] == ["first", "second"] and order[1][1] >= 0.4


def test_the_update_lock_can_admit_two_updates_and_holds_back_the_third(tmp_path, monkeypatch):
    from heroes.train import _UpdateTurn
    import threading
    monkeypatch.setenv("HEROES_UPDATE_LOCK", f"{tmp_path / 'update.lock'}:2")
    first, second = _UpdateTurn(), _UpdateTurn()
    first.__enter__()
    second.__enter__()
    assert first.stream.name != second.stream.name and max(first.waited, second.waited) < 1
    entered, third = threading.Event(), _UpdateTurn()
    waiter = threading.Thread(target=lambda: (third.__enter__(), entered.set()), daemon=True)
    waiter.start()
    assert not entered.wait(0.6)  # both places are taken
    second.__exit__()
    assert entered.wait(5) and third.waited >= 0.4
    first.__exit__()
    third.__exit__()


def test_without_the_variables_a_run_takes_no_slot_and_no_lock(config, monkeypatch):
    from heroes.train import _PlaySlot, _UpdateTurn
    for name in ("HEROES_PLAY_SLOTS", "HEROES_UPDATE_LOCK", "HEROES_ACTOR_NICE"):
        monkeypatch.delenv(name, raising=False)
    with _PlaySlot() as slot, _UpdateTurn() as turn:
        assert slot.stream is None and turn.stream is None and turn.waited == 0.0
