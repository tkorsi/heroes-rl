"""The read-only report tools of the experiment tree: training_readout.py and gates.py, on written logs."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))


def game(update, number, start, bonuses, *, status="truncated", recruited=(True, True), seed=7):
    """A training game record as the trainer logs it, with what the readout reads."""
    seats = {seat: {"recruited": {"0": 5} if has else {}, "enemy_town_seen_day": None, "enemy_town_captures": []}
             for seat, has in zip(("red", "blue"), recruited)}
    seats["red"].update(events={"hero_lost": 3}, neutral_battles=[[3, 10, "lost"], [5, 10, "won"], [9, 40, "lost"]],
                        built={"building.core.castle.citadel.name": 1, "building.core.castle.dwellingLvl1.name": 2})
    seats["blue"].update(events={"turn_end": 9}, neutral_battles=[[4, 10, "won"]],
                         built={"building.core.castle.tavern.name": 1})
    return {"event": "game", "number": number, "engine_seed": seed + number, "policy_seeds": [number, number + 1],
            "learner": "red", "status": status, "reason": "game_day_limit" if status == "truncated" else "natural_terminal",
            "day": 366 if status == "truncated" else 40, "update": update, "start": start,
            "parity_bonuses": dict(zip(("red", "blue"), bonuses)),
            "parity": {"red": {"7": [1000, 2000], "14": [2000, 3000], "28": None},
                       "blue": {"7": [2000, 1000], "14": [3000, 2000], "28": None}},
            "field": {"red": {"7": [400, 1800], "14": [0, 2600], "28": None},
                      "blue": {"7": [1800, 400], "14": [2600, 0], "28": None}},
            "mechanics": seats}


def write_arm(root, arm, parent, rounds, *, seed=100, lam=1.0, break_chain=False, failed=0, mix=None):
    """An arm's log: per round a start record, its games and the update. ``rounds``: per round a list of bonus pairs."""
    folder = root / "arms" / arm
    folder.mkdir(parents=True)
    weights, lines = "w0", []
    for index, bonuses in enumerate(rounds, 1):
        update = parent + index
        lines.append({"event": "start", "seed": seed + index, "weights": weights, "guard": "g", "parity_bonus": 0.5,
                      "starts_file": mix,
                      "progress": {"updates": update - 1}, "ppo": {"value_trunk": 0.0, "day_lambda": lam,
                                                                    "learning_rate": 0.003}})
        for number, pair in enumerate(bonuses):
            start = "nk-a" if number < len(bonuses) - 1 else "other"  # the last game is from another kind of start
            lines.append(game(update, number, start, pair, status="completed" if number == 0 else "truncated",
                              recruited=(number != 1, True), seed=seed + index))
        after = f"w{index}"
        lines.append({"event": "update", "update": update, "games": len(bonuses), "failed": failed, "optimizer_steps": 20,
                      "adam_steps_before": [index * 20 - 20], "adam_steps_after": [index * 20],
                      "initial_check": {"passed": True}, "approximate_kl": 0.001 * index, "learning_rate": 0.003,
                      "value_loss": 0.05,
                      "weights_before": "broken" if break_chain and index == 2 else weights, "weights_after": after,
                      "value_readout": {"explained": 0.1 * index, "weight_to_day_28": 0.3,
                                        "weight_late_in_draws": 0.2}})
        weights = after
    (folder / "log.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))


def replace_a_failed_game(path, update, number):
    """In an arm's log: the engine of one game of ``update`` failed, and another draw was played in its place."""
    lines = [json.loads(line) for line in Path(path).read_text().splitlines()]
    played = next(line for line in lines if line["event"] == "game" and line["update"] == update
                  and line["number"] == number and line["status"] != "failed")
    failed = {**played, "status": "failed", "reason": "unclean_exit", "parity_bonuses": {}}
    played["engine_seed"] += 1000
    next(line for line in lines if line["event"] == "update" and line["update"] == update)["failed"] += 1
    lines.insert(lines.index(played), failed)
    Path(path).write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_the_training_readout_reads_rounds_checks_updates_and_contrasts_same_seed_pairs(tmp_path, capsys):
    import training_readout

    low = [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)]] * 3   # Q on the nk- games: 0.5 (the last game is another start)
    high = [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)], [(0.4, 0.6), (0.8, 1.0), (0.0, 0.0)],
            [(0.3, 0.5), (0.7, 0.9), (0.0, 0.0)]]      # Q: 0.5, then 0.7 and 0.6
    for arm, rounds, lam in (("Ba", low, 1.0), ("La", high, 0.95), ("Bb", low, 1.0), ("Lb", high, 0.95)):
        write_arm(tmp_path, arm, 10, rounds, seed=100 if arm.endswith("a") else 200, lam=lam)
    out = tmp_path / "out.json"
    status = training_readout.main([str(tmp_path), "--parent-updates", "10", "--games", "3", "--early", "1-1",
                                    "--late", "2-3", "--contrast", "day=La:Ba,Lb:Bb", "--json", str(out)])
    report = json.loads(out.read_text())
    assert status == 0 and report["problems"] == []
    first = report["arms"]["La"]["1"]
    assert first["games"] == 3 and first["chosen"] == 2 and first["seats"] == 4
    assert abs(first["Q"] - 0.5) < 1e-9 and first["army7"] == 1500 and first["army28"] is None
    assert first["never_recruited"] == 0.25 and first["decided"] == 0.5 and first["day_limit"] == 0.5
    assert first["explained"] == 0.1 and first["kl"] == 0.001 and first["steps"] == 20 and first["rate"] == 0.003
    # What the seats did with their heroes: red lost three heroes and two of its three fights, blue won its one.
    assert first["heroes_lost"] == 1.5 and first["fights"] == 2.0 and first["fights_lost"] == 0.5
    assert (first["field7"], first["field14"], first["field28"]) == (1100, 1300, None)
    # The economy: red built a dwelling (three buildings), blue a tavern only; no arm was paid for growth.
    assert (first["dwelling"], first["buildings"], first["growth"]) == (0.5, 2.0, None)
    day = report["contrasts"]["day"]
    assert [round(pair["differences"]["Q"], 9) for pair in day["pairs"]] == [0.15, 0.15]
    assert day["columns"]["Q"]["positive"] == 2 and day["reading"] == "raises the paid quantity"
    assert "day_lambda 0.95" in capsys.readouterr().out
    # one pair the other way: nothing is shown; a pair missing its rounds: incomplete
    assert training_readout.contrast({"a": {2: {"Q": 0.6}}, "b": {2: {"Q": 0.5}}, "c": {2: {"Q": 0.4}}},
                                     [("a", "b"), ("c", "b")], range(2, 3), 0.02)["reading"] == "no effect shown"
    assert training_readout.contrast({"a": {2: {"Q": 0.6}}, "b": {}}, [("a", "b")], range(2, 3), 0.02)["reading"] == "incomplete"
    # every positive with a small mean, or all but one with a large one: more rounds
    small = {"a": {2: {"Q": 0.51}}, "b": {2: {"Q": 0.5}}}
    assert training_readout.contrast(small, [("a", "b")], range(2, 3), 0.02)["reading"].startswith("unclear")
    mixed = {"a": {2: {"Q": 0.9}}, "b": {2: {"Q": 0.5}}, "c": {2: {"Q": 0.45}}}
    assert training_readout.contrast(mixed, [("a", "b"), ("a", "b"), ("c", "b")], range(2, 3), 0.02)["reading"].startswith("unclear")


def test_the_training_readout_reports_an_update_that_is_not_valid(tmp_path, capsys):
    import training_readout

    rounds = [[(0.2, 0.4), (0.6, 0.8)]] * 2
    write_arm(tmp_path, "A", 10, rounds, break_chain=True)
    write_arm(tmp_path, "B", 10, rounds, failed=1)
    write_arm(tmp_path, "C", 10, [[(0.2, 0.4), (0.6, 0.8)], [(0.2, 0.4)]])  # the same seeds as A, other job draws
    status = training_readout.main([str(tmp_path), "--parent-updates", "10", "--games", "2"])
    printed = capsys.readouterr().out
    assert status == 1
    assert "A update 12: the weights do not chain from the update before" in printed
    assert "A update 12: the run started from other weights than it updated" in printed
    assert "B update 11: 1 failed games" in printed
    assert "C update 12: 1 games for 2 asked" in printed
    assert "A and C round 2: the same seed and other job draws" in printed


def test_the_training_readout_wants_one_frozen_opponent_through_an_arm(tmp_path, capsys):
    import training_readout

    rounds = [[(0.2, 0.4), (0.6, 0.8)]] * 2
    for arm in ("F", "G"):
        write_arm(tmp_path, arm, 10, rounds)

    def frozen(weights):
        def change(record):
            if record["event"] == "start":
                record["frozen_opponent"] = "/x/frozen.pt"
            if record["event"] == "game":
                record["opponent_weights"] = weights(record)
        return change

    edit_log(tmp_path / "arms/F/log.jsonl", frozen(lambda record: "z"))  # the same opponent in every game
    edit_log(tmp_path / "arms/G/log.jsonl", frozen(lambda record: "z" if record["update"] == 11 else "y"))
    status = training_readout.main([str(tmp_path), "--parent-updates", "10", "--games", "2"])
    printed = capsys.readouterr().out
    assert status == 1
    assert "G: its games played 2 different opponents' weights" in printed
    assert "F: its games played" not in printed
    assert training_readout.settings({"frozen_opponent": "/x/frozen.pt"})["frozen_opponent"] == "/x/frozen.pt"


def test_only_the_window_memory_may_miss_adam_steps_and_only_when_no_window_was_reopened(tmp_path, capsys):
    import training_readout

    rounds = [[(0.2, 0.4), (0.6, 0.8)]]
    for arm in ("T", "U", "V"):
        write_arm(tmp_path, arm, 10, rounds)

    def lagging(name, repeats):
        def change(record):
            if record["event"] == "update":  # every parameter took the 20 steps but one, which took none
                record.update(adam_steps_after=[0, 20], adam_unstepped=[name], window_memory_weight_before=0.04,
                              window_memory_weight_after=0.04)
            if record["event"] == "game":
                record["window_repeats"] = {"red": repeats, "blue": 0}
        return change

    edit_log(tmp_path / "arms/T/log.jsonl", lagging("window_memory.weight", 0))  # the guard's tour: allowed
    edit_log(tmp_path / "arms/U/log.jsonl", lagging("value.bias", 0))
    edit_log(tmp_path / "arms/V/log.jsonl", lagging("window_memory.weight", 1))
    out = tmp_path / "out.json"
    assert training_readout.main([str(tmp_path), "--parent-updates", "10", "--games", "2", "--json", str(out)]) == 1
    problems = json.loads(out.read_text())["problems"]
    assert problems == ["U update 11: Adam counted 0 steps for 20", "V update 11: Adam counted 0 steps for 20"]
    assert "T update 11: the window memory's weight had no gradient" in capsys.readouterr().out


def test_adam_steps_are_named_per_parameter_and_one_no_gradient_reached_keeps_its_count():
    import torch
    from heroes.train import _adam_step_of

    model = torch.nn.Module()
    model.used, model.idle = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    for both in (True, False, False):
        optimizer.zero_grad(set_to_none=True)
        ((model.used ** 2).sum() + ((model.idle ** 2).sum() if both else 0)).backward()
        optimizer.step()
    assert _adam_step_of(model, optimizer) == {"used": 3, "idle": 1}


def test_a_failed_game_that_was_replaced_is_a_note_within_the_allowance(tmp_path, capsys):
    import training_readout

    rounds = [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)]] * 2
    write_arm(tmp_path, "A", 10, rounds)
    write_arm(tmp_path, "T", 10, rounds)
    replace_a_failed_game(tmp_path / "arms/T/log.jsonl", 11, 1)
    out = tmp_path / "out.json"
    arguments = [str(tmp_path), "--parent-updates", "10", "--games", "3", "--json", str(out)]
    assert training_readout.main(arguments) == 1  # without the allowance a failed game is a problem, as before
    printed = capsys.readouterr().out
    assert "T update 11: 1 failed games" in printed and "A and T round 1: the same seed and other job draws" in printed
    assert json.loads(out.read_text())["notes"] == []
    assert training_readout.main(arguments + ["--failed-allowed", "1"]) == 0
    report, printed = json.loads(out.read_text()), capsys.readouterr().out
    assert report["problems"] == [] and report["notes"] == [
        "T update 11: 1 failed games, other draws played in their place",
        "A and T round 1: the same seed; 1 of their draws differ, where failed games were replaced"]
    assert "validity: every update passed; 2 notes" in printed and report["notes"][1] in printed
    assert report["arms"]["T"]["1"]["games"] == 3  # the failed game is in no column
    # Two failed games in an update are more than one allowed, and draws apart beyond the replaced ones stay a problem.
    replace_a_failed_game(tmp_path / "arms/T/log.jsonl", 11, 0)
    assert training_readout.main(arguments + ["--failed-allowed", "1"]) == 1
    printed = capsys.readouterr().out
    assert "T update 11: 2 failed games" in printed and "A and T round 1: the same seed and other job draws" in printed
    assert training_readout.main(arguments + ["--failed-allowed", "2"]) == 0
    assert "2 of their draws differ" in capsys.readouterr().out
    lines = [json.loads(line) for line in (tmp_path / "arms/T/log.jsonl").read_text().splitlines()]
    next(line for line in lines if line["event"] == "game" and line["update"] == 11 and line["number"] == 2)["engine_seed"] += 5
    (tmp_path / "arms/T/log.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert training_readout.main(arguments + ["--failed-allowed", "2"]) == 1
    assert "A and T round 1: the same seed and other job draws" in capsys.readouterr().out


def test_a_run_that_ended_without_its_update_is_left_out_when_the_round_was_played_again(tmp_path, capsys):
    import training_readout

    rounds = [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)]] * 2
    write_arm(tmp_path, "A", 10, rounds)
    write_arm(tmp_path, "B", 10, rounds)
    arguments = [str(tmp_path), "--parent-updates", "10", "--games", "3", "--early", "1-1", "--late", "2-2",
                 "--json", str(tmp_path / "out.json")]
    assert training_readout.main(arguments) == 0
    whole = json.loads((tmp_path / "out.json").read_text())
    # The machine went down in B's second round after two of its games: the run's records stay in the log, and the
    # round is played again from its seed, under new game numbers.
    path = tmp_path / "arms/B/log.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    second = next(index for index, line in enumerate(lines) if line["event"] == "start"
                  and line["progress"]["updates"] == 11)
    left = [lines[second], *(dict(line, number=line["number"] + 500) for line in lines[second + 1:second + 3])]
    left[2]["day"] = 5  # one of them had ended otherwise
    path.write_text("".join(json.dumps(line) + "\n" for line in lines[:second] + left + lines[second:]))
    capsys.readouterr()
    assert training_readout.main(arguments) == 0
    report = json.loads((tmp_path / "out.json").read_text())
    assert report["arms"] == whole["arms"] and report["problems"] == []
    assert report["notes"] == ["B update 12: a run before it ended without an update: its 2 game records are left "
                               "out and the round was played again; 1 of the 2 draws both runs finished ended the same"]
    assert "validity: every update passed; 1 notes" in capsys.readouterr().out
    # Records that no update has closed after the last start are the round in flight: nothing is said of them.
    flight = [dict(left[0], progress={"updates": 12}), *(dict(line, update=13) for line in left[1:])]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines + flight))
    assert training_readout.main(arguments) == 0 and json.loads((tmp_path / "out.json").read_text())["notes"] == []
    starts, games, updates, discarded = training_readout.load(path)
    assert (len(games[12]), len(games[13]), discarded) == (3, 2, {})


def test_the_readout_gives_the_factors_by_which_the_clip_scaled_the_steps():
    import training_readout

    # One norm over all: the policy's part of a step is scaled with the value head's.
    together = {"steps": [[10, 0.0, 0.1, 0.0, 0.0, 0.25], [10, 0.0, 0.1, 0.0, 0.0, 2.0]]}
    scales = training_readout.step_scales(together, 0.5)
    assert scales["policy_step"] == scales["value_step"] and abs(scales["policy_step"] - (1 + 0.25) / 2) < 1e-6
    assert scales["policy_clipped"] == 0.5
    # Apart: each group by its own norm, [every parameter but the value head's, the value head's].
    apart = dict(together, clip_groups=[[0.1, 0.23], [0.4, 1.96]])
    scales = training_readout.step_scales(apart, 0.5)
    assert scales["policy_step"] == 1.0 and scales["policy_clipped"] == 0.0
    assert abs(scales["value_step"] - (1 + 0.5 / 1.96) / 2) < 1e-6
    assert training_readout.step_scales({}, 0.5) == {} and training_readout.step_scales(together, None) == {}
    assert "policy_step" in training_readout.COLUMNS  # a contrast shows what the clip did to each side


def test_a_yardstick_reads_every_arm_by_the_same_armies_and_other_start_mixes_draw_other_games(tmp_path, capsys):
    import training_readout

    rounds = [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)]] * 2
    write_arm(tmp_path, "A", 10, rounds)
    write_arm(tmp_path, "B", 10, [[(9.0, 9.0), (9.0, 9.0), (1.5, 1.5)]] * 2)  # paid on other days, by other scales
    write_arm(tmp_path, "H", 10, [[(0.2, 0.4), (0.6, 0.8)]] * 2, mix="heroless.json")  # the same seeds, another mix
    out = tmp_path / "out.json"
    status = training_readout.main([str(tmp_path), "--parent-updates", "10", "--games", "0", "--early", "1-1",
                                    "--late", "2-2", "--yardstick", "0.5:2000,4000,9000", "--json", str(out)])
    report = json.loads(out.read_text())
    assert status == 0 and report["problems"] == []  # H's other draws are its mix's, not a problem
    # Red has 1000 and 2000 on days 7 and 14, blue 2000 and 3000; day 28 was not reached.
    expected = (0.5 * 1000 / 2000 + 0.5 * 2000 / 4000 + 0.5 * 1.0 + 0.5 * 3000 / 4000) / 2
    for arm in "ABH":
        assert abs(report["arms"][arm]["1"]["Q"] - expected) < 1e-9
    # By the field armies: red's heroes carry 400 and nothing, blue's 1800 and 2600.
    assert training_readout.main([str(tmp_path), "--parent-updates", "10", "--games", "0", "--early", "1-1", "--late",
                                  "2-2", "--yardstick", "0.5:2000,4000,9000:field", "--json", str(out)]) == 0
    fielded = (0.5 * 400 / 2000 + 0.0 + 0.5 * 1800 / 2000 + 0.5 * 2600 / 4000) / 2
    assert abs(json.loads(out.read_text())["arms"]["A"]["1"]["Q"] - fielded) < 1e-9
    capsys.readouterr()
    for bad in ("0.5:1,2", "0:1,2,3", "0.5:1,0,3", "0.5:1,2,3:garrison", "0.5:1,2,3:field:x", "0.5:a,b,c"):
        try:
            training_readout.main([str(tmp_path), "--parent-updates", "10", "--yardstick", bad])
        except SystemExit as refused:
            assert "yardstick" in str(refused)
        else:
            raise AssertionError(bad)


def edit_log(path, change):
    """Rewrite a log with ``change(record)`` applied to every record of it."""
    lines = [json.loads(line) for line in Path(path).read_text().splitlines()]
    for line in lines:
        change(line)
    Path(path).write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_a_bonus_plan_is_computed_for_every_arm_from_the_armies_its_log_keeps(tmp_path, capsys):
    import plan_pay

    rounds = [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)]] * 2
    for arm in ("F", "G", "old"):
        write_arm(tmp_path, arm, 10, rounds)

    def weekly(record):  # a day line every day: the log keeps each week's start, here day 21
        if record["event"] == "start":
            record.update(day_lines=True, parity_measure="field", parity_scales=[2000, 4000, 9000])
        if record["event"] == "game":
            record["field"]["red"]["21"], record["field"]["blue"]["21"] = [300, 5200], [5200, 300]
            if record["update"] == 12:
                record["field"]["red"]["21"] = [600, 5200]

    def planned(record):  # G is paid on day 21 too, a tenth as much
        if record["event"] == "start":
            record.update(parity_days=[7, 14, 21, 28], parity_weights=[0.5, 0.5, 0.05, 0.5],
                          parity_scales=[2000, 4000, 6000, 9000])

    edit_log(tmp_path / "arms/F/log.jsonl", weekly)
    edit_log(tmp_path / "arms/G/log.jsonl", weekly)
    edit_log(tmp_path / "arms/G/log.jsonl", planned)
    out = tmp_path / "pay.json"
    arguments = [str(tmp_path), "--parent-updates", "10", "--early", "1-1", "--late", "2-2", "--json", str(out)]
    assert plan_pay.main(arguments + ["--plan-of", "G", "--part", "early=7,14,28"]) == 0
    report = json.loads(out.read_text())
    assert report["parts"] == {"whole": [7, 14, 21, 28], "early": [7, 14, 28], "rest": [21]}
    assert abs(report["most"]["whole"] - 1.55) < 1e-9 and abs(report["most"]["rest"] - 0.05) < 1e-9
    # Red's heroes carry 400, nothing and 300 on days 7, 14 and 21, blue's 1800, 2600 and 5200; day 28 has no figure.
    early = (0.5 * 400 / 2000 + 0.0 + 0.5 * 1800 / 2000 + 0.5 * 2600 / 4000) / 2
    rest = (0.05 * 300 / 6000 + 0.05 * 5200 / 6000) / 2
    for arm in "FG":  # F is paid on three days only and is read by G's plan all the same
        first = report["arms"][arm]["rounds"]["1"]
        assert first["seats"] == 4  # the two games from generated starts
        assert abs(first["early"] - early) < 1e-9 and abs(first["rest"] - rest) < 1e-9
        assert abs(first["whole"] - early - rest) < 1e-9
        rises = report["arms"][arm]["rises"]
        assert abs(rises["rest"]["rise"] - 0.05 * 300 / 6000 / 2) < 1e-9 and abs(rises["early"]["rise"]) < 1e-12
    # A log without a line every day keeps days 7, 14 and 28 alone: no figure for a sum over day 21.
    old = report["arms"]["old"]["rounds"]["1"]
    assert old["whole"] is None and old["rest"] is None and abs(old["early"] - early) < 1e-9
    assert report["arms"]["old"]["rises"]["rest"] == {"early": None, "late": None, "rise": None}
    text = capsys.readouterr().out
    assert "old: its log does not keep every day of: whole, rest" in text and "at most whole 1.55 (4 days)" in text
    # F's own plan, read from another stage's log by its path: three days, no rest.
    assert plan_pay.main(arguments + ["--plan-of", str(tmp_path / "arms/F/log.jsonl")]) == 0
    report = json.loads(out.read_text())
    assert report["parts"] == {"whole": [7, 14, 28]} and abs(report["arms"]["old"]["rounds"]["2"]["whole"] - early) < 1e-9
    for bad, said in ((["--plan-of", "nothing"], "neither an arm"), (["--plan-of", "old"], "no bonus plan"),
                      (["--plan-of", "G", "--part", "early=7,99"], "--part"),
                      (["--plan-of", "G", "--part", "a=7", "--part", "b=7,14"], "another part"),
                      (["--plan-of", "G", "--part", "rest=7"], "--part")):
        try:
            plan_pay.main(arguments + bad)
        except SystemExit as refused:
            assert said in str(refused), (bad, str(refused))
        else:
            raise AssertionError(bad)


def test_two_arms_round_is_compared_game_by_game(tmp_path, capsys):
    import same_games

    rounds = [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)]] * 2
    write_arm(tmp_path, "A", 10, rounds)
    write_arm(tmp_path, "B", 10, [[(9.0, 9.0), (9.0, 9.0), (9.0, 9.0)]] * 2)  # paid otherwise: the same games
    write_arm(tmp_path, "C", 10, rounds)
    write_arm(tmp_path, "other", 10, rounds, seed=300)  # another seed: other job draws
    replace_a_failed_game(tmp_path / "arms/B/log.jsonl", 11, 2)  # one of B's games failed; another draw was played

    def changed(record):
        if record["event"] == "game" and record["update"] == 11:
            if record["number"] == 0:
                record["day"] = 39
            if record["number"] == 1:
                record["parity"]["blue"]["14"] = [3001, 2000]
            if record["number"] == 2:  # the same game by what is compared
                record["reason"] = "another"
                record["parity"]["red"]["56"] = [1, 2]  # a later day one log keeps and the other does not

    edit_log(tmp_path / "arms/C/log.jsonl", changed)
    logs = {arm: tmp_path / "arms" / arm / "log.jsonl" for arm in ("A", "B", "C", "other")}
    out = tmp_path / "same.json"
    assert same_games.main([str(logs["A"]), str(logs["B"]), str(logs["C"]), str(logs["other"]), "--update", "11",
                            "--json", str(out)]) == 0
    report = json.loads(out.read_text())["logs"]
    b, c, other = (report[str(logs[arm])] for arm in ("B", "C", "other"))
    assert (b["games"], b["both"], b["same"], b["same_also_in_reason_and_decisions"]) == (3, 2, 2, 2)
    assert (c["both"], c["same"], c["same_also_in_reason_and_decisions"]) == (3, 1, 0)
    assert c["differ"] == {"status": 0, "day": 1, "outcomes": 0, "armies": 1}
    assert (other["both"], other["same"]) == (0, 0)
    assert "the same game in 1 of 3 (differing: day 1, armies 1)" in capsys.readouterr().out
    # The round after is untouched in C: the same three games.
    assert same_games.main([str(logs["A"]), str(logs["C"]), "--update", "12", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["logs"][str(logs["C"])]["same"] == 3
    try:
        same_games.main([str(logs["A"]), str(logs["C"]), "--update", "99"])
    except SystemExit as refused:
        assert "no admitted game" in str(refused)
    else:
        raise AssertionError("an update the reference has not played")


def test_the_day_curve_reads_evaluations_and_training_logs(tmp_path, capsys):
    import day_curve

    def line(day, own, other, heroes=1):
        return {"kind": "day", "day": day, "player": 1, "totals": [
            {"player": 0, "heroes": 2, "towns": 2, "hero_total_strength": other, "garrison_strength": 0},
            {"player": 1, "heroes": heroes, "towns": 1, "hero_total_strength": own - 100, "garrison_strength": 100}]}

    folder = tmp_path / "nk-run"
    folder.mkdir()
    traces = [{"number": 1, "policy": "p", "battles": [line(1, 1000, 2000), line(2, 1200, 2400), {"kind": "start"},
                                                      line(2, 9, 9), {"kind": "day", "day": 3, "player": 1, "failure": "x"}]},
              {"number": 2, "policy": "p", "battles": [line(1, 3000, 4000, heroes=0)]},
              {"number": 3, "policy": "p", "battles": None}]
    (folder / "traces.jsonl").write_text("".join(json.dumps(trace) + "\n" for trace in traces))
    (folder / "games.jsonl").write_text("")
    write_arm(tmp_path, "A", 10, [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)]])
    out = tmp_path / "curve.json"
    assert day_curve.main([str(folder), str(tmp_path / "arms" / "A"), "--starts", "nk-", "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    first = report["nk-run:p"]["1"]
    assert first["games"] == 2 and first["policy"][1] == 2000 and first["nullkiller"][1] == 3000
    assert first["heroless"] == 1 and first["towns"] == [1.0, 2.0]
    assert report["nk-run:p"]["2"] == {"games": 1, "policy": [1200] * 3, "nullkiller": [2400] * 3, "heroless": 0,
                                       "towns": [1.0, 2.0]}  # a day's first line counts; a failure has no figure
    assert "3" not in report["nk-run:p"]
    log = report[str(tmp_path / "arms" / "A" / "log.jsonl")]
    assert log["7"]["seats"] == 4 and log["7"]["own"][1] == 1500 and "28" not in log  # the two nk- games, both seats
    assert "against Nullkiller" in capsys.readouterr().out
    assert day_curve.main([str(folder), str(tmp_path / "arms" / "A"), "--measure", "field", "--json", str(out)]) == 0
    report = json.loads(out.read_text())  # the heroes alone: 100 less than the whole in the evaluation's lines
    assert report["nk-run:p"]["1"]["policy"][1] == 1900 and report["nk-run:p"]["1"]["nullkiller"][1] == 3000
    assert report[str(tmp_path / "arms" / "A" / "log.jsonl")]["14"]["own"] == [0, 1300, 2600]
    assert "field armies" in capsys.readouterr().out
    assert day_curve.main([str(folder), "--days", "2"]) == 0
    rows = capsys.readouterr().out.split("towns\n")[1].splitlines()
    assert len(rows) == 1 and rows[0].split()[:2] == ["2", "1"]  # only the day asked for: day 2, one game


def write_evaluation(root, policy, rows):
    """An evaluation folder and its battle report. ``rows``: (map, side, result, state at day 14, heroes at day 7,
    recruited, towns taken)."""
    folder = root / f"nk-{policy}"
    folder.mkdir()
    games, traces, parity = [], [], []
    for number, (name, side, result, state, heroes, recruited, towns) in enumerate(rows):
        games.append({"number": number, "policy": policy, "map": name, "focal": side, "result": result,
                      "enemy_town_captures": [[30, "town"]] * towns,
                      "mechanics": {"recruited_accepted": {"0": recruited}}})
        day_lines = [] if heroes is None else [{"kind": "day", "day": 7, "player": 0, "totals": [
            {"player": 0, "heroes": heroes}, {"player": 1, "heroes": 2}]}]
        traces.append({"number": number, "battles": day_lines})
        parity.append({"number": number, "parity": {"7": ["ahead", 0.9], "14": [state, None], "28": ["cut_before", None]}})
    (folder / "games.jsonl").write_text("".join(json.dumps(row) + "\n" for row in games))
    (folder / "traces.jsonl").write_text("".join(json.dumps(row) + "\n" for row in traces))
    Path(str(folder) + "-report.json").write_text(json.dumps({"parity": parity}))
    return folder


def test_the_gates_reader_counts_the_benchmark_measures_and_pairs_map_sides(tmp_path, capsys):
    import gates

    base = [("m1", "red", "loss", "behind", 1, 0, 0), ("m1", "blue", "loss", "lost_before", 0, 0, 0),
            ("m2", "red", "loss", "behind", 1, 4, 0), ("m2", "blue", "cutoff", "ahead", None, 9, 1)]
    better = [("m1", "red", "win", "won_before", 1, 3, 1), ("m1", "blue", "loss", "ahead", 1, 2, 0),
              ("m2", "red", "loss", "ahead", 1, 4, 0), ("m2", "blue", "loss", "behind", 0, 9, 0)]
    folders = [write_evaluation(tmp_path, "base", base), write_evaluation(tmp_path, "new", better),
               write_evaluation(tmp_path, "new2", better)]
    out = tmp_path / "gates.json"
    assert gates.main([*map(str, folders), "--reference", "base", "--contrast", "setting=new:base,new2:base",
                       "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    counts = report["policies"]["base"]["counts"]
    assert (counts["games"], counts["wins"], counts["losses"], counts["cutoffs"]) == (4, 0, 3, 1)
    assert counts["at or above parity, day 14"] == 1 and counts["Nullkiller won before day 14"] == 1
    assert counts["no hero at day 7"] == 1 and counts["recruited anything"] == 2
    assert counts["took a Nullkiller town"] == 1 and counts["at or above parity, day 28"] == 0
    new = report["policies"]["new"]["counts"]
    assert new["wins"] == 1 and new["at or above parity, day 14"] == 3 and new["recruited anything"] == 4
    against = report["against_reference"]["new"]
    assert (against["at or above parity, day 14"]["only_policy"], against["at or above parity, day 14"]["only_reference"]) == (3, 1)
    assert (against["no hero at day 7"]["only_policy"], against["no hero at day 7"]["only_reference"]) == (0, 1)  # m2 blue: not measured for base
    assert "at or above parity, day 28" not in against  # no game of either has a figure there
    pooled = report["contrasts"]["setting"]["at or above parity, day 14"]
    assert (pooled["with"], pooled["without"], pooled["pairs_with"], pooled["pairs_without"]) == (6, 2, 2, 0)
    assert abs(pooled["p"] - 2 * (1 + 8 + 28) / 256) < 1e-12
    assert report["policies"]["new"]["gates"] == {"G1 alive at day 14": False, "G2 keeps pace": False,
                                                   "G3 wins appear": False, "G4 more wins than losses": False}
    assert "gates met: none" in capsys.readouterr().out
    # the gates themselves, from counts
    met = gates.gates_met({"wins": 150, "losses": 80, "Nullkiller won before day 14": 20, "no hero at day 7": 10,
                           "recruited anything": 220, "at or above parity, day 14": 130,
                           "at or above parity, day 28": 118, "won": 150, "took a Nullkiller town": 90})
    assert all(met.values())
    assert gates.sign_test(0, 0) is None and gates.sign_test(5, 0) == 0.0625


REPOSITORY = Path(__file__).resolve().parents[1]


def stage_spec(tmp_path, **changes):
    spec = {"name": "trial", "parent": {"state": "stages/old/arms/P", "updates": 10}, "rounds": 2, "games": 3,
            "seed_base": 500, "common": "--both-seats --starts {curriculum}/maps/mix.json",
            "environment": {"HEROES_SEGMENT_WINDOWS": "512"},
            "arms": [{"name": "Ba"}, {"name": "La", "settings": "--day-lambda 0.95"},
                     {"name": "Bb", "seed_offset": 20}, {"name": "Lb", "settings": "--day-lambda 0.95", "seed_offset": 20}],
            "contrasts": {"day": [["La", "Ba"], ["Lb", "Bb"]]}, **changes}
    path = tmp_path / "trial.json"
    path.write_text(json.dumps(spec))
    return path


def test_a_stage_is_prepared_from_its_specification_and_never_overwritten(tmp_path, monkeypatch, capsys):
    import subprocess

    import pytest
    import stage

    artifacts = tmp_path / "artifacts"
    parent = artifacts / "claude-curriculum/stages/old/arms/P"
    (parent / "checkpoints").mkdir(parents=True)
    (parent / "checkpoints/update-000010.pt").write_bytes(b"weights at ten")
    # the parent trained on to 11: the arm's latest.json must come from its record of update 10
    (parent / "latest.json").write_text(json.dumps({"checkpoint": "checkpoints/update-000011.pt", "updates": 11}))
    (parent / "log.jsonl").write_text(json.dumps(
        {"event": "update", "update": 10, "weights_after": "abc", "progress": {
            "updates": 10, "games": 30, "decisions": 900, "optimizer_steps": 40}}) + "\n")
    monkeypatch.setenv("HEROES_ARTIFACTS", str(artifacts))
    monkeypatch.chdir(REPOSITORY)
    assert stage.main(["prepare", str(stage_spec(tmp_path))]) == 0
    printed = capsys.readouterr().out
    curriculum = artifacts / "claude-curriculum"
    source, folder = curriculum / "src-trial", curriculum / "stages/trial"
    assert subprocess.run(["shasum", "-a", "256", "-c", "--quiet", "SOURCE.sha256"], cwd=source).returncode == 0
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert (source / "SOURCE.commit").read_text().strip() == head and (source / "heroes/train.py").is_file()
    for arm in ("Ba", "La", "Bb", "Lb"):
        assert (folder / "arms" / arm / "checkpoints/update-000010.pt").read_bytes() == b"weights at ten"
        assert json.loads((folder / "arms" / arm / "latest.json").read_text()) == {
            "checkpoint": "checkpoints/update-000010.pt", "weights_sha256": "abc", "updates": 10, "games": 30,
            "decisions": 900, "optimizer_steps": 40}
    written = json.loads((folder / "spec.json").read_text())
    assert written["commit"] == head and written["common"].endswith(f"{curriculum}/maps/mix.json")
    assert written["pipeline"] == stage.DEFAULT_PIPELINE and written["evaluate"]["seed"] == 2026130201
    job = (folder / "job.sh").read_text()
    assert f"cd {source} || exit 1" in job and "FIRST=${1:-1}; LAST=${2:-2}" in job
    assert "--arms Ba La Bb Lb --first $FIRST --last $LAST --seed-base 500 --parent-updates 10 --games 3" in job
    assert "--arm 'La=--day-lambda 0.95' --arm 'Lb=--day-lambda 0.95' --seed-offset Bb=20 --seed-offset Lb=20" in job
    assert f"--common '--both-seats --starts {curriculum}/maps/mix.json'" in job
    assert "HEROES_SEGMENT_WINDOWS=512 tools/experiments/launchd_run.sh trial " in printed
    assert "launchd_run.sh trialev " in printed and "tools/experiments/stage.py after" in printed
    with pytest.raises(SystemExit, match="exists already"):
        stage.main(["prepare", str(stage_spec(tmp_path))])


def test_a_stage_specification_is_checked_before_anything_is_made(tmp_path, monkeypatch):
    import pytest
    import stage

    monkeypatch.setenv("HEROES_ARTIFACTS", str(tmp_path / "artifacts"))
    monkeypatch.chdir(REPOSITORY)
    for changes, message in (
            ({"name": "bad name"}, "needs a name"),
            ({"arms": [{"name": "A"}, {"name": "A"}]}, "distinct names"),
            ({"arms": [{"name": "A", "parent": {"state": "x", "updates": 11}}], "contrasts": {}}, "another update"),
            ({"contrasts": {"day": [["La", "Zz"]]}}, "not two of the arms"),
            ({"evaluate": {"updates": [13]}}, "not one the stage trains"),
            ({}, "does not exist")):  # the parent's checkpoint
        with pytest.raises(SystemExit, match=message):
            stage.main(["prepare", str(stage_spec(tmp_path, **changes))])
    assert not (tmp_path / "artifacts").exists()


def test_a_stage_is_prepared_with_some_of_its_arms_and_its_arms_are_trained_on_in_a_new_stage(
        tmp_path, monkeypatch, capsys):
    import subprocess

    import pytest
    import stage

    artifacts = tmp_path / "artifacts"
    curriculum = artifacts / "claude-curriculum"
    parent = curriculum / "stages/old/arms/P"
    (parent / "checkpoints").mkdir(parents=True)
    (parent / "checkpoints/update-000010.pt").write_bytes(b"weights at ten")
    (parent / "latest.json").write_text(json.dumps({"checkpoint": "checkpoints/update-000010.pt", "updates": 10}))
    monkeypatch.setenv("HEROES_ARTIFACTS", str(artifacts))
    monkeypatch.chdir(REPOSITORY)
    path = stage_spec(tmp_path, evaluate={"updates": [12]})
    # Some of the arms under another name: the specification's order, and of each contrast the pairs among them.
    for arms, message in ((["La", "Zz"], "not distinct arms among Ba La Bb Lb"), (["La", "La"], "not distinct arms")):
        with pytest.raises(SystemExit, match=message):
            stage.main(["prepare", str(path), "--name", "part", "--arms", *arms])
    with pytest.raises(SystemExit, match="needs a name"):
        stage.main(["prepare", str(path), "--name", "a part"])
    assert not (curriculum / "stages/part").exists() and not (curriculum / "stages/trial").exists()
    assert stage.main(["prepare", str(path), "--name", "part", "--arms", "Lb", "La", "Ba"]) == 0
    folder = curriculum / "stages/part"
    written = json.loads((folder / "spec.json").read_text())
    assert (written["name"], written["of"], [arm["name"] for arm in written["arms"]]) == ("part", "trial", ["Ba", "La", "Lb"])
    assert written["contrasts"] == {"day": [["La", "Ba"]]} and sorted(p.name for p in (folder / "arms").iterdir()) == [
        "Ba", "La", "Lb"]
    assert "--arms Ba La Lb --first $FIRST" in (folder / "job.sh").read_text()
    assert "launchd_run.sh part " in capsys.readouterr().out and (curriculum / "src-part/SOURCE.commit").is_file()
    # The stage trained its two rounds; one arm's parent trained on beyond them.
    for arm, weights in (("Ba", b"Ba at twelve"), ("La", b"La at twelve"), ("Lb", b"Lb at twelve")):
        (folder / "arms" / arm / "checkpoints/update-000012.pt").write_bytes(weights)
        (folder / "arms" / arm / "latest.json").write_text(json.dumps(
            {"checkpoint": "checkpoints/update-000012.pt", "updates": 12, "games": 36}))
    # Trained on: each arm from its own state, its own settings, the seeds going on, the last update evaluated.
    assert stage.main(["extend", str(folder), "part2"]) == 0
    second = curriculum / "stages/part2"
    written = json.loads((second / "spec.json").read_text())
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert (written["name"], written["rounds"], written["seed_base"], written["parent"]["updates"]) == ("part2", 2, 502, 12)
    assert written["extends"] == {"stage": "part", "updates": 12} and "of" not in written and written["commit"] == head
    assert written["evaluate"]["updates"] == [14] and written["contrasts"] == {"day": [["La", "Ba"]]}
    assert [(arm["name"], arm["settings"], arm["seed_offset"], arm["parent"]) for arm in written["arms"]] == [
        (name, settings, offset, {"state": str(folder / "arms" / name), "updates": 12})
        for name, settings, offset in (("Ba", "", 0), ("La", "--day-lambda 0.95", 0), ("Lb", "--day-lambda 0.95", 20))]
    for arm in ("Ba", "La", "Lb"):
        assert (second / "arms" / arm / "checkpoints/update-000012.pt").read_bytes() == f"{arm} at twelve".encode()
        assert json.loads((second / "arms" / arm / "latest.json").read_text())["updates"] == 12
    job = (second / "job.sh").read_text()
    assert "--arms Ba La Lb --first $FIRST --last $LAST --seed-base 502 --parent-updates 12 --games 3" in job
    assert "FIRST=${1:-1}; LAST=${2:-2}" in job and "--seed-offset Lb=20" in job and f"cd {curriculum}/src-part2" in job
    assert written["common"] == json.loads((folder / "spec.json").read_text())["common"]
    # Fewer arms, other rounds; an arm that is not the stage's; never over a stage that exists.
    assert stage.main(["extend", str(folder), "part3", "--arms", "La", "--rounds", "5"]) == 0
    written = json.loads((curriculum / "stages/part3/spec.json").read_text())
    assert ([arm["name"] for arm in written["arms"]], written["rounds"], written["seed_base"]) == (["La"], 5, 502)
    assert written["contrasts"] == {} and written["evaluate"]["updates"] == [17]
    with pytest.raises(SystemExit, match="not distinct arms among Ba La Lb"):
        stage.main(["extend", str(folder), "part4", "--arms", "Bb"])
    with pytest.raises(SystemExit, match="exists already"):
        stage.main(["extend", str(folder), "part2"])
    assert not (curriculum / "stages/part4").exists()
    # An arm whose state has no record of the stage's last update is refused, and nothing is made.
    (folder / "arms/La/latest.json").write_text(json.dumps({"checkpoint": "checkpoints/update-000011.pt", "updates": 11}))
    (folder / "arms/La/log.jsonl").write_text("")
    with pytest.raises(SystemExit, match="has no record of update 12"):
        stage.main(["extend", str(folder), "part5"])
    assert not (curriculum / "stages/part5").exists() and not (curriculum / "src-part5").exists()


def test_the_follow_up_reads_the_training_and_stops_on_what_is_wrong(tmp_path, monkeypatch):
    import stage

    artifacts = tmp_path / "artifacts"
    monkeypatch.setenv("HEROES_ARTIFACTS", str(artifacts))
    spec = stage.read_spec(stage_spec(tmp_path), artifacts, artifacts / "claude-curriculum")
    folder = tmp_path / "stage"
    rounds = [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)]] * 2
    for arm in spec["arms"]:
        write_arm(folder, arm["name"], 10, rounds, seed=500 + arm["seed_offset"])
        (folder / "arms" / arm["name"] / "latest.json").write_text(json.dumps({"updates": 12}))
    (folder / "analysis").mkdir()
    spec.update(stage=str(folder), source=str(REPOSITORY), python=sys.executable)
    spec["readout"].update(early="1-1", late="2-2")
    (folder / "spec.json").write_text(json.dumps(spec))
    (folder / "job.log").write_text("...\nLAUNCHD-RUN-EXIT 0\n")
    assert stage.after(folder, poll=0.01) == 0
    status = (folder / "after.status").read_text()
    assert "training readout: exit 0; validity: every update passed" in status and "the follow-up is done" in status
    report = json.loads((folder / "analysis/training_readout.json").read_text())
    assert report["contrasts"]["day"]["reading"] == "no effect shown"
    # an arm that did not reach the last update stops the follow-up before any evaluation
    (folder / "arms/Lb/latest.json").write_text(json.dumps({"updates": 11}))
    assert stage.after(folder, poll=0.01) == 1
    assert "stopped: arms not at update 12: {'Lb': 11}" in (folder / "after.status").read_text()
    # so does a training job that did not exit with 0
    (folder / "arms/Lb/latest.json").write_text(json.dumps({"updates": 12}))
    (folder / "job.log").write_text("...\nLAUNCHD-RUN-EXIT 1\n")
    assert stage.after(folder, poll=0.01) == 1
    assert "stopped: the training job did not exit with 0" in (folder / "after.status").read_text()
    # and so does a failed game that the trainer replaced, unless the specification allows for it
    (folder / "job.log").write_text("...\nLAUNCHD-RUN-EXIT 0\n")
    replace_a_failed_game(folder / "arms/Lb/log.jsonl", 11, 1)
    assert stage.after(folder, poll=0.01) == 1
    assert (folder / "after.status").read_text().splitlines()[-1].endswith(
        "stopped: the training readout found problems (analysis/training_readout.txt)")
    spec["readout"]["failed_allowed"] = 1
    (folder / "spec.json").write_text(json.dumps(spec))
    assert stage.after(folder, poll=0.01) == 0
    assert "training readout: exit 0; validity: every update passed; 2 notes" in (folder / "after.status").read_text()
    assert len(json.loads((folder / "analysis/training_readout.json").read_text())["notes"]) == 2


def test_a_stage_is_resumed_after_a_restart_only_where_a_job_neither_ended_nor_runs(tmp_path, capsys):
    import stage

    folder = tmp_path / "stage"
    (folder / "evals").mkdir(parents=True)
    spec = {"name": "trial", "source": str(tmp_path / "source"), "python": "/python", "environment": {"A": 1}}
    (folder / "spec.json").write_text(json.dumps(spec))
    calls = []

    def start(given, label, log, command):
        calls.append((label, Path(log).name, command))
        return 0, f"started {label}"

    def resume(running=(), dry=False):
        calls.clear()
        return stage.resume(folder, dry=dry, running=lambda label: label in running, start=start)

    # A stage that was prepared and never started: both jobs.
    assert resume() == ["trial", "trialev"]
    assert calls == [("trial", "job.log", ["/bin/sh", str(folder / "job.sh")]),
                     ("trialev", "after.log", ["/python", "tools/experiments/stage.py", "after", str(folder)])]
    # The machine went down in training: neither log has an end. The first job's log is kept under another name.
    (folder / "job.log").write_text("start arm=Ba round=3\n")
    (folder / "after.status").write_text("12:00 trial: the follow-up started; waiting for the training job\n")
    before = (folder / "resume.status").read_text()
    assert resume(dry=True) == ["trial", "trialev"] and calls == []
    assert (folder / "job.log").is_file() and not (folder / "job.log.1").exists()  # a dry run changes nothing
    assert (folder / "resume.status").read_text() == before
    assert resume() == ["trial", "trialev"]
    assert (folder / "job.log.1").read_text() == "start arm=Ba round=3\n" and not (folder / "job.log").exists()
    # A second time: the next free name.
    (folder / "job.log").write_text("start arm=Ba round=7\n")
    assert resume(running=("trialev",)) == ["trial"] and (folder / "job.log.2").read_text().endswith("round=7\n")
    # A line that only quotes the launcher's mark is no end of this job: the follow-up's wait and resume read the
    # end the same way.
    (folder / "job.log").write_text("12:00 the job before ended: LAUNCHD-RUN-EXIT 0\n")
    assert stage.end_mark(folder / "job.log") is None and stage.end_mark(folder / "no-such.log") is None
    assert resume(running=("trialev",)) == ["trial"] and (folder / "job.log.3").is_file()
    (folder / "job.log").write_text("LAUNCHD-RUN-EXIT 1\nstarted again\nthe job before: LAUNCHD-RUN-EXIT 0\n"
                                    "LAUNCHD-RUN-EXIT 0\n")
    assert stage.end_mark(folder / "job.log") == "LAUNCHD-RUN-EXIT 0"
    # Jobs that run are left alone.
    (folder / "job.log").write_text("start arm=Ba round=9\n")
    assert resume(running=("trial", "trialev")) == [] and (folder / "job.log").is_file()
    # The training ended by itself; the follow-up was in an evaluation: that folder is moved aside, a finished one
    # and the reports beside it stay.
    (folder / "job.log").write_text("...\nLAUNCHD-RUN-EXIT 0\n")
    for name, summary in (("nk-1-Ba-12", True), ("nk-1-La-12", False)):
        (folder / "evals" / name).mkdir()
        (folder / "evals" / name / "games.jsonl").write_text("{}\n")
        if summary:
            (folder / "evals" / name / "summary.json").write_text("{}")
    (folder / "evals/nk-1-Ba-12-report.json").write_text("{}")
    assert resume() == ["trialev"]
    kept = sorted(path.name for path in (folder / "evals").iterdir())
    assert kept[0].startswith("interrupted-") and kept[0].endswith("-nk-1-La-12") and kept[1:] == [
        "nk-1-Ba-12", "nk-1-Ba-12-report.json"]
    assert (folder / "evals" / kept[0] / "games.jsonl").is_file()
    # A training job that ended with an error, and a follow-up that stopped on a problem, are for a person to read.
    (folder / "job.log").write_text("...\nLAUNCHD-RUN-EXIT 1\n")
    with (folder / "after.status").open("a") as stream:
        stream.write("12:30 trial: the follow-up started; waiting for the training job\n12:31 stopped: arms not at update 12\n")
    assert resume() == []
    # A later run of the follow-up that neither stopped nor finished is resumed; one that finished is not.
    with (folder / "after.status").open("a") as stream:
        stream.write("13:00 trial: the follow-up started; waiting for the training job\n13:01 the training job ended\n")
    assert resume() == ["trialev"]
    with (folder / "after.status").open("a") as stream:
        stream.write("13:30 trial: the follow-up is done\n")
    assert resume() == []
    text = (folder / "resume.status").read_text()
    assert "nothing to start" in text and "launchd job local.heroes.trialev: exit 0; started trialev" in text
    assert "dry run" not in text and "the interrupted training job's log is kept as job.log.1" in text
    # A launcher that fails is an error.
    with (folder / "after.status").open("a") as stream:
        stream.write("14:00 trial: the follow-up started; waiting for the training job\n")
    try:
        stage.resume(folder, running=lambda label: False, start=lambda *given: (1, "no"))
    except SystemExit as refused:
        assert "could not be started" in str(refused)
    else:
        raise AssertionError("a failed launch")
    capsys.readouterr()


def test_the_campaign_resume_script_says_what_it_would_start_and_starts_nothing_when_dry(tmp_path):
    import plistlib
    import shutil
    import subprocess

    import pytest

    if shutil.which("launchctl") is None or not Path("/usr/libexec/PlistBuddy").is_file():
        pytest.skip("the jobs are launchd's")
    artifacts = tmp_path / "artifacts"
    state, stages, launcher = (artifacts / "claude-curriculum/chain", artifacts / "claude-curriculum/stages",
                               artifacts / "launchd")
    for folder in (state, stages / "trial", launcher):
        folder.mkdir(parents=True)
    (stages / "trial/spec.json").write_text(json.dumps(
        {"name": "trial-resumetest", "source": str(tmp_path), "python": sys.executable, "environment": {}}))
    (state / "active.txt").write_text("# the stages\n\ntrial\nabsent\n")
    for label, log in (("resumetest-ended", "a start\nLAUNCHD-RUN-EXIT 0\n"), ("resumetest-cut", "a start\n"),
                       ("resumetest-quotes", "12:00 the training job ended: LAUNCHD-RUN-EXIT 0\n")):
        (tmp_path / f"{label}.log").write_text(log)
        (launcher / f"local.heroes.{label}.plist").write_bytes(plistlib.dumps(
            {"Label": f"local.heroes.{label}", "StandardOutPath": str(tmp_path / f"{label}.log")}))
    (state / "active_jobs.txt").write_text(
        "resumetest-ended\nresumetest-cut\nresumetest-quotes\nresumetest-nofiles")  # no last newline
    script = REPOSITORY / "tools/experiments/resume_campaign.sh"
    environment = {"HOME": str(tmp_path / "home"), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                   "HEROES_ARTIFACTS": str(artifacts), "HEROES_PYTHON": sys.executable}
    done = subprocess.run(["/bin/sh", str(script), "--dry"], env=environment, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    for expected in ("stage absent: not prepared; skipped",
                     "dry run: would start local.heroes.trial-resumetest (log job.log)",
                     "dry run: would start local.heroes.trial-resumetestev (log after.log)",
                     "job resumetest-ended: ended by itself (LAUNCHD-RUN-EXIT 0)",
                     "dry run: would start local.heroes.resumetest-cut again",
                     "dry run: would start local.heroes.resumetest-quotes again",  # it only quotes another's mark
                     "job resumetest-nofiles: no launcher files; skipped"):
        assert expected in done.stdout, (expected, done.stdout)
    assert (state / "resume.log").read_text() == done.stdout
    # Nothing was started or changed: no status file in the stage, no log emptied, no agent file.
    assert sorted(path.name for path in (stages / "trial").iterdir()) == ["spec.json"]
    assert (tmp_path / "resumetest-cut.log").read_text() == "a start\n" and not (tmp_path / "home").exists()
    assert subprocess.run(["/bin/sh", str(script), "--everything"], env=environment, capture_output=True).returncode == 2


def test_the_benchmark_command_names_the_checkpoint_the_guard_and_the_plan(tmp_path):
    import stage

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"jobs": [{"map_path": "/m/a"}, {"map_path": "/m/a"}, {"map_path": "/m/b"}]}))
    assert stage.plan_maps(plan) == ["/m/a", "/m/b"]
    spec = {"stage": "/s", "python": "py", "vcmi": "/v", "evaluate": {"seed": 77, "workers": 24}}
    label, out, checkpoint, command = stage.benchmark_command(spec, "Ta", 2108, "guard+rules", ["/m/a", "/m/b"])
    assert label == "Ta-2108" and str(out) == "/s/evals/nk-77-Ta-2108"
    assert str(checkpoint) == "/s/arms/Ta/checkpoints/update-002108.pt"
    assert command[:4] == ["py", "tools/experiments/nullkiller.py", "--policy", "Ta-2108=/s/arms/Ta/checkpoints/update-002108.pt"]
    assert command[command.index("--maps") + 1:command.index("--seed")] == ["/m/a", "/m/b"]
    assert command[command.index("--guard") + 1] == "guard+rules" and command[-2:] == ["--out", "/s/evals/nk-77-Ta-2108"]
    assert "--guard" not in stage.benchmark_command(spec, "Ta", 2108, None, ["/m/a"])[3]
    assert "--day-lines" not in command
    spec["evaluate"]["day_lines"] = True
    assert "--day-lines" in stage.benchmark_command(spec, "Ta", 2108, None, ["/m/a"])[3]


def test_the_tracked_stage_specifications_are_valid(tmp_path):
    import stage

    artifacts = tmp_path / "artifacts"
    files = sorted((REPOSITORY / "experiments").glob("*.json"))
    assert files
    for path in files:
        spec = stage.read_spec(path, artifacts, artifacts / "claude-curriculum")
        assert spec["name"] == path.stem
        command = stage.pipeline_command(spec, Path("/stage"), Path("/source"))
        assert command[command.index("--arms") + 1:command.index("--first")] == [arm["name"] for arm in spec["arms"]]
    signal = stage.read_spec(REPOSITORY / "experiments/signal1.json", artifacts, artifacts / "claude-curriculum")
    command = stage.pipeline_command(signal, Path("/stage"), Path("/source"))
    assert "TLb=--value-trunk 1 --day-lambda 0.95" in command and "TLb=20" in command and "Ba=20" not in command
    assert str(artifacts) in signal["common"] and "{" not in signal["common"]


def test_the_trainer_accepts_every_arm_of_the_tracked_specifications(tmp_path, monkeypatch):
    """Each arm's settings parse into a configuration, and its bonus plan is one the trainer can pay."""
    import shlex

    import heroes.train
    import stage
    from heroes.__main__ import main

    seen = []
    monkeypatch.setattr(heroes.train, "train", lambda config, games, **options: seen.append((config, games, options)))
    artifacts = tmp_path / "artifacts"
    plans, trunks, aparts, updates, growths, economies, gatherings, standings, guards = {}, {}, {}, {}, {}, {}, {}, {}, {}
    bands, threats, frozens, seats = {}, {}, {}, {}
    for path in sorted((REPOSITORY / "experiments").glob("*.json")):
        spec = stage.read_spec(path, artifacts, artifacts / "claude-curriculum")
        for arm in spec["arms"]:
            words = shlex.split(arm["settings"])
            for index, word in enumerate(words):  # a frozen opponent's checkpoint must exist: a stand-in file
                if word == "--frozen-opponent":
                    Path(words[index + 1]).parent.mkdir(parents=True, exist_ok=True)
                    Path(words[index + 1]).touch()
            main(["train", str(spec["games"]), "--games-per-update", str(spec["games"]), "--seed", "1", "--state",
                  str(tmp_path / "state"), *shlex.split(spec["common"]), *shlex.split(arm["settings"])])
            config = seen[-1][0]
            plans[(spec["name"], arm["name"])] = config.parity_plan()
            trunks[(spec["name"], arm["name"])] = config.ppo.value_trunk
            aparts[(spec["name"], arm["name"])] = config.ppo.clip_apart
            updates[(spec["name"], arm["name"])] = config.ppo
            growths[(spec["name"], arm["name"])] = (config.growth_bonus, config.growth_scale, config.day_lines)
            economies[(spec["name"], arm["name"])] = (config.economy_bonus, config.economy_scales, config.engine().economy)
            gatherings[(spec["name"], arm["name"])] = (config.gathering_bonus, config.gathering_limit)
            standings[(spec["name"], arm["name"])] = (config.standing_bonus, config.day_lines)
            guards[(spec["name"], arm["name"])] = config.guard
            bands[(spec["name"], arm["name"])] = (config.kl_band, config.kl_factor)
            threats[(spec["name"], arm["name"])] = (config.threat_levels, config.engine().threat_levels)
            frozens[(spec["name"], arm["name"])] = config.frozen_opponent
            seats[(spec["name"], arm["name"])] = config.both_seats
            assert config.battle_record and config.parity_plan().day_weights()
    later, field, base = plans[("growth1", "GLa")], plans[("growth1", "Fb")], plans[("signal1", "Ba")]
    assert (base.measure, base.days, base.day_weights(), base.complete, base.every_day) == (
        "whole", (7, 14, 28), (0.5, 0.5, 0.5), False, False)
    assert (field.measure, field.days, field.day_weights(), field.scales, field.complete, field.every_day) == (
        "field", (7, 14, 28), (0.5, 0.5, 0.5), base.scales, False, True)
    assert later.measure == "field" and later.complete and later.every_day and later.days == tuple(range(7, 365, 7))
    # A winner's completion counts an unreached day as the arm's credit by game day would have.
    assert later.decay == 0.95 and plans[("growth1", "Ga")].decay == 1.0
    assert plans[("growth1", "Ga")] == type(later)(**{**later.__dict__, "decay": 1.0})
    weights = dict(zip(later.days, later.day_weights()))
    scales = dict(zip(later.days, later.scales))
    assert all(weights[day] == (0.5 if day in (7, 14, 28) else 0.05) for day in later.days)
    assert (scales[7], scales[14], scales[21], scales[28], scales[56], scales[364]) == (4400, 5100, 10300, 15500,
                                                                                        31000, 201500)
    assert plans[("growth1t", "GLa")] == later
    assert {trunks[(name, arm)] for name, arm in trunks if name == "growth1t"} == {1.0}
    assert {trunks[(name, arm)] for name, arm in trunks if name == "growth1"} == {0.0}
    # The value head is clipped apart from the policy in growth1's arms (and in the arms that train growth1's rule
    # on); A1's arms and growth1t's keep one norm.
    assert {name for (name, arm), apart in aparts.items() if apart and not name.startswith("plancheck")} == {
        "growth1", "growth1b", "step1", "gather1", "reuse1", "big1-1", "tourcheck", "tour1-1",
        "tourstand1-1", "kl1-1", "kl2-1", "threat1-1", "stkl1-1", "targetcheck", "targets1-1", "exploit1-1",
        "restless1-1", "fights1-1", "fights2-1"}
    assert {arm for (name, arm), apart in aparts.items() if apart and name == "step1"} == {"SGa", "SGb"}
    assert {arm for (name, arm), apart in aparts.items() if apart and name == "gather1"} == {"PGa", "PGb"}
    assert {arm for (name, arm), apart in aparts.items() if apart and name == "reuse1"} == {"RGa", "RGb"}
    assert all(aparts[("growth1", arm)] for name, arm in aparts if name == "growth1")
    assert {arm for (name, arm), apart in aparts.items() if apart and name == "plancheck3"} == {"PFs", "PNs", "PFu", "PNu"}
    assert (trunks[("plancheck3", "PNt")], trunks[("plancheck3", "PNu")], trunks[("plancheck3", "PNs")]) == (1.0, 1.0, 0.0)
    # growth1b trains both stages' arms on: each with the bonus plan and the update of the stage it comes from, from
    # its own state there, on seeds of its own. A1's arms differ by the day line every day, which their log keeps.
    further = stage.read_spec(REPOSITORY / "experiments/growth1b.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in further["arms"]] == [cell + replicate for replicate in "ab"
                                                        for cell in ("B", "L", "F", "FL", "G", "GL")]
    for arm in further["arms"]:
        name, origin = arm["name"], "signal1" if arm["name"][0] in "BL" else "growth1"
        assert updates[("growth1b", name)] == updates[(origin, name)]
        assert plans[("growth1b", name)] == type(later)(**{**plans[(origin, name)].__dict__, "every_day": True})
        assert arm["parent"] == {"state": f"stages/{origin}/arms/{name}", "updates": 2108}
        assert arm["seed_offset"] == (200 if name.endswith("b") else 0)  # nine further stages of 12 rounds fit
    assert (further["seed_base"], further["rounds"], further["evaluate"]["updates"]) == (2026130512, 12, [2120])
    assert not any(aparts[("growth1b", arm)] for arm in ("Ba", "La", "Bb", "Lb"))
    # Part of it under another name: the arms asked for and the contrasts' pairs among them.
    part = stage.narrowed(further, "long2-1", ["Fb", "Bb", "Fa", "Ba"])
    assert (part["name"], part["of"], [arm["name"] for arm in part["arms"]]) == ("long2-1", "growth1b", ["Ba", "Fa", "Bb", "Fb"])
    assert part["contrasts"] == {"F": [["Fa", "Ba"], ["Fb", "Bb"]]}
    # daily1 is growth1b's whole-army arms with the daily bonus for army growth and nothing else changed: the same
    # parents, update, parity bonus and seeds, so that each arm plays its control's job draws. Only daily1's arms and
    # the plan check's arm are paid for growth.
    daily = stage.read_spec(REPOSITORY / "experiments/daily1.json", artifacts, artifacts / "claude-curriculum")
    controls = {"Da": "Ba", "DLa": "La", "Db": "Bb", "DLb": "Lb"}
    assert [arm["name"] for arm in daily["arms"]] == list(controls)
    by_name = {arm["name"]: arm for arm in further["arms"]}
    for arm in daily["arms"]:
        control = by_name[controls[arm["name"]]]
        assert updates[("daily1", arm["name"])] == updates[("growth1b", control["name"])]
        assert plans[("daily1", arm["name"])] == plans[("growth1b", control["name"])]
        assert (arm["parent"], arm["seed_offset"]) == (control["parent"], control["seed_offset"])
        assert arm["settings"] == control["settings"] + " --growth-bonus 0.2 --growth-scale 1000"
    assert (daily["seed_base"], daily["rounds"], daily["evaluate"], daily["common"]) == (
        further["seed_base"], further["rounds"], further["evaluate"], further["common"])
    assert {key for key, (bonus, _, _) in growths.items() if bonus} == {
        ("daily1", "Da"), ("daily1", "DLa"), ("daily1", "Db"), ("daily1", "DLb"), ("growthcheck", "GB"),
        ("econ1", "Ea"), ("econ1", "ELa"), ("econ1", "Eb"), ("econ1", "ELb"), ("econcheck", "EC"),
        ("disc1", "KEa"), ("disc1", "KEb")}
    assert {growths[key] for key in growths if growths[key][0]} == {(0.2, 1000.0, True)}
    check = stage.read_spec(REPOSITORY / "experiments/growthcheck.json", artifacts, artifacts / "claude-curriculum")
    assert check["arms"][0]["parent"] == by_name["Ba"]["parent"] and check["arms"][0]["settings"] == daily["arms"][0]["settings"]
    assert check["common"] == further["common"] + " --keep-game-files" and check["games"] == 12
    # econ1 is daily1 with the daily bonus for the economy's growth and the runtime that records the economy, and
    # nothing else changed: each arm plays its daily1 control's job draws. econcheck is growthcheck likewise, on its
    # seeds. Only their arms are paid for the economy.
    old, new = "runtime/claude-nk-days-v1/", "runtime/claude-nk-econ-v1/"
    econ = stage.read_spec(REPOSITORY / "experiments/econ1.json", artifacts, artifacts / "claude-curriculum")
    paired = {"Ea": "Da", "ELa": "DLa", "Eb": "Db", "ELb": "DLb"}
    assert [arm["name"] for arm in econ["arms"]] == list(paired)
    daily_arms = {arm["name"]: arm for arm in daily["arms"]}
    for arm in econ["arms"]:
        control = daily_arms[paired[arm["name"]]]
        assert updates[("econ1", arm["name"])] == updates[("daily1", control["name"])]
        assert plans[("econ1", arm["name"])] == plans[("daily1", control["name"])]
        assert (arm["parent"], arm["seed_offset"]) == (control["parent"], control["seed_offset"])
        assert arm["settings"] == control["settings"] + " --economy-bonus 0.2,0.2 --economy-scales 1000,1000"
    assert (econ["seed_base"], econ["rounds"], econ["evaluate"], econ["readout"]) == (
        daily["seed_base"], daily["rounds"], daily["evaluate"], daily["readout"])
    assert econ["common"] == daily["common"].replace(old, new) and econ["vcmi"] == daily["vcmi"].replace(old, new)
    probe = stage.read_spec(REPOSITORY / "experiments/econcheck.json", artifacts, artifacts / "claude-curriculum")
    assert (probe["seed_base"], probe["games"], probe["rounds"], probe["parent"]) == (
        check["seed_base"], check["games"], check["rounds"], check["parent"])
    assert probe["common"] == check["common"].replace(old, new) and probe["vcmi"] == check["vcmi"].replace(old, new)
    assert probe["arms"][0]["settings"] == check["arms"][0]["settings"] + " --economy-bonus 0.2,0.2 --economy-scales 1000,1000"
    assert {key for key, (bonus, _, _) in economies.items() if bonus} == {
        ("econ1", "Ea"), ("econ1", "ELa"), ("econ1", "Eb"), ("econ1", "ELb"), ("econcheck", "EC"),
        ("disc1", "KEa"), ("disc1", "KEb")}
    assert {economies[key] for key in economies if economies[key][0]} == {((0.2, 0.2), (1000.0, 1000.0), True)}
    # disc1 is each control's arm with a discount per game day and nothing else changed: Ka and Kb growth1b's Ba
    # and Bb (as long2-1 trains them), KEa and KEb econ1's Ea and Eb, with the same parents and seeds, so that each
    # plays its control's job draws; all on the runtime that records the economy. Only its arms are discounted.
    import dataclasses
    discounted = stage.read_spec(REPOSITORY / "experiments/disc1.json", artifacts, artifacts / "claude-curriculum")
    sources = {"Ka": ("growth1b", by_name["Ba"]), "KEa": ("econ1", econ["arms"][0]),
                "Kb": ("growth1b", by_name["Bb"]), "KEb": ("econ1", econ["arms"][2])}
    assert [arm["name"] for arm in discounted["arms"]] == list(sources)
    for arm in discounted["arms"]:
        origin, control = sources[arm["name"]]
        assert (control["name"], updates[("disc1", arm["name"])].day_discount) == (
            {"Ka": "Ba", "KEa": "Ea", "Kb": "Bb", "KEb": "Eb"}[arm["name"]], 0.95)
        assert updates[("disc1", arm["name"])] == dataclasses.replace(updates[(origin, control["name"])], day_discount=0.95)
        assert plans[("disc1", arm["name"])] == type(base)(**{**plans[(origin, control["name"])].__dict__, "decay": 0.95})
        assert (arm["parent"], arm.get("seed_offset", 0)) == (control["parent"], control.get("seed_offset", 0))
        assert arm["settings"] == control["settings"] + " --day-discount 0.95"
    assert (discounted["seed_base"], discounted["rounds"], discounted["evaluate"], discounted["readout"]) == (
        econ["seed_base"], econ["rounds"], econ["evaluate"], econ["readout"])
    assert discounted["common"] == econ["common"] and discounted["vcmi"] == econ["vcmi"]
    assert {key for key, ppo in updates.items() if ppo.day_discount != 1} == {
        ("disc1", "Ka"), ("disc1", "KEa"), ("disc1", "Kb"), ("disc1", "KEb")}
    # step1 is each control's arm with a learning rate of 1e-2 instead of 3e-3 and nothing else changed: growth1b's
    # Ba, Ga, Bb and Gb as long2-1 trains them, with the same parents, bonus plans and seeds, so that each plays its
    # control's job draws, on the runtime that records the economy. Only its arms take the larger step.
    stepped = stage.read_spec(REPOSITORY / "experiments/step1.json", artifacts, artifacts / "claude-curriculum")
    steps = {"SBa": "Ba", "SGa": "Ga", "SBb": "Bb", "SGb": "Gb"}
    assert [arm["name"] for arm in stepped["arms"]] == list(steps)
    for arm in stepped["arms"]:
        control = by_name[steps[arm["name"]]]
        assert updates[("growth1b", control["name"])].learning_rate == 3e-3
        assert updates[("step1", arm["name"])] == dataclasses.replace(updates[("growth1b", control["name"])],
                                                                      learning_rate=1e-2)
        assert plans[("step1", arm["name"])] == plans[("growth1b", control["name"])]
        assert (arm["parent"], arm.get("seed_offset", 0)) == (control["parent"], control.get("seed_offset", 0))
        assert arm["settings"] == control["settings"] + " --learning-rate 1e-2"
    assert (stepped["seed_base"], stepped["rounds"], stepped["evaluate"]) == (
        further["seed_base"], further["rounds"], further["evaluate"])
    assert stepped["common"] == further["common"].replace(old, new) and stepped["vcmi"] == further["vcmi"].replace(old, new)
    assert stepped["contrasts"] == {}  # the controls train in long2-1; pair_read.py reads the pairs
    assert {key for key, ppo in updates.items() if ppo.learning_rate == 1e-2} == {("step1", arm) for arm in steps}
    # gather1 is the same four controls' arms with the bonus for what the heroes gather and nothing else changed: the
    # same parents, update, bonus plans and seeds, on the runtime that records the economy. Only its arms are paid.
    gathered = stage.read_spec(REPOSITORY / "experiments/gather1.json", artifacts, artifacts / "claude-curriculum")
    pickers = {"PBa": "Ba", "PGa": "Ga", "PBb": "Bb", "PGb": "Gb"}
    assert [arm["name"] for arm in gathered["arms"]] == list(pickers)
    for arm in gathered["arms"]:
        control = by_name[pickers[arm["name"]]]
        assert updates[("gather1", arm["name"])] == updates[("growth1b", control["name"])]
        assert plans[("gather1", arm["name"])] == plans[("growth1b", control["name"])]
        assert (arm["parent"], arm.get("seed_offset", 0)) == (control["parent"], control.get("seed_offset", 0))
        assert arm["settings"] == control["settings"] + " --gathering-bonus 0.05"
    assert (gathered["seed_base"], gathered["rounds"], gathered["evaluate"], gathered["readout"]) == (
        stepped["seed_base"], stepped["rounds"], stepped["evaluate"], stepped["readout"])
    assert gathered["common"] == stepped["common"] and gathered["vcmi"] == stepped["vcmi"]
    assert gathered["contrasts"] == {}  # the controls train in long2-1; pair_read.py reads the pairs
    assert {key: value for key, value in gatherings.items() if value[0]} == {
        ("gather1", arm): (0.05, 30) for arm in pickers}
    # reuse1 is the same four controls' arms with six passes over each batch instead of two and nothing else
    # changed: the same parents, learning rate, KL target, bonus plans and seeds, on the runtime that records the
    # economy. Only its arms make six passes.
    reused = stage.read_spec(REPOSITORY / "experiments/reuse1.json", artifacts, artifacts / "claude-curriculum")
    passes = {"RBa": "Ba", "RGa": "Ga", "RBb": "Bb", "RGb": "Gb"}
    assert [arm["name"] for arm in reused["arms"]] == list(passes)
    for arm in reused["arms"]:
        control = by_name[passes[arm["name"]]]
        assert (updates[("growth1b", control["name"])].epochs, updates[("growth1b", control["name"])].target_kl) == (2, 0.02)
        assert updates[("reuse1", arm["name"])] == dataclasses.replace(updates[("growth1b", control["name"])], epochs=6)
        assert plans[("reuse1", arm["name"])] == plans[("growth1b", control["name"])]
        assert (arm["parent"], arm.get("seed_offset", 0)) == (control["parent"], control.get("seed_offset", 0))
        assert arm["settings"] == control["settings"] + " --epochs 6"
    assert (reused["seed_base"], reused["rounds"], reused["evaluate"], reused["readout"]) == (
        stepped["seed_base"], stepped["rounds"], stepped["evaluate"], stepped["readout"])
    assert reused["common"] == stepped["common"] and reused["vcmi"] == stepped["vcmi"]
    assert reused["contrasts"] == {}  # the controls train in long2-1; pair_read.py reads the pairs
    assert {key for key, ppo in updates.items() if ppo.epochs == 6} == {("reuse1", arm) for arm in passes}
    # big1-1 trains long2-1's Ga and Gb on from 2120 as controls, unchanged, beside SGa and SGb, the same arms with
    # the zero-sum standing: the same parents, update, bonus plans and seeds, so that each treatment arm plays its
    # control's job draws, on the seeds an extension of long2-1 would have had. Only SGa and SGb are paid the standing.
    big = stage.read_spec(REPOSITORY / "experiments/big1-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in big["arms"]] == ["Ga", "SGa", "Gb", "SGb"]
    big_arms = {arm["name"]: arm for arm in big["arms"]}
    for name in ("Ga", "Gb"):
        arm, control = big_arms[name], by_name[name]
        assert updates[("big1-1", name)] == updates[("growth1b", name)]
        assert plans[("big1-1", name)] == plans[("growth1b", name)]
        # --clip-apart is in big1-1's common settings, and in growth1b's G arms' own.
        assert arm["settings"] + " --clip-apart" == control["settings"]
        assert arm.get("seed_offset", 0) == control["seed_offset"]
        assert arm["parent"] == {"state": f"stages/long2-1/arms/{name}", "updates": 2120}
        treated = big_arms["S" + name]
        assert treated["settings"] == arm["settings"] + " --standing-bonus 2"
        assert (treated["parent"], treated.get("seed_offset", 0)) == (arm["parent"], arm.get("seed_offset", 0))
        assert updates[("big1-1", "S" + name)] == updates[("big1-1", name)]
        assert plans[("big1-1", "S" + name)] == plans[("big1-1", name)]
    assert (big["seed_base"], big["rounds"], big["evaluate"]["updates"]) == (further["seed_base"] + 12, 12, [2132])
    assert big["common"] == stepped["common"] + " --clip-apart" and big["vcmi"] == stepped["vcmi"]
    assert big["evaluate"]["guard"] == stepped["evaluate"]["guard"] and big["readout"] == stepped["readout"]
    assert big["contrasts"] == {"standing": [["SGa", "Ga"], ["SGb", "Gb"]]}
    assert {key: value for key, value in standings.items() if value[0]} == {
        ("big1-1", "SGa"): (2.0, True), ("big1-1", "SGb"): (2.0, True),
        ("tourstand1-1", "STa"): (2.0, True), ("tourstand1-1", "STb"): (2.0, True),
        ("stkl1-1", "STKa"): (2.0, True), ("stkl1-1", "STKb"): (2.0, True),
        ("targetcheck", "MC"): (2.0, True), ("targetcheck", "SC"): (2.0, True),
        ("targets1-1", "TTa"): (2.0, True), ("targets1-1", "TTb"): (2.0, True),
        ("exploit1-1", "XSa"): (2.0, True), ("exploit1-1", "XSb"): (2.0, True),
        ("restless1-1", "RTa"): (2.0, True), ("restless1-1", "RTb"): (2.0, True),
        ("fights1-1", "FTa"): (2.0, True), ("fights1-1", "FTb"): (2.0, True),
        ("fights2-1", "FWa"): (2.0, True), ("fights2-1", "FWb"): (2.0, True)}
    # tourcheck's two arms are big1-1's Ga on twelve draws of their own, with and without the guard's tour rule.
    from heroes.game import guard as interaction_guard
    check = stage.read_spec(REPOSITORY / "experiments/tourcheck.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in check["arms"]] == ["TC", "NC"] and check["common"] == big["common"]
    assert check["arms"][0]["settings"] == big_arms["Ga"]["settings"] + " --tour --keep-game-files"
    assert check["arms"][1]["settings"] == big_arms["Ga"]["settings"]
    assert updates[("tourcheck", "TC")] == updates[("tourcheck", "NC")] == updates[("big1-1", "Ga")]
    assert {key for key, name in guards.items() if interaction_guard.tour(name)} == {
        ("tourcheck", "TC"), ("tour1-1", "Ta"), ("tour1-1", "Tb"), ("tourstand1-1", "STa"), ("tourstand1-1", "STb"),
        ("stkl1-1", "STKa"), ("stkl1-1", "STKb"), ("targetcheck", "MC"), ("targetcheck", "SC"),
        ("targets1-1", "TTa"), ("targets1-1", "TTb"), ("exploit1-1", "XSa"), ("exploit1-1", "XSb"),
        ("restless1-1", "RTa"), ("restless1-1", "RTb"), ("fights1-1", "FTa"), ("fights1-1", "FTb"),
        ("fights2-1", "FWa"), ("fights2-1", "FWb")}
    assert {key for key, name in guards.items() if interaction_guard.targets(name)} == {
        ("targetcheck", "MC"), ("targets1-1", "TTa"), ("targets1-1", "TTb"), ("restless1-1", "RTa"),
        ("restless1-1", "RTb"), ("fights1-1", "FTa"), ("fights1-1", "FTb"), ("fights2-1", "FWa"),
        ("fights2-1", "FWb")}
    assert {key: interaction_guard.restless(name) for key, name in guards.items()
            if interaction_guard.restless(name)} == {("restless1-1", "RTa"): 2, ("restless1-1", "RTb"): 2,
                                                     ("fights1-1", "FTa"): 2, ("fights1-1", "FTb"): 2,
                                                     ("fights2-1", "FWa"): 2, ("fights2-1", "FWb"): 2}
    assert {key: interaction_guard.fights(name) for key, name in guards.items()
            if interaction_guard.fights(name)} == {("fights1-1", "FTa"): 8, ("fights1-1", "FTb"): 8,
                                                   ("fights2-1", "FWa"): 8, ("fights2-1", "FWb"): 8}
    assert {key: interaction_guard.towns(name) for key, name in guards.items()
            if interaction_guard.towns(name)} == {("fights2-1", "FWa"): 8, ("fights2-1", "FWb"): 8}
    assert guards[("tourcheck", "NC")] == guards[("big1-1", "Ga")] == interaction_guard.version(reorders=2,
                                                                                                useful_windows=True)
    # tour1-1's arms are big1-1's Ga and Gb with the tour and four stack moves a day, on their job draws (big1-1's Ga
    # and Gb are the controls), and their benchmark uses the guard they train with.
    tour = stage.read_spec(REPOSITORY / "experiments/tour1-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in tour["arms"]] == ["Ta", "Tb"]
    for name, control in (("Ta", "Ga"), ("Tb", "Gb")):
        arm = next(arm for arm in tour["arms"] if arm["name"] == name)
        assert arm["settings"] == big_arms[control]["settings"] + " --tour --stack-moves 4"
        assert (arm["parent"], arm.get("seed_offset", 0)) == (big_arms[control]["parent"],
                                                              big_arms[control].get("seed_offset", 0))
        assert updates[("tour1-1", name)] == updates[("big1-1", control)]
        assert plans[("tour1-1", name)] == plans[("big1-1", control)]
        assert guards[("tour1-1", name)] == interaction_guard.version(**tour["evaluate"]["guard"]) == (
            interaction_guard.version(stack_moves=4, reorders=2, useful_windows=True, tour=True))
    assert (tour["seed_base"], tour["rounds"], tour["games"]) == (big["seed_base"], big["rounds"], big["games"])
    assert (tour["common"], tour["vcmi"], tour["readout"]) == (big["common"], big["vcmi"], big["readout"])
    assert {**tour["evaluate"], "guard": big["evaluate"]["guard"]} == big["evaluate"] and tour["contrasts"] == {}
    # tourstand1-1's arms are big1-1's SGa and SGb with the walk, as tour1-1's are its Ga and Gb: on the same job
    # draws, they complete a two-by-two (the walk or not, the standing or not), benchmarked as tour1-1's.
    both = stage.read_spec(REPOSITORY / "experiments/tourstand1-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in both["arms"]] == ["STa", "STb"]
    for name, standing, walk in (("STa", "SGa", "Ta"), ("STb", "SGb", "Tb")):
        arm = next(arm for arm in both["arms"] if arm["name"] == name)
        walked = next(arm for arm in tour["arms"] if arm["name"] == walk)
        assert arm["settings"] == big_arms[standing]["settings"] + " --tour --stack-moves 4" == (
            walked["settings"].replace(" --tour", " --standing-bonus 2 --tour"))
        assert (arm["parent"], arm.get("seed_offset", 0)) == (big_arms[standing]["parent"],
                                                              big_arms[standing].get("seed_offset", 0))
        assert updates[("tourstand1-1", name)] == updates[("big1-1", standing)]
        assert plans[("tourstand1-1", name)] == plans[("big1-1", standing)]
        assert guards[("tourstand1-1", name)] == guards[("tour1-1", walk)]
    assert {key: value for key, value in both.items() if key not in ("name", "note", "arms")} == {
        key: value for key, value in tour.items() if key not in ("name", "note", "arms")}
    # kl1-1's arms are big1-1's Ga and Gb at 2132 with a step size that follows the measured KL, on the job draws of
    # big1-2's Ga and Gb, which are their controls: everything else is big1's, and only they have a band.
    kl = stage.read_spec(REPOSITORY / "experiments/kl1-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in kl["arms"]] == ["KGa", "KGb"]
    for name, control in (("KGa", "Ga"), ("KGb", "Gb")):
        arm = next(arm for arm in kl["arms"] if arm["name"] == name)
        assert arm["settings"] == big_arms[control]["settings"] + " --kl-band 0.002,0.006 --kl-factor 1.25"
        assert arm["parent"] == {"state": f"stages/big1-1/arms/{control}", "updates": 2132}
        assert arm.get("seed_offset", 0) == big_arms[control].get("seed_offset", 0)
        assert updates[("kl1-1", name)] == updates[("big1-1", control)]
        assert plans[("kl1-1", name)] == plans[("big1-1", control)]
        assert guards[("kl1-1", name)] == guards[("big1-1", control)]
    assert {key: value for key, value in bands.items() if value[0]} == {
        ("kl1-1", "KGa"): ((0.002, 0.006), 1.25), ("kl1-1", "KGb"): ((0.002, 0.006), 1.25),
        ("kl2-1", "CGa"): ((0.002, 0.006), 1.25), ("kl2-1", "CGb"): ((0.002, 0.006), 1.25),
        ("stkl1-1", "STKa"): ((0.002, 0.006), 1.25), ("stkl1-1", "STKb"): ((0.002, 0.006), 1.25)}
    assert (kl["seed_base"], kl["rounds"], kl["games"]) == (big["seed_base"] + 12, big["rounds"], big["games"])
    assert (kl["common"], kl["vcmi"], kl["readout"], kl["environment"]) == (
        big["common"], big["vcmi"], big["readout"], big["environment"])
    assert kl["evaluate"] == {**big["evaluate"], "updates": [2144]} and kl["contrasts"] == {}
    # kl2-1's arms are kl1-1's with each tensor's Adam step held against its second moment and the per-step KL stop:
    # the same parents, draws, bonus plans and guard, and only they have either.
    capped = stage.read_spec(REPOSITORY / "experiments/kl2-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in capped["arms"]] == ["CGa", "CGb"]
    for name, banded in (("CGa", "KGa"), ("CGb", "KGb")):
        arm = next(arm for arm in capped["arms"] if arm["name"] == name)
        before = next(arm for arm in kl["arms"] if arm["name"] == banded)
        assert arm["settings"] == before["settings"] + " --adam-update-limit 1 --step-kl-stop 0.03"
        assert (arm["parent"], arm.get("seed_offset", 0)) == (before["parent"], before.get("seed_offset", 0))
        assert updates[("kl2-1", name)] == dataclasses.replace(updates[("kl1-1", banded)], adam_update_limit=1.0,
                                                               step_kl_stop=0.03)
        assert plans[("kl2-1", name)] == plans[("kl1-1", banded)]
        assert guards[("kl2-1", name)] == guards[("kl1-1", banded)]
    assert {key for key, ppo in updates.items() if ppo.adam_update_limit is not None or ppo.step_kl_stop is not None} \
        == {("kl2-1", "CGa"), ("kl2-1", "CGb"), ("stkl1-1", "STKa"), ("stkl1-1", "STKb")}
    assert {key: value for key, value in capped.items() if key not in ("name", "note", "arms")} == {
        key: value for key, value in kl.items() if key not in ("name", "note", "arms")}
    # stkl1-1's arms are tourstand1's STa and STb at 2156 with kl2's update (the band, the limit and the stop), on
    # the job draws of tourstand1-4 (tourstand1-1's seed base three segments on), whose STa and STb are their
    # controls in another stage: everything else is tourstand1's.
    stkl = stage.read_spec(REPOSITORY / "experiments/stkl1-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in stkl["arms"]] == ["STKa", "STKb"]
    for name, control, capped_arm in (("STKa", "STa", "CGa"), ("STKb", "STb", "CGb")):
        arm = next(arm for arm in stkl["arms"] if arm["name"] == name)
        walked = next(arm for arm in both["arms"] if arm["name"] == control)
        assert arm["settings"] == walked["settings"] + (
            " --kl-band 0.002,0.006 --kl-factor 1.25 --adam-update-limit 1 --step-kl-stop 0.03")
        assert arm["parent"] == {"state": f"stages/tourstand1-3/arms/{control}", "updates": 2156}
        assert arm.get("seed_offset", 0) == walked.get("seed_offset", 0)
        assert updates[("stkl1-1", name)] == dataclasses.replace(updates[("tourstand1-1", control)],
                                                                 adam_update_limit=1.0, step_kl_stop=0.03)
        assert updates[("stkl1-1", name)] == updates[("kl2-1", capped_arm)]
        assert plans[("stkl1-1", name)] == plans[("tourstand1-1", control)]
        assert guards[("stkl1-1", name)] == guards[("tourstand1-1", control)]
    assert (stkl["seed_base"], stkl["rounds"], stkl["games"]) == (both["seed_base"] + 36, both["rounds"], both["games"])
    assert stkl["evaluate"] == {**both["evaluate"], "updates": [2168]}
    assert {key: value for key, value in stkl.items() if key not in ("name", "note", "arms", "parent", "seed_base",
                                                                     "evaluate")} == {
        key: value for key, value in both.items() if key not in ("name", "note", "arms", "parent", "seed_base",
                                                                 "evaluate")}
    # targetcheck's two arms are tourstand1-4's STa at 2168 on twelve draws of their own, with and without the
    # guard's targets rule; targets1-1's are tourstand1's STa and STb from tourstand1-4's states at 2168 with the
    # rule, on the job draws of tourstand1's next segment (tourstand1-1's seed base four segments on), whose STa and
    # STb are their controls in another stage: everything else is tourstand1's, and the benchmark has the rule too.
    moved = stage.read_spec(REPOSITORY / "experiments/targetcheck.json", artifacts, artifacts / "claude-curriculum")
    walked = {arm["name"]: arm for arm in both["arms"]}
    assert [arm["name"] for arm in moved["arms"]] == ["MC", "SC"] and moved["common"] == both["common"]
    assert moved["arms"][0]["settings"] == walked["STa"]["settings"] + " --targets --keep-game-files"
    assert moved["arms"][1]["settings"] == walked["STa"]["settings"]
    assert moved["parent"] == {"state": "stages/tourstand1-4/arms/STa", "updates": 2168}
    assert (moved["rounds"], moved["games"], moved["pipeline"]) == (1, 12, check["pipeline"])
    assert updates[("targetcheck", "MC")] == updates[("targetcheck", "SC")] == updates[("tourstand1-1", "STa")]
    assert plans[("targetcheck", "MC")] == plans[("targetcheck", "SC")] == plans[("tourstand1-1", "STa")]
    assert guards[("targetcheck", "SC")] == guards[("tourstand1-1", "STa")]
    assert guards[("targetcheck", "MC")] == interaction_guard.version(stack_moves=4, reorders=2, useful_windows=True,
                                                                     tour=True, targets=True)
    targeted = stage.read_spec(REPOSITORY / "experiments/targets1-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in targeted["arms"]] == ["TTa", "TTb"]
    for name, control in (("TTa", "STa"), ("TTb", "STb")):
        arm = next(arm for arm in targeted["arms"] if arm["name"] == name)
        assert arm["settings"] == walked[control]["settings"] + " --targets"
        assert arm["parent"] == {"state": f"stages/tourstand1-4/arms/{control}", "updates": 2168}
        assert arm.get("seed_offset", 0) == walked[control].get("seed_offset", 0)
        assert updates[("targets1-1", name)] == updates[("tourstand1-1", control)]
        assert plans[("targets1-1", name)] == plans[("tourstand1-1", control)]
        assert guards[("targets1-1", name)] == interaction_guard.version(**targeted["evaluate"]["guard"]) == (
            interaction_guard.version(stack_moves=4, reorders=2, useful_windows=True, tour=True, targets=True))
    assert (targeted["seed_base"], targeted["rounds"], targeted["games"]) == (
        both["seed_base"] + 48, both["rounds"], both["games"])
    assert targeted["evaluate"] == {**both["evaluate"], "updates": [2180],
                                    "guard": {**both["evaluate"]["guard"], "targets": True}}
    assert {key: value for key, value in targeted.items() if key not in ("name", "note", "arms", "parent",
                                                                         "seed_base", "evaluate")} == {
        key: value for key, value in both.items() if key not in ("name", "note", "arms", "parent", "seed_base",
                                                                 "evaluate")}
    # restless1-1's arms are targets1's TTa and TTb from targets1-1's states at 2180 with the restless rule's second
    # form, on the job draws of targets1's next segment (targets1-1's seed base one segment on), whose TTa and TTb are
    # their controls in another stage: everything else is targets1's, and the benchmark has the rule too.
    resting = stage.read_spec(REPOSITORY / "experiments/restless1-1.json", artifacts, artifacts / "claude-curriculum")
    targets_arms = {arm["name"]: arm for arm in targeted["arms"]}
    assert [arm["name"] for arm in resting["arms"]] == ["RTa", "RTb"]
    for name, control in (("RTa", "TTa"), ("RTb", "TTb")):
        arm = next(arm for arm in resting["arms"] if arm["name"] == name)
        assert arm["settings"] == targets_arms[control]["settings"] + " --restless 2"
        assert arm["parent"] == {"state": f"stages/targets1-1/arms/{control}", "updates": 2180}
        assert arm.get("seed_offset", 0) == targets_arms[control].get("seed_offset", 0)
        assert updates[("restless1-1", name)] == updates[("targets1-1", control)]
        assert plans[("restless1-1", name)] == plans[("targets1-1", control)]
        assert guards[("restless1-1", name)] == interaction_guard.version(**resting["evaluate"]["guard"]) == (
            interaction_guard.version(stack_moves=4, reorders=2, useful_windows=True, tour=True, targets=True,
                                      restless=2))
    assert (resting["seed_base"], resting["rounds"], resting["games"]) == (
        targeted["seed_base"] + 12, targeted["rounds"], targeted["games"])
    assert resting["evaluate"] == {**targeted["evaluate"], "updates": [2192],
                                   "guard": {**targeted["evaluate"]["guard"], "restless": 2}}
    assert {key: value for key, value in resting.items() if key not in ("name", "note", "arms", "parent",
                                                                        "seed_base", "evaluate")} == {
        key: value for key, value in targeted.items() if key not in ("name", "note", "arms", "parent", "seed_base",
                                                                     "evaluate")}
    # fights1-1's arms are restless1-1's with the guard's fights rule at level 8, on the runtime that sends each hero's
    # threat levels: the same parents, draws and benchmark update, the benchmark with the rule and on that runtime.
    fighting = stage.read_spec(REPOSITORY / "experiments/fights1-1.json", artifacts, artifacts / "claude-curriculum")
    resting_arms = {arm["name"]: arm for arm in resting["arms"]}
    assert [arm["name"] for arm in fighting["arms"]] == ["FTa", "FTb"]
    for name, other in (("FTa", "RTa"), ("FTb", "RTb")):
        arm = next(arm for arm in fighting["arms"] if arm["name"] == name)
        assert {**arm, "name": other, "settings": arm["settings"].removesuffix(" --fights 8")} == resting_arms[other]
        assert arm["settings"].endswith(" --fights 8")
        assert updates[("fights1-1", name)] == updates[("restless1-1", other)]
        assert plans[("fights1-1", name)] == plans[("restless1-1", other)]
        assert guards[("fights1-1", name)] == interaction_guard.version(**fighting["evaluate"]["guard"]) == (
            guards[("restless1-1", other)] + "+fights-8")
    runtime = str(artifacts / "runtime/claude-nk-fights-v2/bin/vcmiclient")
    assert fighting["vcmi"] == runtime and fighting["common"] == resting["common"].replace(resting["vcmi"], runtime)
    assert fighting["evaluate"] == {**resting["evaluate"], "guard": {**resting["evaluate"]["guard"], "fights": 8}}
    assert {key: value for key, value in fighting.items() if key not in ("name", "note", "arms", "common", "vcmi",
                                                                         "evaluate")} == {
        key: value for key, value in resting.items() if key not in ("name", "note", "arms", "common", "vcmi",
                                                                    "evaluate")}
    # fights2-1's arms are restless1-1's with both the fights and the towns rule at level 8, on the runtime that sends
    # the towns' levels too: the same parents, draws and benchmark update, the benchmark with both rules and on that
    # runtime, and the update's segments as restless1-1's from its restart (64 windows; journal, 2026-12-13).
    sieging = stage.read_spec(REPOSITORY / "experiments/fights2-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in sieging["arms"]] == ["FWa", "FWb"]
    for name, other in (("FWa", "RTa"), ("FWb", "RTb")):
        arm = next(arm for arm in sieging["arms"] if arm["name"] == name)
        assert arm["settings"].endswith(" --fights 8 --towns 8")
        assert {**arm, "name": other, "settings": arm["settings"].removesuffix(" --fights 8 --towns 8")} == (
            resting_arms[other])
        assert updates[("fights2-1", name)] == updates[("restless1-1", other)]
        assert plans[("fights2-1", name)] == plans[("restless1-1", other)]
        assert guards[("fights2-1", name)] == interaction_guard.version(**sieging["evaluate"]["guard"]) == (
            guards[("restless1-1", other)] + "+fights-8+towns-8")
    runtime = str(artifacts / "runtime/claude-nk-fights-v3/bin/vcmiclient")
    assert sieging["vcmi"] == runtime and sieging["common"] == resting["common"].replace(resting["vcmi"], runtime)
    assert sieging["evaluate"] == {**resting["evaluate"],
                                   "guard": {**resting["evaluate"]["guard"], "fights": 8, "towns": 8}}
    assert sieging["environment"] == {**resting["environment"], "HEROES_SEGMENT_WINDOWS": "64"}
    assert {key: value for key, value in sieging.items() if key not in ("name", "note", "arms", "common", "vcmi",
                                                                        "evaluate", "environment")} == {
        key: value for key, value in resting.items() if key not in ("name", "note", "arms", "common", "vcmi",
                                                                    "evaluate", "environment")}
    # exploit1-1's arms are tourstand1's STa and STb from tourstand1-4's states at 2168, each playing its own parent
    # there, frozen, instead of itself, and trained on its own seat alone, on the job draws of tourstand1's next
    # segment, whose STa and STb are their controls: everything else is tourstand1's, the benchmark's guard too.
    import dataclasses
    exploiting = stage.read_spec(REPOSITORY / "experiments/exploit1-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in exploiting["arms"]] == ["XSa", "XSb"]
    for name, control in (("XSa", "STa"), ("XSb", "STb")):
        arm = next(arm for arm in exploiting["arms"] if arm["name"] == name)
        parent = artifacts / "claude-curriculum" / f"stages/tourstand1-4/arms/{control}/checkpoints/update-002168.pt"
        assert arm["settings"] == walked[control]["settings"] + f" --games-per-minibatch 10 --frozen-opponent {parent}"
        assert arm["parent"] == {"state": f"stages/tourstand1-4/arms/{control}", "updates": 2168}
        assert arm.get("seed_offset", 0) == walked[control].get("seed_offset", 0)
        assert frozens[("exploit1-1", name)] == parent.resolve() and seats[("exploit1-1", name)] is False
        # One trajectory a game where the controls have two: half the games a minibatch keeps 20 steps an update.
        assert updates[("exploit1-1", name)] == dataclasses.replace(updates[("tourstand1-1", control)],
                                                                    games_per_minibatch=10)
        assert updates[("tourstand1-1", control)].games_per_minibatch == 20
        assert plans[("exploit1-1", name)] == plans[("tourstand1-1", control)]
        assert guards[("exploit1-1", name)] == guards[("tourstand1-1", control)]
    assert {key for key, path in frozens.items() if path is not None} == {("exploit1-1", "XSa"), ("exploit1-1", "XSb")}
    assert seats[("tourstand1-1", "STa")] is True and exploiting["common"] == both["common"].replace(" --both-seats", "")
    assert (exploiting["seed_base"], exploiting["rounds"], exploiting["games"]) == (
        both["seed_base"] + 48, both["rounds"], both["games"])
    assert exploiting["evaluate"] == {**both["evaluate"], "updates": [2180]}
    assert {key: value for key, value in exploiting.items() if key not in ("name", "note", "arms", "parent",
                                                                           "seed_base", "evaluate", "common")} == {
        key: value for key, value in both.items() if key not in ("name", "note", "arms", "parent", "seed_base",
                                                                 "evaluate", "common")}
    # threat1-1's arms are big1-1's Ga and Gb at 2132, their threat inputs zeroed, shown the threat levels on the
    # runtime that can show them, on the job draws of big1-2's Ga and Gb: everything else is big1's.
    threat = stage.read_spec(REPOSITORY / "experiments/threat1-1.json", artifacts, artifacts / "claude-curriculum")
    assert [arm["name"] for arm in threat["arms"]] == ["TGa", "TGb"]
    for name, control in (("TGa", "Ga"), ("TGb", "Gb")):
        arm = next(arm for arm in threat["arms"] if arm["name"] == name)
        assert arm["settings"] == big_arms[control]["settings"] + " --threat-levels"
        assert arm["parent"] == {"state": f"derived/threat-{control}-2132", "updates": 2132}
        assert arm.get("seed_offset", 0) == big_arms[control].get("seed_offset", 0)
        assert updates[("threat1-1", name)] == updates[("big1-1", control)]
        assert plans[("threat1-1", name)] == plans[("big1-1", control)]
        assert guards[("threat1-1", name)] == guards[("big1-1", control)]
    assert {key for key, value in threats.items() if value != (False, False)} == {("threat1-1", "TGa"),
                                                                                   ("threat1-1", "TGb")}
    assert all(threats[("threat1-1", name)] == (True, True) for name in ("TGa", "TGb"))
    assert (threat["seed_base"], threat["rounds"], threat["games"]) == (big["seed_base"] + 12, big["rounds"],
                                                                        big["games"])
    econ, shown = "runtime/claude-nk-econ-v1/bin/vcmiclient", "runtime/claude-nk-threat-v1/bin/vcmiclient"
    assert threat["common"] == big["common"].replace(econ, shown) != big["common"]
    assert threat["vcmi"] == big["vcmi"].replace(econ, shown) != big["vcmi"]
    assert (threat["readout"], threat["environment"], threat["pipeline"]) == (big["readout"], big["environment"],
                                                                              kl["pipeline"])
    assert threat["evaluate"] == {**big["evaluate"], "updates": [2144]} and threat["contrasts"] == {}
    staged = {**threat, "stage": str(tmp_path / "threat1-1")}  # as stage.py prepare sets it
    commands = {arm["name"]: stage.benchmark_command(staged, arm["name"], 2144, None, ["m.vmap"])[3]
                for arm in threat["arms"]}
    assert all(command.count("--threat-levels") == 1 for command in commands.values())
    assert all(command[command.index("--vcmi") + 1] == threat["vcmi"] for command in commands.values())
    kl_command = stage.benchmark_command({**kl, "stage": str(tmp_path / "kl1-1")}, "KGa", 2144, None, ["m.vmap"])[3]
    assert "--threat-levels" not in kl_command


def test_the_tour_report_pairs_two_arms_by_draw_and_counts_what_the_kept_games_resolved(tmp_path, capsys):
    import tour_report

    rounds = [[(0.2, 0.4), (0.6, 0.8), (1.5, 1.5)]]
    write_arm(tmp_path, "T", 10, rounds)
    write_arm(tmp_path, "N", 10, rounds)

    def counted(scale, walked):
        def change(record):
            if record["event"] == "game":
                record["choices"] = [scale * (record["number"] + 1), 2 * scale * (record["number"] + 1)]
                record["seconds"] = 10.0 * scale
                if walked:
                    record["tour_steps"] = {"red": record["number"] + 1, "blue": 0}
        return change

    edit_log(tmp_path / "arms/T/log.jsonl", counted(100, True))
    edit_log(tmp_path / "arms/N/log.jsonl", counted(400, False))
    engine = tmp_path / "kept" / "game-0000001" / "engine"
    engine.mkdir(parents=True)
    records = [{"kind": "result", "result": {"status": "opened", "accepted": True}},
               {"kind": "context", "context": {"kind": "town", "subject": "town-0", "panel": "overview"}},
               {"kind": "result", "result": {"status": "recruited", "accepted": True}}]
    messages = [{"kind": "init"}, {"kind": "message", "player": 0, "seq": 1,
                                   "message": {"type": "contextual", "records": records}},
                {"kind": "message", "player": 1, "seq": 2, "message": {"type": "contextual", "records": records[:1]}}]
    (engine / "contextual-replay.jsonl").write_text("".join(json.dumps(item) + "\n" for item in messages))
    out = tmp_path / "tour.json"
    assert tour_report.main([str(tmp_path / "arms/T/log.jsonl"), str(tmp_path / "arms/N/log.jsonl"), "--update", "11",
                             "--kept", str(tmp_path / "kept"), "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["paired"] == {"draws": 3, "decision_share": 0.25, "seconds_share": 0.25}
    tour, control = report["tour"], report["control"]
    assert (tour["seats"], tour["decisions"], control["decisions"]) == (6, 250.0, 1000.0)
    assert (tour["tour_steps"], control["tour_steps"], control["tour_share"]) == (0.5, None, None)
    assert (tour["built"], tour["built_mean"], tour["recruited"], tour["recruited_none"], tour["hired"]) == (2.0, 2, 5.0, 1, 0)
    assert (tour["seconds"], control["seconds"], tour["days"]) == (1000.0, 4000.0, 366)
    assert report["kept"] == {"games": 1, "statuses": [{"opened": 1, "recruited": 1}, {"opened": 1}],
                              "windows": [{"town/overview": 1}, {}]}
    assert "a seat's decisions with the tour as a share of without, median 0.25" in capsys.readouterr().out
