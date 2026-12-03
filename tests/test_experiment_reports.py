"""The read-only report tools of the experiment tree: training_readout.py and gates.py, on written logs."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "experiments"))


def game(update, number, start, bonuses, *, status="truncated", recruited=(True, True), seed=7):
    """A training game record as the trainer logs it, with what the readout reads."""
    seats = {seat: {"recruited": {"0": 5} if has else {}, "enemy_town_seen_day": None, "enemy_town_captures": []}
             for seat, has in zip(("red", "blue"), recruited)}
    return {"event": "game", "number": number, "engine_seed": seed + number, "policy_seeds": [number, number + 1],
            "learner": "red", "status": status, "reason": "game_day_limit" if status == "truncated" else "natural_terminal",
            "day": 366 if status == "truncated" else 40, "update": update, "start": start,
            "parity_bonuses": dict(zip(("red", "blue"), bonuses)),
            "parity": {"red": {"7": [1000, 2000], "14": [2000, 3000], "28": None},
                       "blue": {"7": [2000, 1000], "14": [3000, 2000], "28": None}},
            "mechanics": seats}


def write_arm(root, arm, parent, rounds, *, seed=100, lam=1.0, break_chain=False, failed=0):
    """An arm's log: per round a start record, its games and the update. ``rounds``: per round a list of bonus pairs."""
    folder = root / "arms" / arm
    folder.mkdir(parents=True)
    weights, lines = "w0", []
    for index, bonuses in enumerate(rounds, 1):
        update = parent + index
        lines.append({"event": "start", "seed": seed + index, "weights": weights, "guard": "g", "parity_bonus": 0.5,
                      "progress": {"updates": update - 1}, "ppo": {"value_trunk": 0.0, "day_lambda": lam,
                                                                    "learning_rate": 0.003}})
        for number, pair in enumerate(bonuses):
            start = "nk-a" if number < len(bonuses) - 1 else "other"  # the last game is from another kind of start
            lines.append(game(update, number, start, pair, status="completed" if number == 0 else "truncated",
                              recruited=(number != 1, True), seed=seed + index))
        after = f"w{index}"
        lines.append({"event": "update", "update": update, "games": len(bonuses), "failed": failed, "optimizer_steps": 20,
                      "adam_steps_before": [index * 20 - 20], "adam_steps_after": [index * 20],
                      "initial_check": {"passed": True}, "approximate_kl": 0.001 * index, "value_loss": 0.05,
                      "weights_before": "broken" if break_chain and index == 2 else weights, "weights_after": after,
                      "value_readout": {"explained": 0.1 * index, "weight_to_day_28": 0.3,
                                        "weight_late_in_draws": 0.2}})
        weights = after
    (folder / "log.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))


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
    assert first["explained"] == 0.1 and first["kl"] == 0.001 and first["steps"] == 20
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
