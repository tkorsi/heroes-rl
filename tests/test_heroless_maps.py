"""The heroless map tool: one player's starting hero turned off, nothing else changed, and the start mix built on it."""
import json
from pathlib import Path
import sys
import zipfile

import pytest

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "tools" / "experiments"))
sys.path.insert(0, str(REPOSITORY))
import heroless_maps  # noqa: E402
from heroes import starts  # noqa: E402


def _map(path, generate=(True, True)):
    header = {"name": "test", "players": {
        "blue": {"canPlay": "PlayerOrAI", "mainTown": {"generateHero": generate[1], "l": 0, "x": 11, "y": 5}},
        "red": {"canPlay": "PlayerOrAI", "mainTown": {"generateHero": generate[0], "l": 0, "x": 7, "y": 26}}}}
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in (("header.json", json.dumps(header, indent="\t")), ("surface_terrain.json", "[[1, 2]]"),
                           ("objects.json", '[{"type": "town", "options": {"buildings": {"allOf": ["core:fort"]}}}]')):
            info = zipfile.ZipInfo(name, date_time=(2026, 11, 29, 2, 49, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
    return path


def _members(path):
    with zipfile.ZipFile(path) as archive:
        return [(info.filename, info.date_time, info.compress_type) for info in archive.infolist()], \
            {name: archive.read(name) for name in archive.namelist()}


def test_each_copy_turns_off_one_players_starting_hero_and_keeps_the_rest_of_the_map(tmp_path):
    source = _map(tmp_path / "rmg-a.vmap")
    out = tmp_path / "heroless"
    assert heroless_maps.main([str(out), str(source)]) == 0
    order, original = _members(source)
    for player, other in (("red", "blue"), ("blue", "red")):
        copy = out / f"rmg-a-{player}-heroless.vmap"
        copied_order, copied = _members(copy)
        assert copied_order == order  # same members, order, dates and compression
        assert copied["objects.json"] == original["objects.json"]
        assert copied["surface_terrain.json"] == original["surface_terrain.json"]
        header, before = json.loads(copied["header.json"]), json.loads(original["header.json"])
        assert header["players"][player]["mainTown"]["generateHero"] is False
        assert header["players"][other]["mainTown"]["generateHero"] is True
        before["players"][player]["mainTown"]["generateHero"] = False
        assert header == before  # nothing else in the header changed
    manifest = json.loads((out / "manifest.json").read_text())
    assert [(entry["player"], Path(entry["file"]).name) for entry in manifest["copies"]] == [
        ("red", "rmg-a-red-heroless.vmap"), ("blue", "rmg-a-blue-heroless.vmap")]
    assert all(len(entry["sha256"]) == 64 and entry["sha256"] != entry["source_sha256"] for entry in manifest["copies"])


def test_refusals_leave_no_partial_files(tmp_path):
    source = _map(tmp_path / "rmg-a.vmap", generate=(False, True))
    with pytest.raises(ValueError, match="red has no main town"):
        heroless_maps.main([str(tmp_path / "out"), str(source), "--players", "red"])
    assert not list((tmp_path / "out").glob("*.vmap")) and not list((tmp_path / "out").glob("*.part"))
    good = _map(tmp_path / "rmg-b.vmap")
    heroless_maps.main([str(tmp_path / "again"), str(good), "--players", "blue"])
    with pytest.raises(FileExistsError):
        heroless_maps.main([str(tmp_path / "again"), str(good), "--players", "blue"])
    with pytest.raises(SystemExit):
        heroless_maps.main([str(tmp_path / "x"), str(good), "--players", "green"])


def test_the_mix_gives_the_copies_their_share_out_of_the_generated_maps_weight_only(tmp_path):
    maps = [_map(tmp_path / f"rmg-{index}.vmap") for index in range(2)]
    layout = _map(tmp_path / "layout.vmap")
    parent = tmp_path / "parent.json"
    parent.write_text(json.dumps({"schema": starts.SCHEMA, "starts": [
        {"name": "nk-0", "file": str(maps[0]), "weight": 0.35}, {"name": "nk-1", "file": str(maps[1]), "weight": 0.35},
        {"name": "stage2/layout", "file": str(layout), "weight": 0.15}, {"name": "control", "file": None, "weight": 0.15}]}))
    out_mix = tmp_path / "mix.json"
    heroless_maps.main([str(tmp_path / "heroless"), *map(str, maps), "--mix", str(parent), "--share", "0.3",
                        "--out-mix", str(out_mix)])
    written = json.loads(out_mix.read_text())
    weights = {entry["name"]: entry["weight"] for entry in written["starts"]}
    assert weights["stage2/layout"] == 0.15 and weights["control"] == 0.15  # the other entries are untouched
    assert sum(weight for name, weight in weights.items() if name.startswith("heroless/")) == pytest.approx(0.3)
    assert weights["nk-0"] == pytest.approx(0.2) and weights["heroless/nk-0-red"] == pytest.approx(0.075)
    assert sum(weights.values()) == pytest.approx(1.0)
    loaded = starts.load(out_mix)  # the trainer's own loader accepts it
    assert len(loaded.names) == 8 and loaded.shares()["heroless/nk-1-blue"] == pytest.approx(0.075)
    with pytest.raises(SystemExit):  # an existing mix is not overwritten
        heroless_maps.main([str(tmp_path / "heroless2"), *map(str, maps), "--mix", str(parent), "--share", "0.3",
                            "--out-mix", str(out_mix)])
    with pytest.raises(ValueError, match="does not fit"):
        heroless_maps.main([str(tmp_path / "heroless3"), *map(str, maps), "--mix", str(parent), "--share", "0.8",
                            "--out-mix", str(tmp_path / "too-much.json")])
