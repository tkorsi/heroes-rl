"""The layout tool: the directions profile's enemy towns in other directions, and the mirror profiles' town owners."""
import json
from pathlib import Path
import sys
import zipfile

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "tools" / "experiments"))
import layouts  # noqa: E402


def _read(path):
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    return json.loads(members["header.json"]), json.loads(members["objects.json"]), members


def _surroundings(members, own, other, width):
    """(role, offset) of every object nearer ``own`` than ``other``, in the view of the seat whose town is ``own``."""
    mirrored = 2 * own[0] > width - 1
    sign = -1 if mirrored else 1
    return sorted((role, (sign * (visit[0] - own[0]), visit[1] - own[1]))
                  for role, _, visit in layouts.entrances(members)
                  if role != "hero" and layouts.steps(visit, own) < layouts.steps(visit, other))


def test_directions_layouts_put_the_enemy_town_where_their_family_says_without_neutral_stacks(tmp_path):
    out = tmp_path / "directions"
    layouts.main(["--profile", "directions", "--out", str(out), "--train", "6", "--held-out", "3", "--seed", "3",
                  "--rehearsal", "0", "--prefix", "dir"])
    for kind, count in (("train", 6), ("held-out", 3)):
        starts = json.loads((out / kind / "manifest.json").read_text())["starts"]
        assert [start["family"] for start in starts] == [layouts.FAMILIES[index % 3] for index in range(count)]
        for start in starts:
            header, objects, members = _read(out / kind / start["file"])
            width = header["mapLevels"]["surface"]["width"]
            assert not any(item["type"] == "monster" for item in objects)
            red, blue = tuple(start["town_entrance_red"]), tuple(start["town_entrance_blue"])
            for color, gate in (("red", red), ("blue", blue)):
                town = header["players"][color]["mainTown"]
                assert (town["x"], town["y"]) == gate
            seen = start["enemy_offset_seen"]
            assert seen["red"][1] == -seen["blue"][1]
            for color in ("red", "blue"):
                across, down = seen[color]
                if start["family"] == "horizontal":
                    assert across > 0 and abs(down) <= 6
                elif start["family"] == "diagonal":
                    assert across > 0 and 14 <= abs(down) <= 24
                else:
                    assert abs(across) <= 8 and 14 <= abs(down) <= 26
            # The two towns stand on the sides of the middle that make the seat-relative view show what the family
            # promises: opposite sides, or the same side for a vertical layout.
            assert ((2 * red[0] > width - 1) == (2 * blue[0] > width - 1)) == (start["family"] == "vertical")
            # Each seat sees the same surroundings of its own town: its town, sawmill, gold pile and two gold mines at
            # the same offsets.
            mine = _surroundings(members, red, blue, width)
            assert len(mine) == 5 and mine == _surroundings(members, blue, red, width)
            assert sum(1 for item in objects if item["type"] == "hero") == 2


def test_mirror_profiles_keep_red_on_the_left(tmp_path):
    out = tmp_path / "placements"
    layouts.main(["--out", str(out), "--train", "2", "--held-out", "1", "--seed", "4"])
    for path in sorted((out / "train").glob("*.vmap")):
        header, objects, members = _read(path)
        players = header["players"]
        assert players["red"]["mainTown"]["x"] < 18 <= players["blue"]["mainTown"]["x"]
        towns = {item["options"]["owner"]: item["x"] for item in objects if item["type"] == "town"}
        assert towns["red"] < 18 <= towns["blue"]
        layouts.check_mirror(members, 36)
