"""Object templates of the original game in the form VCMI's JSON maps carry them, for maps built outside the editor.

``Data/Objects.txt`` (in ``H3bitmap.lod``) lists every template: its animation, a 6 x 8 passability and visit mask,
the terrains it may stand on, the object id and subid, a group and a print priority. The masks are stored from the
bottom-right tile leftwards and upwards; ``Sprites/<animation>.msk`` (in ``H3sprite.lod``) holds the template's
width and height. VCMI reads both (``ObjectTemplate::readTxt``, ``readMsk``) and writes a template to a map as
``ObjectTemplate::writeJson`` does: an animation, a mask of rows from the top with ``V`` (visible), ``B`` (blocked)
and ``A`` (visitable), and the directions it is visitable from. ``Templates`` does the same without starting VCMI.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import zlib

TERRAINS = ("dirt", "sand", "grass", "snow", "swamp", "rough", "subterra", "lava", "water")  # VCMI's terrain ids 0-8


def _index(path):
    entries = {}
    with Path(path).open("rb") as stream:
        magic, _, count = struct.unpack("<4sII", stream.read(12))
        if magic != b"LOD\0":
            raise ValueError(f"Not a LOD archive: {path}")
        stream.seek(92)
        for _ in range(count):
            name, offset, size, _, compressed = struct.unpack("<16sIIII", stream.read(32))
            entries[name.split(b"\0", 1)[0].lower().decode("ascii", "replace")] = (Path(path), offset, size, compressed)
    return entries


def _read(entry):
    path, offset, size, compressed = entry
    with path.open("rb") as stream:
        stream.seek(offset)
        raw = stream.read(compressed or size)
    return zlib.decompress(raw) if compressed else raw


@dataclass(frozen=True)
class Template:
    animation: str
    block: str  # 48 characters, "0" where blocked, from the bottom-right tile
    visit: str  # 48 characters, "1" where visitable
    terrains: frozenset  # names of the terrains it may stand on
    id: int
    subid: int
    group: int
    width: int
    height: int

    def cell(self, row, col):
        """``(blocked, visitable)`` of the tile ``row`` from the top and ``col`` from the left."""
        index = (self.height - 1 - row) * 8 + (self.width - 1 - col)
        return self.block[index] == "0", self.visit[index] == "1"

    def json(self):
        """The template as ``ObjectTemplate::writeJson`` writes it, without terrains."""
        mask = []
        for row in range(self.height):
            line = ""
            for col in range(self.width):
                blocked, visitable = self.cell(row, col)
                line += "A" if blocked and visitable else "B" if blocked else "V"
            mask.append(line)
        node = {"animation": self.animation, "editorAnimation": "", "mask": mask}
        if "A" in "".join(mask):
            top = self.group in (2, 3, 4, 5) or self.id in (29, 82, 86, 11, 59, 8, 111, 33, 219, 81, 12, 9, 212, 215, 22)
            node["visitableFrom"] = ["+++", "+-+", "+++"] if top else ["---", "+-+", "+++"]
        return node


class Templates:
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        bitmaps = _index(data_dir / "H3bitmap.lod")
        sprites = _index(data_dir / "H3sprite.lod")
        text = _read(bitmaps["objects.txt"]).decode("latin-1").splitlines()
        self.items = []
        for line in text[1:]:
            fields = line.split()
            if len(fields) != 9:
                continue
            animation, block, visit, _, terrains, oid, subid, group, _ = fields
            mask = sprites.get(Path(animation).stem.lower() + ".msk")
            width, height = (_read(mask)[:2] if mask else (8, 6))
            allowed = frozenset(TERRAINS[i] for i in range(9) if terrains[8 - i] == "1")
            self.items.append(Template(animation, block, visit, allowed, int(oid), int(subid), int(group), width, height))

    def find(self, oid=None, subid=None, animation=None, terrain=None):
        return [item for item in self.items
                if (oid is None or item.id == oid) and (subid is None or item.subid == subid)
                and (animation is None or item.animation.lower() == animation.lower())
                and (terrain is None or terrain in item.terrains)]
