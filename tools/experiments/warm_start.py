"""A copy of a checkpoint whose never-trained terrain and road embedding rows start from the trained ones.

    python tools/experiments/warm_start.py SOURCE.pt --reference EARLY.pt --out DIR --name NAME

The map encoder embeds each tile's terrain and road (``terrain.weight``, ``road.weight``; row = number + 1, row 0
pads). A policy trained only on dirt maps without roads has updated row 1 of each table and nothing else: every other
row still holds its random initial value, so on a map of grass, sand or swamp it reads noise in nearly every tile. A
row is taken as never trained when it is identical in ``SOURCE`` and in the much earlier ``REFERENCE`` of the same
lineage; each such row of a table becomes a copy of that table's trained row (``--from-row``, default 1: dirt and no
road). On any map whose tiles use only trained rows the copy acts exactly like the source, since the changed rows
are never read; on other maps it starts by reading every terrain as dirt and every road as none, and training can
then tell them apart. Optimizer state, progress and origin are kept; the weight digest is recomputed.

DIR receives ``NAME.pt``, ``NAME-latest.json`` (the pointer a training state starts from) and ``NAME.json`` (the
record: source and reference files and digests, the rows changed per table).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import torch

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from heroes.model.policy import state_weights_sha256  # noqa: E402

TABLES = ("terrain.weight", "road.weight")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--reference", type=Path, required=True,
                        help="an early checkpoint of the same lineage: rows equal in both were never trained")
    parser.add_argument("--from-row", type=int, default=1, help="the trained row copied into the others (default 1)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", required=True)
    arguments = parser.parse_args(argv)
    payload = torch.load(arguments.source, map_location="cpu", weights_only=False)
    reference = torch.load(arguments.reference, map_location="cpu", weights_only=False)["model_state"]
    state = payload["model_state"]
    if state_weights_sha256(payload["model_config"], state) != payload["weights_sha256"]:
        raise SystemExit("the source's weights do not match their recorded digest")
    changed = {}
    for table in TABLES:
        weights, early = state[table], reference[table]
        if weights.shape != early.shape:
            raise SystemExit(f"{table}: shapes differ between source and reference")
        trained = [row for row in range(1, weights.shape[0]) if not torch.equal(weights[row], early[row])]
        if trained != [arguments.from_row]:
            raise SystemExit(f"{table}: trained rows are {trained}, not only row {arguments.from_row}; nothing written")
        rows = [row for row in range(1, weights.shape[0]) if row != arguments.from_row]
        updated = weights.clone()
        updated[rows] = weights[arguments.from_row]
        state[table] = updated
        changed[table] = {"trained_rows": trained, "rows_set": [rows[0], rows[-1]], "count": len(rows)}
    digest = state_weights_sha256(payload["model_config"], state)
    payload["weights_sha256"] = digest
    out = arguments.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{arguments.name}.pt"
    if target.exists():
        raise SystemExit(f"{target} exists already")
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    target.write_bytes(buffer.getvalue())
    progress = dict(payload["progress"])
    (out / f"{arguments.name}-latest.json").write_text(json.dumps(
        {"checkpoint": f"checkpoints/update-{progress['updates']:06d}.pt", "weights_sha256": digest, **progress},
        indent=2) + "\n")
    record = {"schema": "heroes-warm-start-v1", "checkpoint": target.name, "file_sha256": sha256(target),
              "weights_sha256": digest,
              "source": {"path": str(arguments.source.resolve()), "file_sha256": sha256(arguments.source),
                         "weights_sha256": torch.load(arguments.source, map_location="cpu",
                                                      weights_only=False)["weights_sha256"]},
              "reference": {"path": str(arguments.reference.resolve()), "file_sha256": sha256(arguments.reference)},
              "from_row": arguments.from_row, "tables": changed, "progress": progress, "argv": sys.argv}
    (out / f"{arguments.name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: record[key] for key in ("checkpoint", "weights_sha256", "tables")}, indent=1))


if __name__ == "__main__":
    main()
