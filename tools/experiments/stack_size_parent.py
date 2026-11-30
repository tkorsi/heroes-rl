"""A parent checkpoint for showing neutral stack sizes: its size-band inputs' weights set to zero (journal, 2026-11-30).

    python tools/experiments/stack_size_parent.py PARENT.pt OUT.pt [--latest PARENT_LATEST.json OUT_LATEST.json]

With ``heroes train --stack-sizes`` a neutral stack's size band reaches the network as a thermometer code in bits 16 to
24 of the subtype part of its object's row (``policy.object_row``, ``BAND_BIT``). Those inputs were zero for every
object a checkpoint trained without bands has met, so the columns of ``object_encoder.0.weight`` that read them never
had a gradient: Adam's moments there are exactly zero, which this checks before anything is written. Their weights are
still what initialization left. Setting them to zero leaves the checkpoint's outputs as they were on any observation,
with or without bands, until training moves them. Everything else is kept: the other weights, Adam's state, the
shuffle generator and the progress counters. ``--latest`` also writes the pointer file run_stage.sh copies with a
parent, with the new weights' digest.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from heroes import checkpoint  # noqa: E402
from heroes.game.contract import STACK_SIZE_BANDS  # noqa: E402
from heroes.model.policy import BAND_BIT, MODEL_SCHEMA, ContextualActorCritic, ModelConfig, state_weights_sha256  # noqa: E402

PARAMETER = "object_encoder.0.weight"
COLUMNS = list(range(32 + BAND_BIT, 32 + BAND_BIT + STACK_SIZE_BANDS))  # the subtype part starts after 32 kind bits


def derive(payload):
    """The checkpoint ``payload`` with the band columns zeroed, and what was found: (payload, facts)."""
    if payload.get("format") != checkpoint.FORMAT:
        raise ValueError(f"Not a {checkpoint.FORMAT} checkpoint")
    config, weights = payload["model_config"], dict(payload["model_state"])
    if config.get("schema") != MODEL_SCHEMA:
        raise ValueError(f"Only a {MODEL_SCHEMA} checkpoint: this one is {config.get('schema')}")
    if state_weights_sha256(config, weights) != payload["weights_sha256"]:
        raise ValueError("The checkpoint's weights do not match their recorded digest")
    names = [name for name, _ in ContextualActorCritic(ModelConfig.from_dict(config)).named_parameters()]
    groups = payload["optimizer_state"]["param_groups"]
    if len(groups) != 1 or groups[0]["params"] != list(range(len(names))):
        raise ValueError("Unexpected optimizer parameter layout")
    index = names.index(PARAMETER)
    moments = payload["optimizer_state"]["state"].get(index)
    if moments is None:
        raise ValueError(f"No Adam state for {PARAMETER}: the check that its band inputs were never used cannot be made")
    for key in ("exp_avg", "exp_avg_sq"):
        if torch.count_nonzero(moments[key][:, COLUMNS]):
            raise ValueError(f"Adam's {key} of {PARAMETER} is not zero on the band columns: those inputs have been used")
    weight = weights[PARAMETER].clone()
    facts = {"parent_weights_sha256": payload["weights_sha256"], "columns": COLUMNS,
             "largest_zeroed_weight": float(weight[:, COLUMNS].abs().max()), "adam_steps": int(moments["step"])}
    weight[:, COLUMNS] = 0.0
    weights[PARAMETER] = weight
    digest = state_weights_sha256(config, weights)
    facts["weights_sha256"] = digest
    origin = f"{payload.get('origin')}; stack-size band inputs zeroed (tools/experiments/stack_size_parent.py)"
    return {**payload, "model_state": weights, "weights_sha256": digest, "origin": origin}, facts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parent", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--latest", nargs=2, type=Path, metavar=("PARENT_LATEST", "OUT_LATEST"))
    arguments = parser.parse_args(argv)
    for path in (arguments.out, *(arguments.latest or ())[1:]):
        if path.exists():
            raise SystemExit(f"{path} exists: choose a new name")
    payload, facts = derive(torch.load(arguments.parent, map_location="cpu", weights_only=True))
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    checkpoint._write(arguments.out, buffer.getvalue())
    checkpoint.load(arguments.out, learning_rate=1e-3)  # the result loads as a whole training state
    if arguments.latest:
        pointer = json.loads(arguments.latest[0].read_text())
        if pointer.get("weights_sha256") != facts["parent_weights_sha256"]:
            raise SystemExit("The parent pointer names other weights than the parent checkpoint")
        pointer["weights_sha256"] = facts["weights_sha256"]
        checkpoint._write(arguments.latest[1], (json.dumps(pointer, indent=2) + "\n").encode())
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
