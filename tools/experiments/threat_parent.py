"""A parent for showing neutral stacks' threat levels: its threat inputs' weights set to zero (journal, 2026-12-12).

    python tools/experiments/threat_parent.py PARENT_STATE UPDATE OUT_STATE

With ``heroes train --threat-levels`` a neutral stack's threat level against the seat's strongest hero reaches the
network as a thermometer code in bits 16 to 27 of the kind part of its object's row (``policy.object_row``,
``THREAT_BIT``). Those inputs were zero for every object a checkpoint trained without them has met, since no object
kind reaches 2**16, so the columns of ``object_encoder.0.weight`` that read them never had a gradient: Adam's moments
there are exactly zero, which this checks before anything is written. Their weights are still what initialization
left. Setting them to zero leaves the checkpoint's outputs as they were on any observation, with or without threat
levels, until training moves them. Everything else is kept: the other weights, Adam's state, the shuffle generator
and the progress counters.

``PARENT_STATE`` is an arm's folder (``stages/NAME/arms/ARM``) and ``UPDATE`` one of its checkpoints. ``OUT_STATE`` is
a new folder that a stage specification can name as an arm's parent state: it gets the derived checkpoint under the
same name and a ``latest.json`` with the parent's record of that update and the new weights' digest.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from heroes import checkpoint  # noqa: E402
from heroes.game.contract import THREAT_LEVELS  # noqa: E402
from heroes.model.policy import MODEL_SCHEMA, THREAT_BIT, ContextualActorCritic, ModelConfig, state_weights_sha256  # noqa: E402
from stage import parent_state  # noqa: E402

PARAMETER = "object_encoder.0.weight"
COLUMNS = list(range(THREAT_BIT, THREAT_BIT + THREAT_LEVELS))  # the kind part is the row's first 32 columns


def derive(payload):
    """The checkpoint ``payload`` with the threat columns zeroed, and what was found: (payload, facts)."""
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
        raise ValueError(f"No Adam state for {PARAMETER}: the check that its threat inputs were never used cannot be "
                         f"made")
    for key in ("exp_avg", "exp_avg_sq"):
        if torch.count_nonzero(moments[key][:, COLUMNS]):
            raise ValueError(f"Adam's {key} of {PARAMETER} is not zero on the threat columns: those inputs have been "
                             f"used")
    weight = weights[PARAMETER].clone()
    facts = {"parent_weights_sha256": payload["weights_sha256"], "columns": COLUMNS,
             "largest_zeroed_weight": float(weight[:, COLUMNS].abs().max()), "adam_steps": int(moments["step"])}
    weight[:, COLUMNS] = 0.0
    weights[PARAMETER] = weight
    digest = state_weights_sha256(config, weights)
    facts["weights_sha256"] = digest
    origin = f"{payload.get('origin')}; threat-level inputs zeroed (tools/experiments/threat_parent.py)"
    return {**payload, "model_state": weights, "weights_sha256": digest, "origin": origin}, facts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("parent", type=Path, help="the parent arm's folder")
    parser.add_argument("update", type=int, help="the parent's checkpoint to start from")
    parser.add_argument("out", type=Path, help="a new folder, for a stage specification's parent state")
    arguments = parser.parse_args(argv)
    if arguments.out.exists():
        raise SystemExit(f"{arguments.out} exists: choose a new name")
    source, latest = parent_state({"state": str(arguments.parent.resolve()), "updates": arguments.update}, Path("/"))
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if latest["weights_sha256"] != payload["weights_sha256"]:
        raise SystemExit("The parent's record names other weights than its checkpoint")
    payload, facts = derive(payload)
    work = arguments.out.with_name(arguments.out.name + ".partial")
    (work / "checkpoints").mkdir(parents=True)
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    target = work / "checkpoints" / source.name
    checkpoint._write(target, buffer.getvalue())
    checkpoint.load(target, learning_rate=1e-3)  # the result loads as a whole training state
    latest = {**latest, "checkpoint": f"checkpoints/{source.name}", "weights_sha256": facts["weights_sha256"]}
    checkpoint._write(work / "latest.json", (json.dumps(latest, indent=2) + "\n").encode())
    work.rename(arguments.out)
    facts.update(parent=str(source), out=str(arguments.out / "checkpoints" / source.name))
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
