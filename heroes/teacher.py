"""Nullkiller's own army requests as imitation examples in our action interface.

Arm B of the experiment of 2026-11-29 (docs/research-log.md) learns from the built-in opponent's decisions about
assembling its army. The engine's recorder (``engine/ExplorerRL/Teacher.cpp``, ``EXPLORER_RL_TEACHER=1``) writes one
JSON line per army request of that seat to ``engine/teacher-p<player>.jsonl``: the request and, when our interface can
make exactly that request in one of the seat's own town windows, the observation our policy would have at each step
with the action of the step. ``examples`` turns those lines into short histories of their own, one per request:

    view, decision, submitted [, consumed, context, result, view, decision, submitted ...]

Each step's observation is the recorder's, decoded by our contract; the offers are built from it as for any decision,
and the action must be one of them, permitted by the interaction guard as well. The frames between steps are the
bookkeeping the engine sends when an action changes the window (consumed, context, result). An example starts from
the policy's initial recurrent state: it carries no memory of the teacher's game before that request. The labels never
enter a PPO trajectory; the learner reads them only for the imitation term (``learner/mlx/games.py``).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path

from .game import contract

# The engine's result status of each step's action, and which layer consumes it (TownRecruitment.cpp, ArmyOperations).
RESULT_STATUS = {"open_panel": "opened", "select_recruit": "selected", "recruit": "recruited",
                 "split_stack": "split", "merge_stacks": "merged", "swap_stacks": "swapped"}
ADAPTER_ACTIONS = frozenset({"open_panel", "select_recruit"})  # the window changes; the engine is not asked
ACTION_FIELDS = ("kind", "subject", "panel", "selection", "count", "destination")


@dataclass
class Example:
    """One request of the teacher as a history of its own, compiled for the learner."""
    day: int
    category: str  # recruit, to_visiting_hero, to_garrison or within_army
    decisions: tuple  # the frame number of each labelled decision
    actions: tuple  # the label of each, in order
    compact: object = None  # the recipe as arrays (``learner.compact.Compact``), what the update reads

    @property
    def labels(self):
        return len(self.decisions)


@dataclass
class Report:
    """What a game's record held and what became of it: counts only, for the training log."""
    requests: Counter = field(default_factory=Counter)  # request kind -> count
    unrepresentable: Counter = field(default_factory=Counter)  # the recorder's reason -> count
    categories: Counter = field(default_factory=Counter)  # category of the examples kept -> count
    dropped: Counter = field(default_factory=Counter)  # why a representable request gave no example -> count
    examples: int = 0
    labels: int = 0

    def as_dict(self):
        return {"requests": dict(self.requests), "unrepresentable": dict(self.unrepresentable),
                "categories": dict(self.categories), "dropped": dict(self.dropped),
                "examples": self.examples, "labels": self.labels}


def record_path(directory, player):
    """Where the engine writes the army requests of ``player``, the built-in opponent of the game in ``directory``."""
    return Path(directory) / "engine" / f"teacher-p{player}.jsonl"


def _frames(record, profile, episode):
    """The frames of one representable record and its labels, or raises ValueError naming why it gives none."""
    history, actions_schema = profile.history_schema, profile.action_schema
    player, day = record["player"], record["day"]
    frames, decisions, actions, revision, shared, before = [], [], [], 0, None, None

    def frame(kind, **payload):
        frames.append(contract.Frame(episode=episode, player=player, seq=len(frames), day=day, kind=kind,
                                     schema=history, **payload))
        return frames[-1]

    for index, step in enumerate(record["steps"]):
        raw = step["observation"]
        observation = contract.decode_observation(raw, schema=history,
                                                  unchanged_map=None if "tiles" in raw else shared)
        if "tiles" in raw:
            shared = (observation.tiles, observation.objects)
        if observation.window is None or observation.window.context.kind != "town":
            raise ValueError("not_a_town_window")
        if index:
            # What the engine reports for the previous step before the next view.
            last = actions[-1]
            frame("consumed", consumer="adapter" if last.kind in ADAPTER_ACTIONS else "engine",
                  decision_seq=decisions[-1])
            if last.kind in ADAPTER_ACTIONS:
                revision += 1
                frame("context", context=observation.window.context, revision=revision, decision_seq=decisions[-1])
            frame("result", result=contract.Result(status=RESULT_STATUS[last.kind], accepted=True),
                  decision_seq=decisions[-1])
        frame("view", observation=observation)
        offers = contract.Offers.from_observation(observation, schema=actions_schema)
        revision += 1
        decision = frame("decision", observation=observation, offers=offers, revision=revision)
        wire = step["action"]
        if set(wire) != set(ACTION_FIELDS) or wire["kind"] not in RESULT_STATUS:
            raise ValueError("unknown_action")
        action = contract.Action(**{name: wire[name] for name in ACTION_FIELDS}, schema=actions_schema)
        if not offers.permits(action):
            raise ValueError(f"not_offered_{action.kind}")
        frame("submitted", action=action, decision_seq=decision.seq)
        decisions.append(decision.seq)
        actions.append(action)
        before = observation
    if not decisions or before is None:
        raise ValueError("no_steps")
    return frames, tuple(decisions), tuple(actions)


def read(path):
    """The record's lines as dicts; a missing record (an engine without the recorder) is empty."""
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    with path.open() as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def examples(rows, model, *, interface, guard, episode="teacher", compile_examples=True):
    """The examples of a game's record ``rows`` and the report of all of them.

    ``model`` compiles each example's recipe (``learner.recipes.compile_history``), as an actor compiles its own
    game; an example whose recipe cannot be compiled, for instance because the interaction guard forbids its action,
    is dropped. With ``compile_examples`` False only the frames are built and checked (tests, reports).
    """
    from .learner.compact import Compact
    from .learner.recipes import compile_history
    from .model.policy import ContextualEncoder

    profile = contract.profile_for(interface)
    report, kept = Report(), []
    for row in rows:
        report.requests[(row.get("request") or {}).get("kind", "unknown")] += 1
        if not row.get("representable"):
            report.unrepresentable[row.get("reason", "unknown")] += 1
            continue
        try:
            frames, decisions, actions = _frames(row, profile, f"{episode}-{row.get('index', len(kept))}")
        except (ValueError, KeyError, TypeError) as error:
            report.dropped[str(error).split(":")[0][:60] if isinstance(error, ValueError) else type(error).__name__] += 1
            continue
        example = Example(row["day"], row["category"], decisions, actions)
        if compile_examples:
            try:
                encoder = ContextualEncoder(guard)
                inputs = [encoder.encode(item) for item in frames]
                for decision, action in zip(decisions, actions):
                    # The guard restricts what the policy may sample; a label it forbids has no probability.
                    restriction = inputs[decision].guard
                    if restriction is not None and not restriction.permits(
                            action, inputs[decision].frame.observation, inputs[decision].frame.offers):
                        raise ValueError(f"guard_{action.kind}")
                history = compile_history(model, inputs, dict(zip(decisions, actions)))
                example.compact = Compact.from_history(history, decisions)
            except ValueError as error:
                report.dropped[str(error)[:60] if str(error).startswith("guard_") else "not_compiled"] += 1
                continue
            except Exception as error:  # a recipe the compiler refuses is no example; the game goes on
                report.dropped[f"not_compiled_{type(error).__name__}"] += 1
                continue
        report.categories[example.category] += 1
        report.examples += 1
        report.labels += example.labels
        kept.append(example)
    return kept, report
