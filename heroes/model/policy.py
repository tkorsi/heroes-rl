"""The policy: a recurrent actor-critic over one player's typed game history.

Every frame a seat receives becomes a semantic tree (what happened) plus, when
it carries one, the current observation (map grid and visible entities). Trees
and map are encoded and fed to one GRU. A seat also remembers empty window visits. At a
decision the GRU state scores the offered actions through an autoregressive
distribution: action kind first, then subject, target, quantity.

Opaque engine references are never encoded; they only route to the entity they
name in the current observation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
import hashlib
import json
from math import copysign, isnan, log1p, sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..game import contract as c
from ..game import guard as interaction_guard
from ..game.window_repeats import WindowMemory

MODEL_SCHEMA = "heroes-context-model-v7"  # reads the expanded adventure history (heroes-player-history-v8)
_ACTIONS = ("move_to", "open_hero", "open_town", "end_turn", "close", "open_panel",
            "open_building", "construct", "back", "select_recruit", "recruit", "transfer_stack", "select_hero", "hire_hero", "split_stack", "merge_stacks", "swap_stacks",
            "open_stack", "select_upgrade", "upgrade_stack", "swap_garrison", "choose_dialog", "dismiss_stack",
            "switch_level")
# Frames that carry bookkeeping instead of anything the player observed. The model skips them.
_METADATA = frozenset(("issued", "superseded"))


@dataclass(frozen=True)
class ModelConfig:
    schema: str = MODEL_SCHEMA
    hidden_size: int = 64
    feature_size: int = 32
    max_map_side: int = 256

    def __post_init__(self):
        if self.schema != MODEL_SCHEMA:
            raise ValueError(f"Unsupported model schema {self.schema!r}; this code reads {MODEL_SCHEMA}")
        for name in ("hidden_size", "feature_size", "max_map_side"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError("Positive integer model dimensions required")
        if self.max_map_side > 256:
            raise ValueError("This bounded model supports map sides through 256")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value) != {f.name for f in fields(cls)}:
            raise ValueError("Exact versioned model configuration required")
        return cls(**value)


def weights_sha256(model):
    return state_weights_sha256(model.config.to_dict(), model.state_dict())


def state_weights_sha256(config, state_dict):
    """Digest of a serialized model configuration and every named tensor's exact bytes."""
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode())
    for name, tensor in sorted(state_dict.items()):
        value = tensor.detach().to("cpu").contiguous()
        flat = value.reshape(-1).view(torch.uint8)
        data = bytearray(flat.numel())
        if data:
            torch.frombuffer(data, dtype=torch.uint8).copy_(flat)
        header = json.dumps((name, str(value.dtype), tuple(value.shape)), separators=(",", ":")).encode()
        for part in (header, data):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()


# -- reuse of encodings while acting --------------------------------------------
#
# Every frame is encoded with its own tree cache (a dict from tree to tensor).
# While the weights stay as they are and autograd is off, the model also keeps a
# memo across frames: leaves, internal nodes, the map encoded last and the
# observation encoded last. A hit is the tensor the same computation returned
# before, so acting is unchanged, only faster.

# Key of the per-frame cache entry that holds the memo; no tree equals it.
_LEAF_MEMO = object()
_LEAF_MEMO_LIMIT = 65536
_NODE_MEMO_LIMIT = 16384  # internal-node entries keep their (larger) trees alive
_KEPT_VISIT_LIMIT = 2048  # each entry keeps the encodings of one kept tree's subtrees
# Key of the per-frame cache entry that is False once the cache may hold a tree
# equal to, but not identical with, a later one (see _encode_root).
_EXACT_CACHE = object()
# Key of the per-frame cache entry that lists the exact roots encoded from the
# memo alone: their subtrees are not in the cache until ``_settle`` writes them.
_UNSETTLED = object()


def _leaf_key(kind, value):
    """Exact memo key, or None to bypass: 1, 1.0 and True stay distinct, as do 0.0 and -0.0."""
    if kind == "text":
        return value if type(value) is str else None
    if type(value) is float:
        return None if value != value else (float, value, copysign(1.0, value))
    return (type(value), value) if type(value) in (int, bool) else None


_EXACT_LIMIT = 4096
_EXACT = {}  # id of a tree asked about lately -> (the tree, the answer): the policy and the recorder ask about the same trees


def _exact_tree(tree):
    """True when equality is identity for every subtree of this tree.

    Tree equality treats 0.0 and -0.0 as equal and NaN as unequal, and 1 equals
    1.0 and True. Trees whose numbers are floats other than -0.0 and NaN and
    whose texts and tags are strings have no such distinctions: equal subtrees
    are exactly identical and encode to identical tensors.
    """
    if type(tree) is _Kept:
        return tree.exact  # checked when it was built
    found = _EXACT.get(id(tree))
    if found is not None and found[0] is tree:
        return found[1]
    result = _walk_exact(tree)
    if len(_EXACT) >= _EXACT_LIMIT:
        _EXACT.clear()  # bounded memory; a miss only walks the tree again
    _EXACT[id(tree)] = (tree, result)  # holds the tree, so its id names nothing else
    return result


def _walk_exact(tree):
    # heroes.model.fast puts the same walk in C in this function's place where its kernel is in use.
    stack = [tree]
    while stack:
        item = stack.pop()
        if type(item) is not tuple:
            if type(item) is _Kept and item.exact:
                continue  # checked when it was built
            return False
        kind = item[0] if item else None
        if kind == "number":
            if len(item) != 2 or type(item[1]) is not float or item[1] != item[1]:
                return False
            if item[1] == 0.0 and copysign(1.0, item[1]) < 0:
                return False
        elif kind == "text":
            if len(item) != 2 or type(item[1]) is not str:
                return False
        elif kind in ("node", "ordered"):
            if len(item) != 3 or type(item[1]) is not str or type(item[2]) is not tuple:
                return False
            stack.extend(item[2])
        else:
            return False
    return True


# -- trees met again in later frames ---------------------------------------------
#
# The contract decodes an unchanged army, hero, town or panel once and hands out
# the same frozen object every time (contract._decoded_once), so the semantic
# tree of such a value is built once as well. It is kept as a ``_Kept``: the
# tuple itself, which also remembers its hash, its repr and whether equality is
# identity inside it. A tree that holds kept trees is hashed, sorted and checked
# without walking them again, and the model encodes a kept tree once per
# version of its weights (see ``_encode_tree``).

class _Kept(tuple):
    """A semantic tree built once. Equal to the plain tuple, with its hash and its repr."""

    def __hash__(self):
        return self.hashed

    def __repr__(self):
        text = self.__dict__.get("text")
        if text is None:  # only a tree that is sorted among others is ever asked
            text = self.text = tuple.__repr__(self)
        return text


def _keep(tree):
    kept = _Kept(tree)
    kept.hashed = tuple.__hash__(kept)
    kept.exact = _exact_tree(tree)
    return kept


_KEPT_LIMIT = 8192
_KEPT_VALUES = {}  # id of a decoded value -> (the value, its kept tree)
_KEPT_PAIRS = {}  # (tag, id of a kept tree, id of another) -> the kept node of the two


def _pair(tag, first, second):
    """``_node(tag, first, second)``, built once for two kept trees."""
    if type(first) is not _Kept or type(second) is not _Kept:
        return _node(tag, first, second)
    key = (tag, id(first), id(second))
    node = _KEPT_PAIRS.get(key)
    if node is None:
        if len(_KEPT_PAIRS) >= _KEPT_LIMIT:
            _KEPT_PAIRS.clear()  # bounded memory; a miss only builds the node again
        node = _KEPT_PAIRS[key] = _keep(_node(tag, first, second))  # it holds both trees, so neither id is reused
    return node


def _node(tag, *children):
    return ("node", tag, tuple(children))


def _number(value):
    return ("number", float(value))


def _text(value):
    return ("text", value)


def _set(tag, children):
    # No opaque-ref order, hash order or engine allocation order becomes a feature.
    return _node(tag, *sorted(children, key=repr))


def _subject(observation, ref):
    if ref is None or observation is None:
        return _node("unresolved_reference")
    entry = _handles(observation).get(ref)
    if entry is not None:
        return _semantic(entry)
    return _node("unresolved_reference")


_HANDLES = {}  # ids of (heroes, towns, objects) -> (those tuples, the first entry of each handle in that order)


def _handles(observation):
    """The first hero, town or object (in that order) that carries each handle: what a scan finds first.

    Most views carry the very hero, town and object tuples of the view before.
    """
    last = _LAST_HANDLES[0]
    if last is observation:
        return _LAST_HANDLES[1]
    parts = (observation.heroes, observation.towns, observation.objects)
    key = (id(parts[0]), id(parts[1]), id(parts[2]))
    known = _HANDLES.get(key)
    if known is not None and known[0][0] is parts[0] and known[0][1] is parts[1] and known[0][2] is parts[2]:
        _LAST_HANDLES[:] = observation, known[1]
        return known[1]
    found = {}
    for group in parts:
        for entry in group:
            found.setdefault(entry.handle, entry)
    if len(_HANDLES) >= 64:
        _HANDLES.clear()  # bounded memory; a miss only indexes again
    _HANDLES[key] = (parts, found)  # holds the tuples, so their ids name nothing else
    _LAST_HANDLES[:] = observation, found  # holds the observation, which holds the tuples
    return found


_LAST_HANDLES = [None, None]  # the observation asked about last, and its index


def _selection(observation, ref):
    if observation is not None and observation.window is not None and observation.window.capability_panel is not None:
        return next((_capability_choice(choice, observation) for choice in observation.window.capability_panel.choices
                     if choice.ref == ref), _node("unresolved_selection"))
    if observation is not None and observation.window is not None and observation.window.dialog_panel is not None:
        panel = observation.window.dialog_panel
        return next((_dialog_choice(panel, item) for item in panel.choices if item.ref == ref), _node("unresolved_selection"))
    if observation is not None and observation.window is not None and observation.window.stack_panel is not None:
        return next((_semantic(item) for item in observation.window.stack_panel.offers if item.ref == ref), _node("unresolved_selection"))
    if observation is None or observation.window is None or observation.window.town_panel is None:
        return _node("unresolved_selection")
    panel = observation.window.town_panel
    for entry in (*panel.controls, *panel.buildings,
                  *((panel.building,) if panel.building else ()),
                  *(panel.recruitment.offers if panel.recruitment else ()),
                  *(panel.tavern.offers if panel.tavern else ())):
        if entry.ref == ref:
            return _semantic(entry)
    return _node("unresolved_selection")


def _action(action, observation):
    # The binding is the held decision's snapshot, never a newly queried subject.
    children = [_text(action.kind), _node("decision_subject", _subject(observation, action.subject))]
    for key in ("x", "y", "count"):
        value = getattr(action, key)
        children.append(_node(key, _semantic(value)))
    children.extend((_node("panel", _semantic(action.panel)),
                     _node("decision_selection", _army_slot(observation, action.selection, receiving=False)
                           if action.kind in ("transfer_stack", "split_stack", "merge_stacks", "swap_stacks", "open_stack") else _selection(observation, action.selection))))
    if action.destination is not None:
        if action.kind in ("transfer_stack", "split_stack", "merge_stacks", "swap_stacks"):
            children.append(_node("destination", _army_slot(observation, action.destination, receiving=True)))
        else:
            panel = observation.window.town_panel.recruitment
            if panel is None or panel.destination.ref != action.destination:
                raise ValueError("Action destination has no displayed semantic binding")
            children.append(_node("destination", _semantic(panel.destination)))
    return _node("action", *children)


_ARMY_SLOTS = [None, {}]  # the observation whose army slots were described last, and those descriptions


def _army_slot(observation, ref, *, receiving):
    # A walk describes the same few slots of one observation for many candidate actions; the description is a
    # function of the observation (a frozen value, held here so that its id stays its own) and of its arguments.
    if observation is not _ARMY_SLOTS[0]:
        _ARMY_SLOTS[0], _ARMY_SLOTS[1] = observation, {}
    known = _ARMY_SLOTS[1].get((ref, receiving))
    if known is None:
        known = _ARMY_SLOTS[1][ref, receiving] = _describe_army_slot(observation, ref, receiving)
    return known


def _describe_army_slot(observation, ref, receiving):
    window = observation.window if observation else None
    if window is not None and window.armies is not None:
        army, slot = c.army_slot(window.armies, ref)
    else:
        panel = window.town_panel if window else None
        exchange = panel.armies if panel else None
        army = (exchange.destination if receiving else exchange.source) if exchange else None
        slot = next((slot for slot in army.slots if slot.ref == ref), None) if army else None
    if slot is None:
        raise ValueError("Army slot has no current displayed semantic binding")
    return _node("army_slot", _node("role", _text(army.role)), _node("owner_subject", _subject(observation, army.subject)),
                 _node("requires_nonempty", _semantic(army.requires_nonempty)), _semantic(slot))


def _dialog_choice(panel, choice):
    # The ordinal only routes to an already displayed component. Its magnitude
    # and the opaque choice/query references never become learned features.
    component = panel.components[choice.component_index] if choice.kind == "select_component" else None
    return _node("dialog_choice", _text(choice.kind), _semantic(component))


def _capability_choice(choice, observation):
    return _node("capability_choice", _semantic(choice),
                 _node("actor", _subject(observation, choice.subject)),
                 _node("recipient", _subject(observation, choice.destination))
                 if choice.destination is not None else _node("no_recipient"))


def _window_semantic(observation):
    """Bind expanded inventory ownership without learning opaque references."""
    window = observation.window
    ordinary = _semantic(window)
    if window is None or window.capability_panel is None:
        return ordinary
    panel = window.capability_panel
    items = [_node("owned_item", _semantic(item), _subject(observation, item.subject)) for item in panel.items]
    choices = [_capability_choice(choice, observation) for choice in panel.choices]
    return _node("capability_window", ordinary, _set("bound_items", items), _set("bound_choices", choices),
                 _node("inspected_object", _subject(observation, panel.inspected_subject)))


def _semantic(value):
    """Lossless field selection before learned compression; no reference IDs.

    Static definition numbers/text identifiers are categorical bytes learned from
    random initialization, not ordinal utility or pretrained text embeddings.
    Ordered sequences use a separate recurrent reduction (notice substitutions).
    """
    if type(value) in _KEPT_TYPES:
        # A kept value's tree was built once (below); the entry holds the value, so its id names nothing else.
        hit = _KEPT_VALUES.get(id(value))
        if hit is not None:
            return hit[1]
    if value is None:
        return _node("absent")
    if type(value) is bool:
        return _text("true" if value else "false")
    if type(value) in (float, int):
        return _number(value)
    if type(value) is str:
        return _text(value)
    if type(value) is tuple:
        return ("ordered", "tuple", tuple(_semantic(item) for item in value))
    if type(value) is c.RecruitmentPanel:
        cards = [_node("card", _semantic(card), _semantic(card.ref == value.selected_offer_ref)) for card in value.offers]
        return _node("recruitment", _set("cards", cards), _node("stock", _number(value.stock)),
                     _node("unit_cost", _semantic(value.unit_cost)), _node("slider_max", _number(value.slider_max)),
                     _semantic(value.destination))
    if type(value) is c.TavernPanel:
        cards = [_node("card", _semantic(card), _semantic(card.ref == value.selected_offer_ref)) for card in value.offers]
        return _node("tavern", _set("cards", cards), _node("selected_detail", _semantic(value.selected_detail)),
                     _node("gold_cost", _number(value.gold_cost)), _node("recruit_status", _text(value.recruit_status)))
    if type(value) is c.StackPanel:
        cards = [_node("upgrade", _semantic(card), _semantic(card.ref == value.selected_upgrade_ref)) for card in value.offers]
        return _node("stack_panel", _semantic(value.parent_context), _semantic(value.source), _set("offers", cards),
                     _node("total_cost", _semantic(value.total_cost)), _node("affordable", _semantic(value.affordable)))
    if type(value) is c.DialogPanel:
        return _node("dialog_panel", _text(value.family), _semantic(value.text),
                     _set("components", [_semantic(item) for item in value.components]),
                     _node("selection", _semantic(value.selection)), _node("cancel", _semantic(value.cancel)),
                     _set("choices", [_dialog_choice(value, choice) for choice in value.choices]))
    if type(value) is c.DialogChoice:
        raise ValueError("Dialog choice requires its displayed component binding")
    if type(value) is c.Notice:
        return _node("notice", _text(value.display_mode),
                     ("ordered", "notice_text", tuple(_semantic(token) for token in value.text)),
                     _set("components", [_semantic(component) for component in value.components]))
    if is_dataclass(value):
        kept = type(value) in _KEPT_TYPES
        if kept:
            # The tree is a function of the frozen value alone, and the entry
            # holds the value, so its id names nothing else.
            hit = _KEPT_VALUES.get(id(value))
            if hit is not None:
                return hit[1]
        children = []
        plan = _PLANS.get(type(value))
        if plan is None:
            plan = _PLANS[type(value)] = _field_plan(type(value))
        for name, absent_skipped, category, amount, as_set in plan:
            item = getattr(value, name)
            if absent_skipped and item is None:
                continue
            if category and type(item) is int:
                encoded = _text(f"category:{item}")
            elif amount and value.kind == "world_object" and type(item) is int:
                encoded = _text(f"category:{item}")  # delivered object subtype, not an amount
            elif as_set and type(item) is tuple:
                encoded = _set(name, [_semantic(entry) for entry in item])
            else:
                encoded = _semantic(item)
            children.append(_node(name, encoded))
        tree = _node(type(value).__name__, *children)
        if kept:
            if len(_KEPT_VALUES) >= _KEPT_LIMIT:
                _KEPT_VALUES.clear()  # bounded memory; a miss only builds the tree again
            tree = _keep(tree)
            _KEPT_VALUES[id(value)] = (value, tree)
        return tree
    raise ValueError("Unsupported model semantic payload")


_PLANS = {}  # dataclass type -> _field_plan(type)


def _field_plan(cls):
    """How ``_semantic`` treats each field of a dataclass, decided once per type from the field's name and the type:
    ``(name, skipped when None, a category when an int, an object subtype when an int of a world object, a set
    when a tuple)``, in field order; the fields it never encodes are left out.
    """
    plan = []
    for name in c._field_names(cls):
        # Additive profile fields must not add even an "absent" node to
        # old observations: archived values/probabilities remain exact.
        absent_skipped = (cls is c.TownPanel and name in ("armies", "tavern")
                          or cls is c.Hero and name == "in_garrison"
                          or cls is c.Window and name in ("armies", "stack_panel", "dialog_panel", "capability_panel", "capability_controls")
                          or cls is c.VisibleEvent and name in ("partner", "dialog", "capability")
                          or cls is c.NoticeComponent and name == "skill"
                          or cls is c.DialogComponent and name == "content_id"
                          or cls is c.Context and name == "other_level")
        if name in ("handle", "ref", "control_ref", "selected_offer_ref", "selected_upgrade_ref", "subject", "selection", "partner", "schema", "inspected_subject"):
            continue
        if cls is c.ObjectView and name in ("quantity", "threat"):
            continue  # map features only (object_row): a window naming the object reads as it always did
        if cls is c.CapabilityChoice and name == "destination":
            continue  # requires its displayed recipient binding, never handle bytes
        category = (name in ("creature", "terrain", "road", "kind", "subtype", "object_kind", "object_subtype", "faction", "portrait", "hero_class")
                    or cls in (c.CapabilityChoice, c.CapabilityItem, c.CapabilityPanel)
                    and name in ("id", "artifact", "spell", "skill", "slot", "destination_slot", "resource_from", "resource_to", "primary_skill"))
        amount = cls is c.CapabilityItem and name == "amount"
        as_set = name in ("children", "controls", "buildings", "army", "items", "choices", "capability_controls")
        plan.append((name, absent_skipped, category, amount, as_set))
    return tuple(plan)


# The values contract._decoded_once shares between observations, and the entries of a shared town panel: the walk
# describes a panel's controls, buildings and offers for every decision taken in it.
_KEPT_TYPES = frozenset((c.OwnArmyStack, c.OwnArmy, c.ArmyView, c.Hero, c.Town, c.TownPanel, c.CapabilityPanel,
                         c.PanelControl, c.BuildingChoice, c.BuildingDetails, c.RecruitChoice, c.HeroRecruitChoice,
                         c.UpgradeChoice, c.ArmySlot, c.Window, c.ObjectView))


@dataclass(frozen=True)
class ContextualInput:
    frame: c.Frame
    semantics: tuple | None
    # The frame's own observation, never an accumulated map.
    observation: c.Observation | None = None
    guard: interaction_guard.GuardSupport | None = None
    window_memory: frozenset[tuple] = frozenset()  # unchanged windows this seat already visited without acting


_KEEP_FRAMES = True  # tests switch it off to compare with payloads built anew
_FRAME_TREES = {}  # (day, kind, result, accepted, outcome) -> the kept payload of a frame that carries nothing else


class ContextualEncoder:
    """Turns one seat's frames, in order, into model inputs. It holds no neural state.

    It tracks the visible state needed to resolve action references, interaction
    restrictions and empty visits to unchanged windows.
    """

    def __init__(self, guard=None):
        self.observation = None
        self.decision = None  # the decision frame whose action has not finished yet
        self.guard_tracker = interaction_guard.Tracker(guard)
        self.window_memory = WindowMemory()

    def encode(self, frame):
        basis = self.decision.observation if self.decision is not None else self.observation
        kind = frame.kind
        payload = None
        # Most frames carry a day, a kind and at most a result or an acknowledgement: a consumed action, a
        # result, a view, a decision. Such a payload is a function of those alone and is built once.
        reuse = (_KEEP_FRAMES and _KEPT_TYPES
                 and frame.action is None and frame.event is None and frame.context is None)
        key = (frame.day, kind, frame.result, frame.accepted, frame.outcome) if reuse else None
        if reuse and kind not in _METADATA:
            payload = _FRAME_TREES.get(key)
        if kind not in _METADATA and payload is None:
            children = [_node("day", _number(frame.day)), _text(kind)]
            if frame.action is not None:
                children.append(_action(frame.action, basis))
            if frame.event is not None:
                children.append(_semantic(frame.event))
                if frame.event.subject is not None:
                    children.append(_node("prior_observation_subject", _subject(self.observation, frame.event.subject)))
                if frame.event.partner is not None:
                    children.append(_node("prior_observation_partner", _subject(self.observation, frame.event.partner)))
            if frame.result is not None:
                children.append(_semantic(frame.result))
            if frame.context is not None:
                children.append(_semantic(frame.context))
                children.append(_node("prior_observation_subject", _subject(self.observation, frame.context.subject)))
                if frame.context.kind == "exchange":
                    children.append(_node("prior_observation_partner", _subject(self.observation, frame.context.selection)))
            if frame.accepted is not None:
                children.append(_node("accepted", _semantic(frame.accepted)))
            if frame.outcome is not None:
                children.append(_node("observed_outcome", _text(frame.outcome)))
            # Consumer layer, revisions, sequence numbers, evidence and command
            # counters are deliberately absent. A consumed-action marker remains.
            payload = _node("frame", *children)
            if reuse:
                if len(_FRAME_TREES) >= _KEPT_LIMIT:
                    _FRAME_TREES.clear()  # bounded memory; a miss only builds the payload again
                payload = _FRAME_TREES[key] = _keep(payload)
        guard = self.guard_tracker.observe(frame)
        if kind == "decision":
            self.decision = frame
        elif kind in ("result", "superseded"):
            self.decision = None
        if frame.observation is not None:
            self.observation = frame.observation
        # ContextualInput(frame, payload, frame.observation, guard, memory): the same frozen value, its fields put in
        # place at once (in field order) instead of one object.__setattr__ each; it has no checks of its own.
        item = object.__new__(ContextualInput)
        item.__dict__.update(frame=frame, semantics=payload, observation=frame.observation, guard=guard,
                             window_memory=self.window_memory.observe(frame))
        return item


def encode_history(frames, *, guard=None):
    """The model inputs of one seat's complete frame sequence."""
    encoder = ContextualEncoder(guard)
    return tuple(encoder.encode(frame) for frame in frames)


@dataclass(frozen=True)
class ConditionalProbability:
    name: str
    selected_index: int
    support_size: int
    log_prob: Tensor


@dataclass(frozen=True)
class ActionEvaluation:
    log_prob: Tensor
    conditionals: tuple[ConditionalProbability, ...]


@dataclass(frozen=True)
class PolicyValue:
    value: Tensor
    distribution: ContextualDistribution


@dataclass(frozen=True)
class StepOutput:
    state: Tensor
    decision: PolicyValue | None


def map_key(observation):
    """Everything the map features of an observation are computed from."""
    return (observation.size, observation.tiles, tuple(hero.position for hero in observation.heroes),
            tuple(town.position for town in observation.towns), object_entries(observation.objects))


def object_entries(objects):
    """What the map features read of each object: ``(position, kind, subtype, owner, band, threat)``, the band being a
    neutral stack's size band (``ObjectView.quantity``) and the threat its threat level (``ObjectView.threat``), each
    0 where none is shown. Sorted, these are the order in which the objects of a cell are added up."""
    return tuple((obj.position, obj.kind, obj.subtype, obj.owner, obj.quantity or 0, obj.threat or 0) for obj in objects)


def cell_index(position, width, height):
    """The cell of ``position`` (x, y, z) in a map's cells, which list a level after the other and each level row by
    row: on a map of one level, ``y * width + x``."""
    return (position[2] * height + position[1]) * width + position[0]


_GROUNDS = {}  # id of a tile tuple -> (the tuple, the map's size, terrain, road, rows, their bytes), the latest few
_OBJECT_ROWS = {}  # (kind, subtype, owner, band, threat) -> the 67 attributes of such an object
# A neutral stack's size band is written into the subtype's bits 16 to 24, which no object's subtype reaches
# (creature, faction and resource numbers are small), as a thermometer code: band b sets the lowest b of them. These
# inputs were zero for every object until bands were shown, so their weights get no gradient from any game without
# bands; a checkpoint given bands for the first time has those weight columns set to zero
# (tools/experiments/stack_size_parent.py), which leaves its outputs exactly as they were.
BAND_BIT = 16
# A neutral stack's threat level (``ObjectView.threat``, 1 to 12) is written the same way into the kind's bits 16 to
# 27, which no object kind reaches (VCMI's object kinds are below 256): level t sets the lowest t of them. A
# checkpoint given threat levels for the first time has those columns set to zero (tools/experiments/threat_parent.py).
THREAT_BIT = 16


def ground(tiles, size):
    """What a view's tiles say, cell by cell: ``(tiles, size, terrain, road, rows, content)``.

    ``terrain`` and ``road`` are the tiles' numbers raised by one, 0 where no
    tile is seen; ``rows`` has five columns per cell, the first three seen,
    blocked and visitable and the last two zero, for whoever adds heroes and
    towns to a copy. ``content`` is the three packed into bytes: two tile
    tuples are equal exactly when their contents are, since a view lists its
    tiles in the order of their places. The arrays are shared with every later
    caller: read them, never write to them.

    A view changes a tile or two of the view before it, and the tuple of such
    a view is made from the previous one (``contract.tiles_made_from``): its
    arrays are then the previous arrays with those places written again,
    instead of a walk over every tile for every hero's step.
    """
    import numpy as np
    known = _GROUNDS.get(id(tiles))
    if known is not None and known[0] is tiles and known[1] == size:
        return known
    width, height, levels = size
    count = width * height * levels
    before = None
    made = c.tiles_made_from(tiles)
    if made is not None:
        before = _GROUNDS.get(id(made[0]))
        if before is not None and (before[0] is not made[0] or before[1] != size):
            before = None
    if before is not None:
        terrain, road, rows = before[2].copy(), before[3].copy(), before[4].copy()
        for place in made[1]:
            tile = tiles[place]  # at the position of the tile it replaced
            index = cell_index(tile.position, width, height)
            terrain[index], road[index] = tile.terrain + 1, tile.road + 1
            rows[index, 0], rows[index, 1], rows[index, 2] = 1.0, float(tile.blocked), float(tile.visitable)
    else:
        numbers, flags = [0] * (2 * count), [0.0] * (5 * count)
        for tile in tiles:
            index = cell_index(tile.position, width, height)
            numbers[index], numbers[count + index] = tile.terrain + 1, tile.road + 1
            flags[5 * index:5 * index + 3] = (1.0, float(tile.blocked), float(tile.visitable))
        both = np.array(numbers, dtype=np.int32)
        terrain, road, rows = both[:count].copy(), both[count:].copy(), np.array(flags, dtype=np.float32).reshape(count, 5)
    # Two kilobytes instead of the arrays' eight: a game meets tens of thousands of grounds and keeps their contents.
    # Terrain and road numbers are at most 256; the three flags of a cell are a zero or a one each.
    marks = rows[:, 0] + 2 * rows[:, 1] + 4 * rows[:, 2]
    content = terrain.astype(np.uint16).tobytes() + road.astype(np.uint16).tobytes() + marks.astype(np.uint8).tobytes()
    if len(_GROUNDS) >= 16:
        del _GROUNDS[next(iter(_GROUNDS))]  # the oldest; an entry holds its tuple, so no id is reused meanwhile
    known = _GROUNDS[id(tiles)] = (tiles, size, terrain, road, rows, content)
    return known


def object_row(kind, subtype, owner, band=0, threat=0):
    """An object's 67 attributes: the bits of its kind and subtype (categories, not ranks), a neutral stack's size
    band (0 when none is shown) as a thermometer code in the subtype's upper bits (``BAND_BIT``), its threat level
    (0 when none is shown) as one in the kind's upper bits (``THREAT_BIT``), and whose it is."""
    key = (kind, subtype, owner, band, threat)
    row = _OBJECT_ROWS.get(key)
    if row is None:
        code = subtype
        if band:
            if subtype >> BAND_BIT or not 1 <= band <= c.STACK_SIZE_BANDS:
                raise ValueError("A stack size band needs a subtype below 2**16 and a band from 1 to 9")
            code = subtype | ((1 << band) - 1) << BAND_BIT
        shown = kind
        if threat:
            if kind >> THREAT_BIT or not 1 <= threat <= c.THREAT_LEVELS:
                raise ValueError("A threat level needs a kind below 2**16 and a level from 1 to 12")
            shown = kind | ((1 << threat) - 1) << THREAT_BIT
        if len(_OBJECT_ROWS) >= 4096:
            _OBJECT_ROWS.clear()
        row = _OBJECT_ROWS[key] = (
            [float(value >> bit & 1) for value in (shown, code) for bit in range(32)]
            + [float(owner == side) for side in ("self", "opponent", "neutral")])
    return row


_SEMANTICS_LIMIT = 2048  # a seat returns to the same window often, and a repeated view is the same object (protocol)
_SEMANTICS = {}  # id of an observation -> (the observation, its semantic tree), the latest few


def observation_semantics(observation):
    """The visible semantic tree shared by Python and native tensor execution.

    The trees of the observations met last are kept: the recipe of a frame is
    recorded a few frames after the policy read it, from the same tree.
    """
    found = _SEMANTICS.get(id(observation))
    if found is not None and found[0] is observation:
        return found[1]
    from . import native  # the same tree from native.cpp's DAG, where it is built
    trees = native.module()
    tree = trees.observation_tree(observation) if trees is not None else _observation_semantics(observation)
    if len(_SEMANTICS) >= _SEMANTICS_LIMIT:
        del _SEMANTICS[next(iter(_SEMANTICS))]  # the oldest; it holds its observation, so no id is reused meanwhile
    _SEMANTICS[id(observation)] = (observation, tree)
    return tree


_PARTS = {}  # (part, ids of the frozen values it is a function of) -> (those values, the part's tree)


def _part(name, values, build):
    """The tree ``build()`` makes of ``values``, built once for the same frozen objects.

    From one view to the next most heroes, towns and armies are the very objects of the view before
    (``contract._decoded_once``); a part of the tree that reads nothing else is the same tree.
    """
    key = (name, *map(id, values))
    known = _PARTS.get(key)
    if known is not None and all(held is value for held, value in zip(known[0], values)):
        return known[1]
    tree = build()
    if len(_PARTS) >= 256:
        _PARTS.clear()  # bounded memory; a miss only builds again
    _PARTS[key] = (tuple(values), tree)  # holds the values, so their ids name nothing else
    return tree


def _observation_semantics(observation):
    heroes, towns = observation.heroes, observation.towns
    own = _node("observation", _node("size", _semantic(observation.size)),
                _node("resources", _semantic(observation.resources)),
                _part("heroes", heroes, lambda: _set("heroes", [_semantic(hero) for hero in heroes])),
                _part("towns", towns, lambda: _set("towns", [_semantic(town) for town in towns])),
                _window_semantic(observation),
                _node("current_window_subject", _subject(observation, observation.context.subject)))
    if observation.window is not None and observation.window.armies is not None:
        window = observation.window
        bindings = [_pair("displayed_army", _semantic(army), _subject(observation, army.subject)) for army in window.armies]
        if window.stack_panel is not None:
            parent = window.stack_panel.parent_context
            bindings.append(_node("stack_parent", _subject(observation, parent.subject),
                                  _subject(observation, parent.selection) if parent.kind == "exchange" else _node("absent")))
        if window.context.kind == "exchange":
            bindings.append(_node("exchange_partner", _subject(observation, window.context.selection)))
        own = _node("management_observation", own, _set("army_bindings", bindings))
    if observation.own_armies is not None:
        # Each passive army belongs to an owned hero or town (the observation checks that it covers exactly those),
        # so its subject resolves among the heroes and towns, never among the other objects.
        armies = observation.own_armies

        def bindings():
            return _set("own_army_bindings", [_pair("own_army", _semantic(army), _subject(observation, army.subject))
                                              for army in armies])

        if {army.subject for army in armies} <= {entry.handle for entry in (*heroes, *towns)}:
            tree = _part("own_armies", (len(armies), *armies, len(heroes), *heroes, *towns), bindings)
        else:
            tree = bindings()
        own = _node("passive_army_observation", own, tree)
    return own


class ContextualActorCritic(nn.Module):
    """Current-view spatial encoder and typed semantics share one learned GRU.

    No object/choice routing handle, color, episode, revision or proof is encoded.
    The tree encoder binds fields within entities before symmetric pooling;
    notice operations retain order. Text bytes have randomly initialized learned
    embeddings; there are no language-model weights or built-in strategy scores.
    """

    def __init__(self, config=ModelConfig()):
        super().__init__()
        if type(config) is not ModelConfig:
            raise ValueError("Expected ModelConfig")
        self.config = config
        f, h = config.feature_size, config.hidden_size
        self.byte = nn.Embedding(257, 8, padding_idx=0)
        self.text_gru = nn.GRU(8, f, batch_first=True)
        self.number = nn.Sequential(nn.Linear(2, f), nn.Tanh())
        self.tree = nn.Sequential(nn.Linear(2 * f, f), nn.Tanh())
        self.ordered = nn.GRU(f, f, batch_first=True)
        self.terrain = nn.Embedding(257, 8, padding_idx=0)
        self.road = nn.Embedding(257, 4, padding_idx=0)
        self.object_encoder = nn.Sequential(nn.Linear(32 * 2 + 3, 16), nn.Tanh())
        self.map_cnn = nn.Sequential(nn.Conv2d(33, 16, 3, padding=1), nn.Tanh(),
                                     nn.Conv2d(16, 16, 3, padding=1), nn.Tanh())
        self.map_global = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(256, f), nn.Tanh())
        self.gru = nn.GRUCell(3 * f, h)
        self.policy_query = nn.Linear(h, f)
        self.value = nn.Linear(h, 1)
        self.coordinate = nn.Sequential(nn.Linear(h + f + 18, f), nn.Tanh(), nn.Linear(f, 1))
        self.quantity = nn.Sequential(nn.Linear(h + f + 4, f), nn.Tanh(), nn.Linear(f, 2))
        # Append to the parameter order used by earlier Adam checkpoints. A zero
        # coefficient gives the inherited policy its original probabilities.
        self.window_memory = nn.Module()
        self.window_memory.register_parameter("weight", nn.Parameter(torch.zeros(1)))

    @property
    def device(self):
        return self.byte.weight.device

    def initial_state(self):
        return self.byte.weight.new_zeros(self.config.hidden_size)

    def _float(self, values):
        return self.byte.weight.new_tensor(values)

    def _long(self, values):
        return torch.tensor(values, dtype=torch.long, device=self.device)

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_memo_state", None)  # copies and pickles start without a memo
        state.pop("_frozen", None)
        state.pop("_fast", None)  # and without the acting twin (heroes.model.fast), which holds these weights
        return state

    def _memo(self):
        """The encodings reused across frames, or None when nothing may be reused.

        Reuse needs evaluation mode without autograd: a hit is then exactly the
        tensor a recomputation would return. The memo belongs to one version of
        the weights and starts empty as soon as any parameter was written in
        place (an optimizer step, ``copy_``), given new storage (``.to``) or
        loaded. A write through ``parameter.data`` is the one change this
        cannot see; nothing in the package does that.
        """
        if torch.is_grad_enabled() or self.training:
            return None
        memo = self.__dict__.get("_memo_state")
        if memo is not None and self.__dict__.get("_frozen"):
            return memo  # the owner promised that the weights stay as they are
        parameters = tuple(self.parameters()) if memo is None else memo["parameters"]
        versions = tuple((parameter._version, parameter.data_ptr()) for parameter in parameters)
        if memo is None or memo["versions"] != versions:
            memo = self.__dict__["_memo_state"] = {
                "parameters": parameters, "versions": versions, "text": {}, "number": {}, "node": {},
                "kept": {}, "exact": {}, "frame": {}, "map": None, "observation": None,
                # The weights the acting path reads most, without a module call in between:
                # the same operations on the same tensors as ``self.tree``, ``self.gru`` and ``self.value``.
                "tree": (self.tree[0].weight, self.tree[0].bias),
                "gru": (self.gru.weight_ih, self.gru.weight_hh, self.gru.bias_ih, self.gru.bias_hh),
                "value": (self.value.weight, self.value.bias),
                "query": (self.policy_query.weight, self.policy_query.bias)}
        return memo

    def freeze(self):
        """Promise that no weight changes until ``thaw``: acting then skips the check that none did.

        An actor loads a checkpoint and only plays with it. Checking every
        parameter's version at every frame is then work for nothing. Loading a
        state thaws the model; a change of the weights by any other way while
        frozen would leave stale encodings in use.
        """
        self.eval()
        self.__dict__["_frozen"] = True
        return self

    def thaw(self):
        self.__dict__.pop("_frozen", None)
        self.__dict__.pop("_memo_state", None)
        self.__dict__.pop("_fast", None)
        return self

    def train(self, mode=True):
        if mode:
            self.__dict__.pop("_frozen", None)
            self.__dict__.pop("_fast", None)
        return super().train(mode)

    def load_state_dict(self, *arguments, **options):
        self.__dict__.pop("_memo_state", None)  # ``assign=True`` replaces the parameter objects themselves
        self.__dict__.pop("_frozen", None)
        self.__dict__.pop("_fast", None)
        return super().load_state_dict(*arguments, **options)

    def _encode_root(self, tree, cache, final=False):
        """Encode one top-level tree with this frame's cache, as ``_encode_tree`` does.

        Mutable policies fill the frame's cache as they encode each tree.
        Frozen actors can defer that work. While each root is exact, no
        lookup can match an equal but different tree, so the encoding of every
        subtree is a function of that subtree alone and comes from the
        inference memo (``_encode_exact``): nothing is read from the cache or
        written to it. The root is only noted. A later inexact root (signed
        zero, NaN), or a walk under other weights or modes, must meet the
        cache the reference computation would hold; ``_settle`` then writes
        the subtrees of the noted roots, and from there on the cache is used
        without the memo. ``final`` means nothing reads the cache after this
        root, so it need not be noted.
        """
        memo = cache.get(_LEAF_MEMO)
        nodes = memo["node"] if memo is not None and not torch.is_grad_enabled() else None
        if nodes is not None and cache.get(_EXACT_CACHE, True) and _exact_tree(tree):
            if not self.__dict__.get("_frozen"):
                return self._encode_tree(tree, cache, nodes)
            cache[_EXACT_CACHE] = True
            if not final:
                unsettled = cache.get(_UNSETTLED)
                if unsettled is None:
                    unsettled = cache[_UNSETTLED] = []
                unsettled.append(tree)
            return self._encode_exact(tree, memo, nodes)
        self._settle(cache)
        cache[_EXACT_CACHE] = False
        return self._encode_tree(tree, cache)

    def _settle(self, cache):
        """Write the subtrees of the exact roots met so far into the cache, as the reference computation holds them."""
        unsettled = cache.pop(_UNSETTLED, None)
        if unsettled:
            nodes = cache[_LEAF_MEMO]["node"]
            for tree in unsettled:
                self._encode_tree(tree, cache, nodes)

    def _encode_exact(self, tree, memo, nodes):
        """The encoding of an exact tree, from the memo and whatever of it is new.

        A kept tree is met once per version of the weights, a leaf once per
        value, and an inner node that was encoded before is not entered again:
        its parts cannot have changed. What is computed here is computed by
        the operations ``_encode_visit`` applies to the same values.
        """
        if type(tree) is _Kept:
            known = memo["exact"].get(id(tree))
            if known is not None:
                return known[1]
        kind = tree[0]
        if kind == "text" or kind == "number":
            entries = memo[kind]
            key = _leaf_key(kind, tree[1])  # never None for a leaf of an exact tree
            result = entries.get(key) if key is not None else None
            if result is None:
                result = self._encode_visit(tree, {})
                if key is not None:
                    if len(entries) >= _LEAF_MEMO_LIMIT:
                        entries.clear()  # bounded memory; a miss only recomputes
                    entries[key] = result
            return result
        result = nodes.get(tree)
        if result is None:
            tag, children = tree[1:]
            encodings = [self._encode_exact(child, memo, nodes) for child in children]
            if not encodings:
                pooled = self.byte.weight.new_zeros(self.config.feature_size)
            elif kind == "ordered":
                pooled = self.ordered(torch.stack(encodings).unsqueeze(0))[1][0, 0]
            else:
                pooled = torch.stack(encodings).sum(0) / sqrt(len(encodings))
            joined = torch.cat((self._encode_exact(_text(tag), memo, nodes), pooled))
            result = torch.tanh(F.linear(joined, *memo["tree"]))
            if len(nodes) >= _NODE_MEMO_LIMIT:
                nodes.clear()  # bounded memory; a miss only recomputes
            nodes[tree] = result
        if type(tree) is _Kept:
            exact = memo["exact"]
            if len(exact) >= _KEPT_LIMIT:
                exact.clear()  # bounded memory; a miss only looks the tree up again
            exact[id(tree)] = (tree, result)  # holds the tree, so its id names nothing else
        return result

    def _encode_tree(self, tree, cache, nodes=None):
        """The encoding of ``tree``; the cache gains every subtree it did not hold.

        A kept tree met with the memo (``nodes``, see ``_encode_root``) is
        visited once per version of the weights. Every entry of such a cache
        is the exact encoding of its tree and the cache holds the subtrees of
        whatever it holds, so a visit leaves it with the tree's subtrees added
        to what it had: the later meeting adds those same entries at once.
        """
        if nodes is None or type(tree) is not _Kept:
            return self._encode_visit(tree, cache, nodes)
        visits = cache[_LEAF_MEMO]["kept"]
        visit = visits.get(id(tree))
        if visit is None:
            result = self._encode_visit(tree, cache, nodes)
            if len(visits) >= _KEPT_VISIT_LIMIT:
                visits.clear()  # bounded memory; a miss only visits again
            entries, stack = {}, [tree]
            while stack:
                item = stack.pop()
                if item in entries:
                    continue
                inner = visits.get(id(item)) if type(item) is _Kept else None
                if inner is not None:
                    entries.update(inner[2])
                    continue
                entries[item] = cache[item]
                if item[0] not in ("text", "number"):
                    label = _text(item[1])
                    entries[label] = cache[label]
                    stack.extend(item[2])
            visits[id(tree)] = (tree, result, entries)  # holds the tree, so its id names nothing else
            return result
        cache.update(visit[2])
        return visit[1]

    def _encode_visit(self, tree, cache, nodes=None):
        if tree in cache:
            return cache[tree]
        kind = tree[0]
        memo = cache.get(_LEAF_MEMO) if kind in ("text", "number") else None
        key = None if memo is None or torch.is_grad_enabled() else _leaf_key(kind, tree[1])
        if key is not None:
            entries = memo[kind]
            result = entries.get(key)
            if result is None:
                result = self._encode_visit(tree, {})
                if len(entries) >= _LEAF_MEMO_LIMIT:
                    entries.clear()  # bounded memory; a miss only recomputes
                entries[key] = result
            cache[tree] = result
            return result
        if kind == "text":
            raw = tree[1].encode("utf-8")
            if not raw:
                result = self.byte.weight.new_zeros(self.config.feature_size)
            else:
                embedding = self.byte(self._long([value + 1 for value in raw])).unsqueeze(0)
                result = self.text_gru(embedding)[1][0, 0]
        elif kind == "number":
            value = tree[1]
            result = self.number(self._float((copysign(log1p(abs(value)), value), float(value == 0))))
        else:
            tag, children = tree[1:]
            result = nodes.get(tree) if nodes is not None else None
            if result is not None:
                # Visit the subtrees as the reference does, adding exactly its cache entries.
                for child in children:
                    self._encode_tree(child, cache, nodes)
                self._encode_tree(_text(tag), cache, nodes)
                cache[tree] = result
                return result
            encodings = [self._encode_tree(child, cache, nodes) for child in children]
            if not encodings:
                pooled = self.byte.weight.new_zeros(self.config.feature_size)
            elif kind == "ordered":
                pooled = self.ordered(torch.stack(encodings).unsqueeze(0))[1][0, 0]
            else:
                pooled = torch.stack(encodings).sum(0) / sqrt(len(encodings))
            joined = torch.cat((self._encode_tree(_text(tag), cache, nodes), pooled))
            memo = cache.get(_LEAF_MEMO)
            result = self.tree(joined) if memo is None else torch.tanh(F.linear(joined, *memo["tree"]))
            if nodes is not None:
                if len(nodes) >= _NODE_MEMO_LIMIT:
                    nodes.clear()  # bounded memory; a miss only recomputes
                nodes[tree] = result
        cache[tree] = result
        return result

    def _encode_map(self, observation, memo=None):
        """Global and per-cell features of the visible map: a function of ``map_key(observation)``.

        With ``memo`` the parts that did not change since the map encoded last
        are taken from it: the embedded terrain and roads while the tile tuple
        is the very same, the objects' grid while the objects are the same.
        They are the tensors a recomputation would give.
        """
        width, height, levels = observation.size
        if width > self.config.max_map_side or height > self.config.max_map_side:
            raise ValueError("Map exceeds declared model configuration")
        tiles = observation.tiles
        ground = None if memo is None else memo.get("ground")
        if ground is None or ground[0] is not tiles or ground[1] != observation.size:
            terrain, road = [0] * (width * height * levels), [0] * (width * height * levels)
            base = [[0.] * 5 for _ in terrain]
            for tile in tiles:
                index = cell_index(tile.position, width, height)
                terrain[index], road[index] = tile.terrain + 1, tile.road + 1
                base[index][:3] = (1., float(tile.blocked), float(tile.visitable))
            ground = (tiles, observation.size, self.terrain(self._long(terrain)), self.road(self._long(road)), base)
            if memo is not None:
                memo["ground"] = ground  # holds the tuple, so "the very same" means what it says
        flags = [row[:] for row in ground[4]]
        for hero in observation.heroes:
            flags[cell_index(hero.position, width, height)][3] += 1.
        for town in observation.towns:
            flags[cell_index(town.position, width, height)][4] += 1.
        described = (observation.size, object_entries(observation.objects))
        things = None if memo is None else memo.get("things")
        if things is None or things[0] != described:
            objects = sorted(described[1])  # by position, kind, subtype, owner, band, threat
            object_grid = self.byte.weight.new_zeros(width * height * levels, 16)
            if objects:
                # Static content IDs are categorical bit patterns, not scalar ranks.
                attributes = [object_row(*entry[1:]) for entry in objects]
                indices = self._long([cell_index(entry[0], width, height) for entry in objects])
                object_grid = object_grid.index_add(0, indices, self.object_encoder(self._float(attributes)))
            things = (described, object_grid)
            if memo is not None:
                memo["things"] = things
        grid = torch.cat((ground[2], ground[3], things[1], self._float(flags)), -1)
        if levels == 1:  # exactly as before levels: another layout of the same numbers can round differently
            cells = self.map_cnn(grid.reshape(height, width, 33).permute(2, 0, 1).unsqueeze(0))
            return self.map_global(cells)[0], cells[0].permute(1, 2, 0).reshape(-1, 16)
        # Each level is one item of a batch through the same layers; the summary is the mean of the levels' own.
        cells = self.map_cnn(grid.reshape(levels, height, width, 33).permute(0, 3, 1, 2))
        return self.map_global(cells).mean(0), cells.permute(0, 2, 3, 1).reshape(-1, 16)

    def _encode_observation(self, observation, cache):
        memo = cache.get(_LEAF_MEMO)
        if memo is None or torch.is_grad_enabled():
            global_map, cells = self._encode_map(observation)
        else:
            # Most decisions are taken inside a window while the map stays as it is.
            key, last = map_key(observation), memo["map"]
            if last is not None and last[0] == key:
                global_map, cells = last[1]
            else:
                global_map, cells = self._encode_map(observation, memo)
                memo["map"] = (key, (global_map, cells))
        return global_map, self._encode_root(observation_semantics(observation), cache), cells

    def _check_step(self, frame, state):
        if type(frame) is not ContextualInput:
            raise ValueError("Encode frames with ContextualEncoder first")
        if not c.profile_for(frame.frame.schema).capabilities:
            raise ValueError("This model reads the expanded adventure history only")
        if (not isinstance(state, Tensor) or state.shape != (self.config.hidden_size,)
                or state.device != self.device or state.dtype != self.byte.weight.dtype):
            raise ValueError("State must match model dimensions, dtype and device")

    def _frame_features(self, frame, cache, final=False):
        """State-independent features; callers retain their own per-frame tree cache.

        ``final`` means nothing reads the cache after these features.
        """
        zero = self.byte.weight.new_zeros(self.config.feature_size)
        if frame.observation is None:
            map_features = own = zero
            cells = None
        else:
            map_features, own, cells = self._observation_features(frame.observation, cache)
        return torch.cat((self._encode_root(frame.semantics, cache, final), map_features, own)), cells

    def _observation_features(self, observation, cache):
        """``_encode_observation``, reused for the observation that was encoded last.

        A decision carries the very observation of the view before it. Only with
        the memo and a cache that holds nothing else yet, so the encoding and
        the tree cache entries it adds depend on the observation alone: a hit
        returns the stored tensors and adds exactly the stored cache entries,
        as the computation would.
        """
        memo = cache.get(_LEAF_MEMO)
        if memo is None or len(cache) != 1 or torch.is_grad_enabled():
            return self._encode_observation(observation, cache)
        last = memo["observation"]
        if last is not None and last[0] is observation:
            global_map, own, cells, added = last[1]
            cache.update(added)
            if _UNSETTLED in added:
                cache[_UNSETTLED] = list(added[_UNSETTLED])  # this frame's own list
            return global_map, own, cells
        global_map, own, cells = self._encode_observation(observation, cache)
        added = {tree: tensor for tree, tensor in cache.items() if tree is not _LEAF_MEMO}
        if _UNSETTLED in added:
            added[_UNSETTLED] = tuple(added[_UNSETTLED])
        memo["observation"] = (observation, (global_map, own, cells, added))
        return global_map, own, cells

    def forward_step(self, frame, state):
        self._check_step(frame, state)
        if frame.semantics is None:
            return StepOutput(state, None)
        cache = {}
        memo = self._memo()
        if memo is not None:
            cache[_LEAF_MEMO] = memo
        tree = frame.semantics
        if memo is not None and frame.observation is None and type(tree) is _Kept and not torch.is_grad_enabled():
            # A frame without an observation whose payload was built once: its input is a function of the
            # payload alone, and nothing reads the frame's tree cache afterwards.
            known, cells = memo["frame"].get(id(tree)), None
            if known is None:
                vector, _ = self._frame_features(frame, cache, final=True)
                if len(memo["frame"]) >= _KEPT_LIMIT:
                    memo["frame"].clear()  # bounded memory; a miss only joins the three parts again
                memo["frame"][id(tree)] = (tree, vector)  # holds the tree, so its id names nothing else
            else:
                vector = known[1]
        else:
            vector, cells = self._frame_features(frame, cache, final=frame.frame.kind != "decision")
        if memo is None:
            state = self.gru(vector, state)
        else:  # what ``nn.GRUCell`` does with one unbatched input
            state = torch.gru_cell(vector.unsqueeze(0), state.unsqueeze(0), *memo["gru"]).squeeze(0)
        decision = None
        if frame.frame.kind == "decision":
            distribution = ContextualDistribution(self, state, frame.frame.observation, frame.frame.offers,
                                                  cells, cache, frame.guard, frame.window_memory)
            value = self.value(state) if memo is None else F.linear(state, *memo["value"])
            decision = PolicyValue(value.squeeze(-1), distribution)
        return StepOutput(state, decision)


_ACTION_LIMIT = 65536
_ACTION_MEMO = {}  # (schema, kind, subject, the other fields) -> the action


class Recording:
    """What sampling one action read, in the order it read it, with no weight in it.

    ``trees`` are the semantic trees whose features the walk asked for and
    ``steps`` its conditional choices, each naming its trees by their position
    in ``trees``. ``heroes.learner.recipes.Recorder`` turns them into the
    conditionals of a recipe: the same ones the recipe compiler finds when it
    walks the recorded action again.
    """
    __slots__ = ("trees", "steps", "feature", "pending")

    def __init__(self):
        self.trees, self.steps, self.feature, self.pending = [], [], {}, None


def tempered(log_probs, temperature, generator=None):
    """An index drawn with probability proportional to ``p ** (1 / temperature)``; the most probable one at zero.

    A temperature below one sharpens each choice toward what the policy holds most likely, above one flattens it.
    The weights are taken relative to the most probable entry, so that a small temperature leaves that entry at one
    instead of every entry at zero. The log-probability a choice is recorded with stays the policy's own.
    """
    if not 0 <= temperature < float("inf"):
        raise ValueError("A sampling temperature is a finite number, zero or more")
    if bool(torch.isnan(log_probs).any()):
        raise ValueError("A choice among undefined probabilities")
    if temperature == 0:
        return int(torch.argmax(log_probs))
    weights = ((log_probs - log_probs.max()) / temperature).exp()
    noise = torch.empty_like(weights).exponential_(1, generator=generator)
    return int(torch.argmax(weights / noise))


class ContextualDistribution:
    """Typed autoregressive distribution, exact support and chosen-path log P.

    Quantity uses a balanced binary interval tree. At most 31 learned choices
    represent every legal int32 count. There is deliberately no entropy method:
    exact joint count entropy would require visiting every leaf. PPO starts with
    entropy coefficient zero, not a selected-path value mislabeled as entropy.
    """

    def __init__(self, model, state, observation, offers, cells, cache, guard=None, window_memory=frozenset()):
        self.model, self.state, self.observation, self.offers = model, state, observation, offers
        self.cells, self.cache = cells, cache
        self.guard = guard
        self.window_memory = window_memory
        self.recording = None  # a ``Recording`` to fill while an action is sampled
        self.temperature = 1.0  # of every sampled choice; training samples at one, an evaluation may ask for less
        self.query = None  # the state's policy query, computed at the first categorical choice
        # What the guard said of an action at this decision: a walk asks of the same action more than once (a kind
        # is tested on its representatives, then its permitted choices are listed), and the answer cannot change.
        self._permits = {}

    def _features(self, semantic):
        result = self.model._encode_root(semantic, self.cache)
        recording = self.recording
        if recording is not None:
            recording.feature[id(result)] = len(recording.trees)  # the cache keeps ``result`` alive during the walk
            recording.trees.append(semantic)
        return result

    def _logits(self, semantics):
        recording = self.recording
        first = len(recording.trees) if recording is not None else 0
        candidates = torch.stack([self._features(item) for item in semantics])
        if recording is not None:
            recording.pending = {"kind": "categorical", "roots": range(first, len(recording.trees))}
        query = self.query
        if query is None or torch.is_grad_enabled():
            # One decision asks for it at every categorical step with the same state: computed once without autograd.
            query = torch.tanh(self.model.policy_query(self.state))
            if not torch.is_grad_enabled():
                self.query = query
        return candidates.mv(query) / sqrt(self.model.config.feature_size)

    def _window_logits(self, semantics, flags):
        logits = self._logits(semantics)
        if not any(flags):
            return logits
        if self.recording is not None:
            self.recording.pending["window_memory"] = flags
        return logits + self.model.window_memory.weight * logits.new_tensor(flags)

    def _window_flags(self, kinds):
        """Bits in the same target order as each conditional choice in the action walk."""
        flags = {}
        for kind in {key[0] for key in self.window_memory}.intersection(kinds):
            flags[kind] = tuple(interaction_guard.nav_key(action, self.observation, self.offers) in self.window_memory
                                for action in self._representatives(kind) if self._permitted(action))
        return flags

    def _quantity_logits(self, features, low, high, maximum, depth):
        numeric = self.model._float((low / maximum, high / maximum, log1p(maximum), depth / 31))
        logits = self.model.quantity(torch.cat((self.state, features, numeric)))
        middle = (low + high) // 2
        offsets = self.model._float((log1p(middle - low), log1p(high - middle - 1)))
        if self.recording is not None:
            self.recording.pending = {"kind": "quantity", "root": self.recording.feature[id(features)],
                                      "numeric": numeric, "offsets": offsets}
        return logits + offsets

    def _level_cells(self, subject, width, height):
        """The cells a destination of ``subject`` is chosen among: those of the level the hero stands on, or with the
        level switch (native-commands-v1) of its other level."""
        if len(self.cells) == width * height:
            return self.cells
        level = next(hero.position for hero in self.observation.heroes if hero.handle == subject)[2]
        if self.observation.context.other_level:
            level = 1 - level
        return self.cells[level * width * height:(level + 1) * width * height]

    def _coordinate_positions(self, subject, width, height):
        hx = hy = 0
        if self.guard is not None:  # guarded policies see coordinates relative to the moving hero
            hx, hy, _ = next(hero.position for hero in self.observation.heroes if hero.handle == subject)
        return self.model._float([((x - hx) / max(width - 1, 1), (y - hy) / max(height - 1, 1))
                                  for y in range(height) for x in range(width)])

    def _coordinate_logits(self, semantic, subject, width, height):
        positions = self._coordinate_positions(subject, width, height)
        target = self._features(semantic).expand(width * height, -1)
        state = self.state.expand(width * height, -1)
        if self.recording is not None:
            self.recording.pending = {"kind": "coordinate", "root": len(self.recording.trees) - 1,
                                      "positions": positions, "indices": None}
        return self.model.coordinate(torch.cat((state, target, self._level_cells(subject, width, height), positions),
                                               -1)).squeeze(-1)

    def _coordinate_subset(self, logits, coordinates):
        indices = torch.tensor(coordinates, dtype=torch.long, device=logits.device)
        if self.recording is not None:
            self.recording.pending = {**self.recording.pending, "indices": indices}
        return logits[indices]

    def _choose(self, name, logits, selected, generator, trace):
        log_probs = torch.log_softmax(logits, 0)
        if selected is None and self.temperature != 1.0:
            selected = tempered(log_probs.detach(), self.temperature, generator)
        if selected is None:
            probabilities = log_probs.detach().exp()
            # A NaN, +inf or entirely -inf input makes every log-softmax entry NaN.
            # Let torch diagnose invalid inputs before drawing from the game generator.
            if (probabilities.device.type == "cpu" and probabilities.dtype == torch.float32
                    and probabilities.numel() and not isnan(probabilities[0].item())):
                # Same exponential draw, division and argmax as ATen's single-sample CPU path.
                noise = torch.empty_like(probabilities).exponential_(1, generator=generator)
                selected = int(torch.argmax(probabilities / noise))
            else:
                selected = int(torch.multinomial(probabilities, 1, generator=generator).item())
        trace.append(ConditionalProbability(name, selected, logits.numel(), log_probs[selected]))
        recording = self.recording
        if recording is not None:
            recording.steps.append({**recording.pending, "selected": selected})
            recording.pending = None
        return selected

    def _kinds(self):
        kinds = self._native_kinds()
        if self.guard is None:
            return kinds
        guard, offers = self.guard, self.offers
        blocked = guard.blocked_management_subjects
        # A rearrangement (split, merge, swap) is charged to the displayed armies of its two slots; when every
        # displayed army's subject is past its budget, the guard refuses each pair (GuardSupport.permits, first
        # test), so the kind has no permitted representative and its pairs need not be asked one by one.
        barred = bool(blocked and offers.armies and not interaction_guard._mandatory(offers)
                      and all(army.subject in blocked for army in offers.armies))
        return tuple(kind for kind in kinds if not (barred and kind in interaction_guard._ARRANGEMENTS)
                     and any(self._permitted(action) for action in self._representatives(kind)))

    def _native_kinds(self):
        if self.offers.capability_panel is not None:
            panel = self.offers.capability_panel
            return (("close_capability",) if not panel.mandatory else ()) + tuple(
                kind for kind in c.CAPABILITY_ACTIONS if any(choice.kind == kind for choice in panel.choices))
        kinds = self._window_kinds()
        return kinds + (("open_capability",) if self.offers.capability_controls else ())

    def _window_kinds(self):
        offers, context = self.offers, self.offers.context
        if context.kind == "dialog":
            return ("choose_dialog",)
        if context.kind == "map":
            movable = offers.hero_refs if offers.movable_hero_refs is None else offers.movable_hero_refs
            return tuple(kind for kind in _ACTIONS if kind == "end_turn"
                         or kind == "move_to" and movable or kind == "open_hero" and offers.hero_refs
                         or kind == "open_town" and offers.town_refs or kind == "switch_level" and offers.level_switch)
        if context.kind == "stack":
            if context.panel == "overview":
                return (("back",) + (("select_upgrade",) if offers.stack_panel.offers else ())
                        + (("dismiss_stack",) if offers.stack_panel.dismissable else ()))
            return ("back",) + (("upgrade_stack",) if offers.stack_panel.affordable else ())
        if offers.armies:
            kinds = ("close",) + (("open_panel",) if offers.panel and offers.panel.controls else ())
            kinds += tuple(kind for kind in ("split_stack", "merge_stacks", "swap_stacks") if c.has_army_operation(offers.armies, kind))
            kinds += (("open_stack",) if any(slot.count for army in offers.armies for slot in army.slots) else ())
            if context.kind == "town" and any(army.role in ("garrison_hero", "visiting_hero") for army in offers.armies):
                kinds += ("swap_garrison",)
            return kinds
        if offers.panel is None:
            return ("close",)
        if context.panel == "overview":
            kinds = ("close", "open_panel") if offers.panel.controls else ("close",)
            return kinds + (("transfer_stack",) if offers.panel.armies and offers.panel.armies.choices() else ())
        if context.panel == "hall":
            return ("open_building", "back") if offers.panel.buildings else ("back",)
        if context.panel == "building":
            return ("construct", "back") if offers.panel.building.status == "allowed" else ("back",)
        if context.panel == "tavern":
            tavern = offers.panel.tavern
            return (("back",) + (("select_hero",) if tavern.offers else ())
                    + (("hire_hero",) if tavern.recruit_status == "allowed" else ()))
        recruitment = offers.panel.recruitment
        return ("back", "select_recruit", "recruit") if recruitment.slider_max else ("back", "select_recruit")

    def _action(self, kind, **values):
        subject = None if kind in ("close", "end_turn", "switch_level") else self.offers.context.subject
        # A walk asks for the same few actions again and again; an action is a frozen value, so one object serves.
        key = (self.offers.schema, kind, subject, *values.items())
        action = _ACTION_MEMO.get(key)
        if action is None:
            action = c.Action(kind, schema=self.offers.schema, **dict({"subject": subject}, **values))
            if len(_ACTION_MEMO) >= _ACTION_LIMIT:
                _ACTION_MEMO.clear()  # bounded memory; a miss only builds the action again
            _ACTION_MEMO[key] = action
        return action

    def _permitted(self, action):
        if self.guard is None:
            return True
        known = self._permits.get(action)
        if known is None:
            known = self._permits[action] = self.guard.permits(action, self.observation, self.offers)
        return known

    def _filtered(self, choices, action_for):
        # Quantity-bearing choices supply a permitted representative; their
        # count tree separately excludes an immediately repeated quantity.
        if self.guard is None:
            return choices
        return tuple(choice for choice in choices if self._permitted(action_for(choice)))

    def _coordinates(self, subject):
        return self.guard.movement_coordinates(subject, self.observation, self.offers)

    def _subjects(self, kind):
        refs = (self.offers.town_refs if kind == "open_town" else self.offers.movable_hero_refs
                if kind == "move_to" and self.offers.movable_hero_refs is not None else self.offers.hero_refs)
        if self.guard is None:
            return refs
        if kind == "move_to":
            return tuple(ref for ref in refs if ref in self.guard.movable_heroes
                         and next(self._coordinates(ref), None) is not None)
        return self._filtered(refs, lambda ref: self._action(kind, subject=ref))

    def _panel_action(self, control):
        return self._action("open_panel", panel=control.panel,
                            selection=control.ref if control.panel == "recruitment" else None)

    def _pair_action(self, kind, pair):
        source, destination, maximum = pair
        if kind in ("transfer_stack", "split_stack"):
            return self._quantity_representative(kind, maximum, selection=source, destination=destination)
        return self._action(kind, selection=source, destination=destination)

    def _repeated_quantity(self, action):
        return self.guard.repeated_quantity(action, self.observation, self.offers) if self.guard else None

    def _quantity_representative(self, kind, maximum, **values):
        action = self._action(kind, count=1, **values)
        if maximum > 1 and self._repeated_quantity(action) == 1:
            return self._action(kind, count=2, **values)
        return action

    def _choose_count(self, choose, features, maximum, selected, excluded):
        low, high, depth = 1, maximum, 0
        while low < high:
            middle = (low + high) // 2
            # If a branch contains only the excluded quantity, take its sibling.
            if excluded == low == middle:
                branch = 1
            elif excluded == high == middle + 1:
                branch = 0
            else:
                logits = self._quantity_logits(features, low, high, maximum, depth)
                branch = choose(f"count:{low}:{high}", logits, int(selected > middle) if selected else None)
            if branch:
                low = middle + 1
            else:
                high = middle
            depth += 1
        return low

    def _representatives(self, kind):
        """One completion per non-quantity leaf, used before choosing a kind.

        Movement stays lazy here, so testing whether a hero has a destination
        never materializes the rectangle or scores a second policy distribution.
        """
        offers = self.offers
        if kind in ("move_to", "open_hero", "open_town"):
            for ref in self._subjects(kind):
                if kind == "move_to":
                    index = next(self._coordinates(ref), None)
                    if index is not None:
                        yield self._action(kind, subject=ref, x=index % offers.size[0], y=index // offers.size[0])
                else:
                    yield self._action(kind, subject=ref)
        elif kind == "open_capability":
            for panel in offers.capability_controls:
                yield self._action(kind, panel=panel)
        elif kind in c.CAPABILITY_ACTIONS:
            for choice in offers.capability_panel.choices:
                if choice.kind == kind:
                    yield (self._quantity_representative(kind, choice.max_count, selection=choice.ref)
                           if kind == "trade_resource" else self._action(kind, selection=choice.ref))
        elif kind == "choose_dialog":
            for choice in offers.dialog_panel.choices:
                yield self._action(kind, selection=choice.ref)
        elif kind == "open_panel":
            for control in offers.panel.controls:
                yield self._panel_action(control)
        elif kind == "open_stack":
            for army in offers.armies:
                for slot in army.slots:
                    if slot.count:
                        yield self._action(kind, selection=slot.ref)
        elif kind in ("select_upgrade", "open_building", "select_recruit", "select_hero"):
            choices = (offers.stack_panel.offers if kind == "select_upgrade" else
                       offers.panel.buildings if kind == "open_building" else
                       offers.panel.tavern.offers if kind == "select_hero" else offers.panel.recruitment.offers)
            for choice in choices:
                yield self._action(kind, selection=choice.ref)
        elif kind in ("transfer_stack", "split_stack", "merge_stacks", "swap_stacks"):
            choices = (offers.panel.armies.choices() if kind == "transfer_stack"
                       else c.army_operation_choices(offers.armies, kind))
            for pair in choices:
                yield self._pair_action(kind, pair)
        elif kind == "recruit":
            recruit = offers.panel.recruitment
            yield self._quantity_representative(kind, recruit.slider_max, selection=recruit.selected_offer_ref,
                                                destination=recruit.destination.ref)
        elif kind == "construct":
            yield self._action(kind, selection=offers.panel.building.ref)
        elif kind == "hire_hero":
            yield self._action(kind, selection=offers.panel.tavern.selected_offer_ref)
        elif kind == "upgrade_stack":
            yield self._action(kind, selection=offers.stack_panel.selected_upgrade_ref)
        else:
            yield self._action(kind)

    def _walk(self, action=None, generator=None):
        if action is not None and (not self.offers.permits(action) or not self._permitted(action)):
            raise ValueError("Action is outside this exact behavior support")
        memo = self.model._memo()  # revalidated: weights or modes may differ from forward_step
        if memo is not self.cache.get(_LEAF_MEMO):
            # Values cached under other weights or modes must never seed internal-node entries.
            if self.cache.get(_LEAF_MEMO) is not None:
                self.model._settle(self.cache)
            self.cache[_EXACT_CACHE] = False
        if memo is None:
            self.cache.pop(_LEAF_MEMO, None)
        else:
            self.cache[_LEAF_MEMO] = memo
        trace = []

        def choose(name, logits, selected=None):
            return self._choose(name, logits, selected, generator, trace)

        kinds = self._kinds()
        window_flags = self._window_flags(kinds) if self.window_memory else {}
        # A type with only stale targets must be distinguishable before selecting
        # its target, especially when that second choice has only one option.
        fully_visited = {kind for kind, flags in window_flags.items() if flags and all(flags)}
        all_stale = tuple(kind in fully_visited for kind in kinds) if fully_visited else ()
        logits = self._window_logits([_node("action_kind", _text(k)) for k in kinds], all_stale)
        kind = kinds[choose("kind", logits, kinds.index(action.kind) if action else None)]

        def target_logits(semantics):
            return self._window_logits(semantics, window_flags.get(kind, ()))

        subject = panel = selection = destination = x = y = count = None
        if kind == "open_capability":
            controls = self._filtered(self.offers.capability_controls, lambda panel: self._action(kind, panel=panel))
            index = choose("capability_panel", target_logits([_node("capability_panel", _text(item)) for item in controls]),
                           controls.index(action.panel) if action else None)
            subject, panel = self.offers.context.subject, controls[index]
        elif kind == "close_capability":
            subject = self.offers.context.subject
        elif kind in c.CAPABILITY_ACTIONS:
            choices = self._filtered(tuple(item for item in self.offers.capability_panel.choices if item.kind == kind),
                                     lambda item: self._quantity_representative(kind, item.max_count, selection=item.ref)
                                     if kind == "trade_resource" else self._action(kind, selection=item.ref))
            index = choose("capability_choice", self._logits([_capability_choice(item, self.observation) for item in choices]),
                           next(i for i, item in enumerate(choices) if item.ref == action.selection) if action else None)
            choice = choices[index]
            subject, selection = self.offers.context.subject, choice.ref
            if kind == "trade_resource":
                features = self._features(_capability_choice(choice, self.observation))
                excluded = self._repeated_quantity(self._action(kind, selection=selection, count=1))
                count = self._choose_count(choose, features, choice.max_count, action.count if action else None, excluded)
        elif kind == "choose_dialog":
            delivered = self.offers.dialog_panel
            choices = delivered.choices
            index = choose("dialog_choice", self._logits([_dialog_choice(delivered, item) for item in choices]),
                           next(i for i, item in enumerate(choices) if item.ref == action.selection) if action else None)
            subject, selection = self.offers.context.subject, choices[index].ref
        elif kind in ("move_to", "open_hero", "open_town"):
            refs = self._subjects(kind)
            semantics = [_node(kind, _subject(self.observation, ref)) for ref in refs]
            index = choose("subject", target_logits(semantics), refs.index(action.subject) if action else None)
            subject = refs[index]
            if kind == "move_to":
                width, height, _ = self.offers.size
                logits = self._coordinate_logits(semantics[index], subject, width, height)
                if self.guard is None:
                    index = choose("coordinate", logits, action.y * width + action.x if action else None)
                else:
                    coordinates = tuple(self._coordinates(subject))
                    logits = self._coordinate_subset(logits, coordinates)
                    index = coordinates[choose("coordinate", logits,
                                        coordinates.index(action.y * width + action.x) if action else None)]
                x, y = index % width, index // width
        elif kind == "open_panel":
            controls = self.offers.panel.controls
            # Hall and tavern each have one semantic navigation action;
            # duplicate controls must never double-count its probability mass.
            if any(sum(control.panel == panel for control in controls) > 1 for panel in ("hall", "tavern")):
                raise ValueError("Duplicate semantic town panel controls")
            controls = self._filtered(controls, self._panel_action)
            selected = next((i for i, control in enumerate(controls) if action and control.panel == action.panel
                             and (control.panel in ("hall", "tavern") or control.ref == action.selection)), None)
            index = choose("control", target_logits([_semantic(control) for control in controls]), selected)
            control = controls[index]
            subject, panel = self.offers.context.subject, control.panel
            selection = control.ref if panel == "recruitment" else None
        elif kind == "open_stack":
            choices = tuple(slot.ref for army in self.offers.armies for slot in army.slots if slot.count)
            choices = self._filtered(choices, lambda ref: self._action(kind, selection=ref))
            index = choose("selection", target_logits([_army_slot(self.observation, ref, receiving=False) for ref in choices]),
                           choices.index(action.selection) if action else None)
            subject, selection = self.offers.context.subject, choices[index]
        elif kind == "select_upgrade":
            choices = self._filtered(self.offers.stack_panel.offers, lambda item: self._action(kind, selection=item.ref))
            index = choose("selection", self._logits([_semantic(item) for item in choices]),
                           next(i for i, item in enumerate(choices) if item.ref == action.selection) if action else None)
            subject, selection = self.offers.context.subject, choices[index].ref
        elif kind in ("open_building", "select_recruit", "select_hero"):
            choices = (self.offers.panel.buildings if kind == "open_building" else
                       self.offers.panel.tavern.offers if kind == "select_hero" else self.offers.panel.recruitment.offers)
            choices = self._filtered(choices, lambda item: self._action(kind, selection=item.ref))
            index = choose("selection", target_logits([_semantic(item) for item in choices]),
                           next(i for i, item in enumerate(choices) if item.ref == action.selection) if action else None)
            subject, selection = self.offers.context.subject, choices[index].ref
        elif kind in ("transfer_stack", "split_stack", "merge_stacks", "swap_stacks"):
            exchange = self.offers.panel.armies if kind == "transfer_stack" else None
            choices = exchange.choices() if exchange else c.army_operation_choices(self.offers.armies, kind)
            choices = self._filtered(choices, lambda pair: self._pair_action(kind, pair))
            sources = tuple(dict.fromkeys(source for source, _, _ in choices))
            source_semantics = [_army_slot(self.observation, ref, receiving=False) for ref in sources]
            if kind != "transfer_stack": source_semantics = [_node(kind, item) for item in source_semantics]
            source_index = choose("source_slot", self._logits(source_semantics),
                                  sources.index(action.selection) if action else None)
            selection = sources[source_index]
            destinations = tuple(destination for source, destination, _ in choices if source == selection)
            destination_index = choose("destination_slot", self._logits([
                _node("transfer_pair" if kind == "transfer_stack" else kind + "_pair", _army_slot(self.observation, selection, receiving=False),
                      _army_slot(self.observation, ref, receiving=True)) for ref in destinations]),
                destinations.index(action.destination) if action else None)
            destination = destinations[destination_index]
            subject = self.offers.context.subject
            maximum = (exchange.maximum(selection, destination) if exchange else
                               c.army_operation_maximum(self.offers.armies, kind, selection, destination))
            features = self._features(_node("transfer_quantity" if kind == "transfer_stack" else kind + "_quantity", _army_slot(self.observation, selection, receiving=False),
                                           _army_slot(self.observation, destination, receiving=True)))
            if kind in ("transfer_stack", "split_stack"):
                excluded = self._repeated_quantity(self._action(kind, selection=selection, destination=destination, count=1))
                count = self._choose_count(choose, features, maximum, action.count if action else None, excluded)
        elif kind in ("construct", "back", "recruit", "hire_hero", "swap_garrison", "upgrade_stack", "dismiss_stack"):
            subject = self.offers.context.subject
            if kind == "upgrade_stack":
                selection = self.offers.stack_panel.selected_upgrade_ref
            elif kind == "construct":
                selection = self.offers.panel.building.ref
            elif kind == "hire_hero":
                selection = self.offers.panel.tavern.selected_offer_ref
            elif kind == "recruit":
                recruit = self.offers.panel.recruitment
                selection, destination = recruit.selected_offer_ref, recruit.destination.ref
                chosen = next(card for card in recruit.offers if card.ref == selection)
                features = self._features(_node("quantity", _semantic(chosen), _semantic(recruit.destination)))
                excluded = self._repeated_quantity(self._action(kind, selection=selection, destination=destination, count=1))
                count = self._choose_count(choose, features, recruit.slider_max, action.count if action else None, excluded)
        selected_action = c.Action(kind, subject, x, y, schema=self.offers.schema,
                                   panel=panel, selection=selection, count=count, destination=destination)
        if not self.offers.permits(selected_action) or not self._permitted(selected_action) or action is not None and selected_action != action:
            raise ValueError("Conditional action construction disagrees with support")
        return selected_action, ActionEvaluation(torch.stack([part.log_prob for part in trace]).sum(), tuple(trace))

    def settled_cache(self):
        """The decision's tree cache with every subtree written, as a computation without the memo leaves it."""
        if self.cache.get(_LEAF_MEMO) is not None:
            self.model._settle(self.cache)
        return self.cache

    def sample_evaluated(self, generator=None):
        """A sampled action with its evaluation: only the selected indices come from the generator."""
        return self._walk(generator=generator)

    def evaluate(self, action):
        return self._walk(action=action)[1]

    def log_prob(self, action):
        return self.evaluate(action).log_prob
