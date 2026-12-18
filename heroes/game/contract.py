"""The typed game contract: what one player is shown and what they may do.

Frozen records describe observations, offers, actions, results and events.
``PlayerHistory`` is one seat's append-only frame stream and checks every frame
against the order the engine must follow; a frame that breaks it is refused.
Validation checks shape and chronology, not whether the engine told the truth
about visibility. Routing handles and revisions are bookkeeping, never features.
"""
from __future__ import annotations

from dataclasses import MISSING, dataclass, fields, replace
import marshal
import re

SCHEMA = "heroes-player-history-v2"
ACTION_SCHEMA = "heroes-context-actions-v2"
ENVIRONMENT = "adventure-windows-v1"
TOWN_SCHEMA = "heroes-player-history-v3"
TOWN_ACTION_SCHEMA = "heroes-context-actions-v3"
TOWN_ENVIRONMENT = "adventure-town-v1"
ARMIES_SCHEMA = "heroes-player-history-v4"
ARMIES_ACTION_SCHEMA = "heroes-context-actions-v4"
ARMIES_ENVIRONMENT = "adventure-armies-v1"
HEROES_SCHEMA = "heroes-player-history-v5"
HEROES_ACTION_SCHEMA = "heroes-context-actions-v5"
HEROES_ENVIRONMENT = "adventure-heroes-v1"
MANAGEMENT_SCHEMA = "heroes-player-history-v6"
MANAGEMENT_ACTION_SCHEMA = "heroes-context-actions-v6"
MANAGEMENT_ENVIRONMENT = "adventure-army-management-v1"
DIALOGS_SCHEMA = "heroes-player-history-v7"
DIALOGS_ACTION_SCHEMA = "heroes-context-actions-v7"
DIALOGS_ENVIRONMENT = "adventure-dialogs-v1"
EXPANDED_SCHEMA = "heroes-player-history-v8"
EXPANDED_ACTION_SCHEMA = "heroes-context-actions-v8"
EXPANDED_ENVIRONMENT = "adventure-capabilities-v1"
OWN_ARMY_INFORMATION = "own-army-details-v1"
MAX_INT = 2**63 - 1
# The size bands a neutral stack can show (ObjectView.quantity): CCreature::CreatureQuantityId, "few" to "legion".
STACK_SIZE_BANDS = 9
# The threat levels a neutral stack can show (ObjectView.threat): VCMI's popup, "effortless" to "impossible".
THREAT_LEVELS = 12
# "shipyard" and "build_boat": native-commands-v1 only (a town's shipyard window, CShipyardWindow).
# "shipyards": a hero's remote shipyard windows (native-commands-v1): the native click on an own or allied map shipyard
# the selected hero has no path to opens that shipyard's window (AdventureMapInterface, turns == 255).
CAPABILITY_PANELS = ("marketplace", "purchases", "artifacts", "spellbook", "visions", "level_up", "spell_target", "world_view",
                     "shipyard", "shipyards")
CAPABILITY_ACTIONS = ("trade_resource", "buy_artifact", "move_artifact", "assemble_artifact",
                      "disassemble_artifact", "cast_adventure_spell", "choose_level_up",
                      "choose_spell_target", "cancel_spell_target", "inspect_object", "build_boat")
CAPABILITY_MUTATIONS = tuple(kind for kind in CAPABILITY_ACTIONS if kind != "inspect_object")


@dataclass(frozen=True)
class InterfaceProfile:
    environment: str
    history_schema: str
    action_schema: str
    protocol: int
    version: int

    @property
    def town_economy(self):
        return self.version in (3, 4, 5, 6, 7, 8)

    @property
    def army_transfer(self):
        return self.version in (4, 5)

    @property
    def hero_recruitment(self):
        return self.version in (5, 6, 7, 8)

    @property
    def army_management(self):
        return self.version in (6, 7, 8)

    @property
    def dialogs(self):
        return self.version in (7, 8)

    @property
    def capabilities(self):
        return self.version == 8


WINDOWS_PROFILE = InterfaceProfile(ENVIRONMENT, SCHEMA, ACTION_SCHEMA, 4, 2)
TOWN_PROFILE = InterfaceProfile(TOWN_ENVIRONMENT, TOWN_SCHEMA, TOWN_ACTION_SCHEMA, 5, 3)
ARMIES_PROFILE = InterfaceProfile(ARMIES_ENVIRONMENT, ARMIES_SCHEMA, ARMIES_ACTION_SCHEMA, 6, 4)
HEROES_PROFILE = InterfaceProfile(HEROES_ENVIRONMENT, HEROES_SCHEMA, HEROES_ACTION_SCHEMA, 7, 5)
MANAGEMENT_PROFILE = InterfaceProfile(MANAGEMENT_ENVIRONMENT, MANAGEMENT_SCHEMA, MANAGEMENT_ACTION_SCHEMA, 8, 6)
DIALOGS_PROFILE = InterfaceProfile(DIALOGS_ENVIRONMENT, DIALOGS_SCHEMA, DIALOGS_ACTION_SCHEMA, 9, 7)
EXPANDED_PROFILE = InterfaceProfile(EXPANDED_ENVIRONMENT, EXPANDED_SCHEMA, EXPANDED_ACTION_SCHEMA, 10, 8)


_PROFILES = {}  # a name already looked up -> its profile; every value checked frames carry is one of a handful


def profile_for(value):
    """Select an explicit interface/history/action version; v2 remains the default."""
    try:
        found = _PROFILES.get(value)
    except TypeError:  # an unhashable value names no profile; the search below says so
        found = None
    if found is not None:
        return found
    for profile in (WINDOWS_PROFILE, TOWN_PROFILE, ARMIES_PROFILE, HEROES_PROFILE, MANAGEMENT_PROFILE, DIALOGS_PROFILE, EXPANDED_PROFILE):
        if value in (profile.environment, profile.history_schema, profile.action_schema):
            if type(value) is str:
                _PROFILES[value] = profile
            return profile
    raise ValueError("Unsupported contextual interface/schema")


def _integer(value, low=0, high=MAX_INT, name="integer"):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Invalid {name}")


def _text(value, name="handle"):
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"Invalid {name}")


def _tuple(value, member_type, name):
    if type(value) is not tuple or any(type(x) is not member_type for x in value):
        raise ValueError(f"{name} must be an immutable tuple of {member_type.__name__}")


# A map has a surface and at most one underground level (the original game's format). Positions are (x, y, z)
# everywhere; a movement destination names x and y on the level its hero stands on (``Action``).
MAX_LEVELS = 2


def _position(value):
    if type(value) is not tuple or len(value) != 3:
        raise ValueError("Position must be an immutable (x, y, z)")
    for x in value:
        _integer(x)


def _unique(values, name):
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {name}")


@dataclass(frozen=True)
class Context:
    kind: str = "map"
    subject: str | None = None
    panel: str | None = None
    selection: str | None = None
    # native-commands-v1: the map shows each hero's other level (the adventure map's level switch after the hero is
    # selected), so move_to coordinates name a tile of the level the moving hero does not stand on.
    other_level: bool | None = None  # True while shown; absent otherwise, so older contexts read as before

    def __post_init__(self):
        if self.kind not in ("map", "hero", "town", "exchange", "stack", "dialog", "capability"):
            raise ValueError("Unsupported context")
        if self.other_level is not None and (self.other_level is not True or self.kind != "map"):
            raise ValueError("Only the map context shows the other level")
        if self.kind == "map":
            if self.subject is not None:
                raise ValueError("Map context has no subject")
        else:
            _text(self.subject)
        if self.kind == "capability":
            if self.panel not in CAPABILITY_PANELS:
                raise ValueError("Unknown capability panel")
            if self.panel in ("level_up", "spell_target", "world_view"):
                _text(self.selection)
            elif self.panel == "shipyard" and self.selection is not None:
                _text(self.selection)  # a map shipyard's window, delivered by its visit
            elif self.selection is not None:
                raise ValueError("Only a delivered native query carries a capability selection")
        elif self.kind == "dialog":
            _text(self.selection)
            if self.panel is not None:
                raise ValueError("Adventure dialog has no subpanel")
        elif self.kind == "exchange":
            _text(self.selection)
            if self.panel is not None or self.subject == self.selection:
                raise ValueError("Exchange requires two distinct own heroes and no panel")
        elif self.kind == "stack":
            _text(self.selection)
            if self.panel not in ("overview", "upgrade"):
                raise ValueError("Stack requires an explicit overview or upgrade panel")
        elif self.kind != "town":
            if self.panel is not None or self.selection is not None:
                raise ValueError("This context has no panel or selection")
        else:
            if self.panel not in (None, "overview", "hall", "building", "recruitment", "tavern"):
                raise ValueError("Unsupported town panel")
            if self.panel in ("building", "recruitment"):
                _text(self.selection)
            elif self.selection is not None:
                raise ValueError("Only building or recruitment panels have a selection")


@dataclass(frozen=True)
class Action:
    kind: str
    subject: str | None = None
    x: int | None = None  # move_to: a tile of the level its hero stands on (the map's only level, or one of two)
    y: int | None = None
    schema: str = ACTION_SCHEMA
    panel: str | None = None
    selection: str | None = None
    count: int | None = None
    destination: str | None = None

    def __post_init__(self):
        profile = profile_for(self.schema)
        if self.schema != profile.action_schema:
            raise ValueError("Expected an action schema")
        town_actions = ("open_panel", "open_building", "construct", "back", "select_recruit", "recruit")
        if profile.army_transfer:
            town_actions += ("transfer_stack",)
        if profile.hero_recruitment:
            town_actions += ("select_hero", "hire_hero")
        if profile.army_management:
            town_actions += ("split_stack", "merge_stacks", "swap_stacks", "swap_garrison",
                             "open_stack", "select_upgrade", "upgrade_stack", "dismiss_stack")
        if profile.dialogs:
            town_actions += ("choose_dialog",)
        if profile.capabilities:
            town_actions += ("open_capability", "close_capability", *CAPABILITY_ACTIONS)
        if profile.capabilities:
            town_actions += ("switch_level",)
        if self.kind not in ("move_to", "open_hero", "open_town", "close", "end_turn", *(
                town_actions if profile.town_economy else ())):
            raise ValueError("Unsupported contextual action")
        if self.kind in ("move_to", "open_hero", "open_town", *(kind for kind in town_actions if kind != "switch_level")):
            _text(self.subject)
        elif self.subject is not None:
            raise ValueError("This action has no subject")
        if self.kind == "move_to":
            _integer(self.x)
            _integer(self.y)
        elif self.x is not None or self.y is not None:
            raise ValueError("Only destination movement takes coordinates")
        if self.kind == "open_capability":
            if self.panel not in ("marketplace", "purchases", "artifacts", "spellbook", "visions", "shipyard", "shipyards") or self.selection is not None:
                raise ValueError("Capability navigation selects an explicit available window")
        elif self.kind == "open_panel":
            if self.panel == "recruitment":
                _text(self.selection)
            elif self.panel not in (("hall", "tavern") if profile.hero_recruitment else ("hall",)) or self.selection is not None:
                raise ValueError("Unsupported explicit town panel selection")
        elif self.kind in ("open_building", "construct", "select_recruit", "recruit", "transfer_stack", "select_hero", "hire_hero",
                           "split_stack", "merge_stacks", "swap_stacks", "open_stack", "select_upgrade", "upgrade_stack", "choose_dialog", *CAPABILITY_ACTIONS):
            _text(self.selection)
            if self.panel is not None:
                raise ValueError("This action selects a displayed entry, not a panel")
        elif self.panel is not None or self.selection is not None:
            raise ValueError("This action has no panel selection")
        if self.kind == "trade_resource":
            _integer(self.count, low=1, high=2**31 - 1, name="explicit trade lots")
            if self.destination is not None:
                raise ValueError("A trade binds its displayed resource pair through the selection")
        elif self.kind in ("recruit", "transfer_stack", "split_stack"):
            _integer(self.count, low=1, high=2**31 - 1, name="explicit creature count")
            _text(self.destination)
        elif self.kind in ("merge_stacks", "swap_stacks"):
            _text(self.destination)
            if self.count is not None:
                raise ValueError("Whole-stack operation has no quantity parameter")
        elif self.count is not None or self.destination is not None:
            raise ValueError("Only recruitment or stack movement supplies a count and destination")


BUILDING_STATUSES = ("have_capital", "no_water", "forbidden", "add_mages_guild", "already_present",
                     "cant_build_today", "no_resources", "allowed", "prerequires", "missing_base")
# A text id's scope is "core" for the base game or a mod's own (up to four parts, such as "hota.bulwark"), and an
# identifier may begin with a digit (the HotA port's "03illor"): still static ids of types, never their state.
_SCOPED = r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*){0,3}\.[A-Za-z0-9][A-Za-z0-9_]{0,63}"
_BUILDING_TEXT_ID = re.compile(r"building\." + _SCOPED + r"\.[A-Za-z0-9][A-Za-z0-9_]{0,63}\.(name|description)")


def _building_text(value, suffix):
    if type(value) is not str or _BUILDING_TEXT_ID.fullmatch(value) is None or not value.endswith("." + suffix):
        raise ValueError("Expected a static core building text ID")


@dataclass(frozen=True)
class Requirement:
    """Only the minimized requirement expression displayed in an open detail."""
    op: str
    name_text_id: str | None = None
    children: tuple[Requirement, ...] = ()

    def __post_init__(self):
        _tuple(self.children, Requirement, "requirement children")
        if self.op == "building":
            _building_text(self.name_text_id, "name")
            if self.children:
                raise ValueError("A requirement leaf has no children")
        elif self.op in ("all", "any", "none"):
            if self.name_text_id is not None:
                raise ValueError("A requirement expression has no building name")
        else:
            raise ValueError("Unsupported displayed requirement operation")
        pending = [(self, 0)]
        count = 0
        while pending:
            node, depth = pending.pop()
            count += 1
            if count > 128 or depth > 16:
                raise ValueError("Displayed requirement expression exceeds bounds")
            pending.extend((child, depth + 1) for child in node.children)


@dataclass(frozen=True)
class PanelControl:
    panel: str
    ref: str

    def __post_init__(self):
        if self.panel not in ("hall", "recruitment", "tavern"):
            raise ValueError("Unsupported town navigation control")
        _text(self.ref)


@dataclass(frozen=True)
class BuildingChoice:
    ref: str
    name_text_id: str
    status: str

    def __post_init__(self):
        _text(self.ref)
        _building_text(self.name_text_id, "name")
        if self.status not in BUILDING_STATUSES:
            raise ValueError("Unsupported displayed construction status")


@dataclass(frozen=True)
class BuildingDetails:
    ref: str
    name_text_id: str
    description_text_id: str
    status: str
    cost: tuple[int, ...]
    requirements: Requirement | None = None

    def __post_init__(self):
        BuildingChoice(self.ref, self.name_text_id, self.status)
        _building_text(self.description_text_id, "description")
        if self.description_text_id[:-11] != self.name_text_id[:-4]:
            raise ValueError("Building name and description must identify the same definition")
        _tuple(self.cost, int, "construction cost")
        if len(self.cost) != 7:
            raise ValueError("Construction cost requires seven resource amounts")
        for amount in self.cost:
            _integer(amount, high=2**31 - 1)
        if self.status in ("prerequires", "missing_base"):
            if type(self.requirements) is not Requirement:
                raise ValueError("Displayed prerequisite status requires its expression")
            if self.status == "missing_base" and self.requirements.op != "building":
                raise ValueError("Missing base displays one building name")
        elif self.requirements is not None:
            raise ValueError("This detail status does not display prerequisites")


@dataclass(frozen=True)
class RecruitChoice:
    ref: str
    creature: int

    def __post_init__(self):
        _text(self.ref)
        # This is a static creature definition ID, as in a visible ArmyStack.
        _integer(self.creature, high=2**31 - 1)


@dataclass(frozen=True)
class RecruitDestination:
    ref: str
    role: str

    def __post_init__(self):
        _text(self.ref)
        if self.role not in ("town_garrison", "garrison_hero"):
            raise ValueError("Recruitment targets only the visible town upper army")


@dataclass(frozen=True)
class RecruitmentPanel:
    control_ref: str
    offers: tuple[RecruitChoice, ...]
    selected_offer_ref: str
    stock: int
    unit_cost: tuple[int, ...]
    slider_max: int
    destination: RecruitDestination

    def __post_init__(self):
        _text(self.control_ref)
        _tuple(self.offers, RecruitChoice, "recruitment cards")
        if not 1 <= len(self.offers) <= 32:
            raise ValueError("Recruitment requires bounded displayed creature cards")
        _unique([offer.ref for offer in self.offers], "creature offer")
        _unique([offer.creature for offer in self.offers], "displayed creature")
        if self.selected_offer_ref not in {offer.ref for offer in self.offers}:
            raise ValueError("Selected creature must be a displayed card")
        _integer(self.stock, high=2**31 - 1, name="available creatures")
        _integer(self.slider_max, high=self.stock, name="recruitment slider maximum")
        _tuple(self.unit_cost, int, "selected creature unit cost")
        if len(self.unit_cost) != 7:
            raise ValueError("Unit cost requires seven resource amounts")
        for amount in self.unit_cost:
            _integer(amount, high=2**31 - 1)
        if type(self.destination) is not RecruitDestination:
            raise ValueError("Recruitment requires the typed upper-army destination")


# A hero type's static name, "hero.<mod scope>.<identifier>.name": the base game's scope is "core", a mod's is its
# own (the HotA port's are like "hero.hota.cove.03illor.name"). It names a type, never a hero's army or history.
_HERO_NAME_TEXT_ID = re.compile(r"hero\." + _SCOPED + r"\.name")
HERO_RECRUIT_STATUSES = ("allowed", "no_gold", "total_limit", "map_limit", "visitor_present", "no_offer")


@dataclass(frozen=True)
class HeroRecruitChoice:
    """A displayed tavern portrait/name card, never a hero object query."""
    ref: str
    portrait: int
    name_text_id: str

    def __post_init__(self):
        _text(self.ref)
        _integer(self.portrait, high=2**31 - 1)
        if type(self.name_text_id) is not str or _HERO_NAME_TEXT_ID.fullmatch(self.name_text_id) is None:
            raise ValueError("Expected a static hero name text ID")


@dataclass(frozen=True)
class HeroRecruitDetails:
    """Only the description displayed for the selected tavern portrait."""
    level: int
    hero_class: int
    artifact_count: int

    def __post_init__(self):
        _integer(self.level, low=1, high=2**31 - 1)
        _integer(self.hero_class, high=2**31 - 1)
        _integer(self.artifact_count, high=2**31 - 1)


@dataclass(frozen=True)
class TavernPanel:
    offers: tuple[HeroRecruitChoice, ...]
    selected_offer_ref: str | None
    selected_detail: HeroRecruitDetails | None
    gold_cost: int
    recruit_status: str

    def __post_init__(self):
        _tuple(self.offers, HeroRecruitChoice, "tavern portrait cards")
        _unique([offer.ref for offer in self.offers], "tavern offer")
        _integer(self.gold_cost, high=2**31 - 1, name="displayed hero gold cost")
        if self.recruit_status not in HERO_RECRUIT_STATUSES:
            raise ValueError("Unsupported displayed hero recruitment status")
        if self.offers:
            if self.selected_offer_ref not in {offer.ref for offer in self.offers}:
                raise ValueError("Selected hero must be a displayed tavern card")
            if type(self.selected_detail) is not HeroRecruitDetails or self.recruit_status == "no_offer":
                raise ValueError("An offered hero requires its selected displayed description")
        elif self.selected_offer_ref is not None or self.selected_detail is not None or self.recruit_status == "allowed":
            raise ValueError("Empty tavern cannot contain a selected hero or enabled recruitment")


@dataclass(frozen=True)
class ArmySlot:
    ref: str
    slot: int
    creature: int | None
    count: int

    def __post_init__(self):
        _text(self.ref)
        _integer(self.slot, high=6)
        _integer(self.count, high=2**31 - 1, name="displayed stack count")
        if self.creature is None:
            if self.count != 0:
                raise ValueError("Empty army slot must have zero count")
        else:
            _integer(self.creature, high=2**31 - 1)
            if self.count == 0:
                raise ValueError("Occupied army slot requires a positive count")


OBJECT_GARRISON_ROLES = ("object_garrison", "locked_garrison", "allied_garrison", "allied_locked_garrison")
LOCKED_GARRISON_ROLES = ("locked_garrison", "allied_locked_garrison")
ALLIED_GARRISON_ROLES = ("allied_garrison", "allied_locked_garrison")
GARRISON_EVENTS = ("garrison_requested", "garrison_locked_requested")
GARRISON_OBJECT_KINDS = (33, 53, 219)


def _object_garrison_role(owner, locked):
    return ("allied_locked_garrison" if locked else "allied_garrison") if owner == "ally" else (
        "locked_garrison" if locked else "object_garrison")


@dataclass(frozen=True)
class ArmyView:
    ref: str
    role: str
    subject: str
    requires_nonempty: bool
    slots: tuple[ArmySlot, ...]

    def __post_init__(self):
        _text(self.ref)
        _text(self.subject)
        if self.role not in ("town_garrison", "garrison_hero", "visiting_hero", "hero", "joining_neutral", *OBJECT_GARRISON_ROLES):
            raise ValueError("Unsupported displayed army role")
        if type(self.requires_nonempty) is not bool or self.requires_nonempty != (self.role not in ("town_garrison", "joining_neutral", *OBJECT_GARRISON_ROLES)):
            raise ValueError("Last-stack rule must match the displayed army role")
        _tuple(self.slots, ArmySlot, "displayed army slots")
        if tuple(slot.slot for slot in self.slots) != tuple(range(7)):
            raise ValueError("Display exactly seven ordered army slots")
        _unique([self.ref, *(slot.ref for slot in self.slots)], "army/slot reference")
        if self.requires_nonempty and not any(slot.count for slot in self.slots):
            raise ValueError("A displayed hero must retain a nonempty army")


@dataclass(frozen=True)
class ArmyExchange:
    source: ArmyView
    destination: ArmyView | None

    def __post_init__(self):
        if type(self.source) is not ArmyView or self.source.role not in ("town_garrison", "garrison_hero"):
            raise ValueError("Transfer source is the native upper town army")
        if self.destination is not None:
            if type(self.destination) is not ArmyView or self.destination.role != "visiting_hero":
                raise ValueError("Transfer destination is only the actual own visiting hero")
            if self.source.subject == self.destination.subject:
                raise ValueError("Transfer armies must be distinct owned objects")
            _unique([army.ref for army in (self.source, self.destination)]
                    + [slot.ref for army in (self.source, self.destination) for slot in army.slots], "displayed army reference")

    def maximum(self, source_ref, destination_ref):
        """Exact native representability/last-stack rules; no strategic ranking."""
        if self.destination is None:
            return 0
        source = next((slot for slot in self.source.slots if slot.ref == source_ref), None)
        destination = next((slot for slot in self.destination.slots if slot.ref == destination_ref), None)
        if source is None or destination is None or source.count == 0 or destination.creature not in (None, source.creature):
            return 0
        # Both the native split UI and server sum both stacks in signed int32,
        # even if the selected transfer is small. Never offer an unsafe pair.
        if source.count + destination.count > 2**31 - 1:
            return 0
        reserve = int(self.source.requires_nonempty and sum(bool(slot.count) for slot in self.source.slots) == 1)
        return source.count - reserve

    def choices(self):
        if self.destination is None:
            return ()
        return tuple((source.ref, destination.ref, self.maximum(source.ref, destination.ref))
                     for source in self.source.slots for destination in self.destination.slots
                     if self.maximum(source.ref, destination.ref) > 0)


_SLOT_PLACES = {}  # id of a tuple of armies -> (the tuple, the first army and slot of each reference)


def army_slot(armies, ref):
    """The displayed army and slot that carry ``ref``: the first, or ``(None, None)``.

    One decision asks this some hundred times about the same two tuples of
    frozen armies, the window's and the offers', so each is indexed once.
    """
    if armies is _LAST_SLOT_PLACES[0]:
        return _LAST_SLOT_PLACES[1].get(ref, _NO_SLOT)
    if type(armies) is not tuple:
        return next(((army, slot) for army in armies for slot in army.slots if slot.ref == ref), (None, None))
    known = _SLOT_PLACES.get(id(armies))
    if known is None:
        found = {}
        for army in armies:
            for slot in army.slots:
                found.setdefault(slot.ref, (army, slot))
        if len(_SLOT_PLACES) >= 8:
            _SLOT_PLACES.clear()  # the entry holds its tuple, so an id names nothing else while it is kept
        known = _SLOT_PLACES[id(armies)] = (armies, found)
    _LAST_SLOT_PLACES[:] = known  # the tuple asked about last, which this holds, and its index
    return known[1].get(ref, _NO_SLOT)


_LAST_SLOT_PLACES = [None, None]
_NO_SLOT = (None, None)


def army_operation_maximum(armies, kind, source_ref, destination_ref):
    """Displayed slot geometry and native conservation rules, never strategy."""
    source_army, source = army_slot(armies, source_ref)
    destination_army, destination = army_slot(armies, destination_ref)
    if source is None or destination is None or source_ref == destination_ref:
        return 0
    return _operation_maximum(kind, source_army, source, destination_army, destination)


def _operation_maximum(kind, source_army, source, destination_army, destination):
    if kind == "split_stack" and source_army.role == "joining_neutral":
        return 0
    crossing = source_army.subject != destination_army.subject
    # Map garrison permissions are delivered by the active native query and
    # encoded only in its new roles. Historical hero/neutral rows are unchanged.
    if kind == "swap_stacks":
        for army, outgoing in ((source_army, source), (destination_army, destination)):
            if outgoing.count and (army.role in ALLIED_GARRISON_ROLES
                    or crossing and army.role in LOCKED_GARRISON_ROLES):
                return 0
    elif source_army.role in ALLIED_GARRISON_ROLES or crossing and source_army.role in LOCKED_GARRISON_ROLES:
        return 0
    if kind == "swap_stacks":
        if not source.count and not destination.count:
            return 0
        for army, outgoing, incoming in ((source_army, source, destination), (destination_army, destination, source)):
            if crossing and army.requires_nonempty and outgoing.count and not incoming.count and sum(bool(s.count) for s in army.slots) == 1:
                return 0
        return 1
    if kind not in ("split_stack", "merge_stacks") or not source.count or destination.creature not in (None, source.creature):
        return 0
    if source.count + destination.count > 2**31 - 1:
        return 0
    reserve = int(crossing and source_army.requires_nonempty and sum(bool(slot.count) for slot in source_army.slots) == 1)
    maximum = source.count - reserve
    if kind == "merge_stacks":
        return int(bool(destination.count) and maximum == source.count)
    return maximum


def _operation_maxima(armies, kind):
    """``(source ref, destination ref, army_operation_maximum of the pair)`` for every pair of displayed slots.

    ``army_slot`` is looked up once per reference here instead of twice per pair.
    """
    found = {}  # what army_slot returns for a reference: the first slot that carries it
    for army in armies:
        for slot in army.slots:
            found.setdefault(slot.ref, (army, slot))
    for first in armies:
        for source in first.slots:
            source_ref, origin = source.ref, found[source.ref]
            for second in armies:
                for destination in second.slots:
                    destination_ref = destination.ref
                    yield (source_ref, destination_ref, 0 if source_ref == destination_ref else
                           _operation_maximum(kind, *origin, *found[destination_ref]))


def _positive_operations(armies, kind):
    """``tuple(item for item in _operation_maxima(armies, kind) if item[2] > 0)``, in the same order, without asking
    ``_operation_maximum`` about pairs it answers 0 whatever else holds: a split or merge from an empty slot, a swap of
    two empty slots."""
    found = {}  # what army_slot returns for a reference: the first slot that carries it
    for army in armies:
        for slot in army.slots:
            found.setdefault(slot.ref, (army, slot))
    swap = kind == "swap_stacks"
    moves = kind in ("split_stack", "merge_stacks")
    result = []
    for first in armies:
        for source in first.slots:
            source_ref, origin = source.ref, found[source.ref]  # the slot _operation_maximum is asked about
            empty = not origin[1].count
            if moves and empty:
                continue
            for second in armies:
                for destination in second.slots:
                    destination_ref = destination.ref
                    if source_ref == destination_ref:
                        continue
                    target = found[destination_ref]
                    if swap and empty and not target[1].count:
                        continue
                    maximum = _operation_maximum(kind, *origin, *target)
                    if maximum > 0:
                        result.append((source_ref, destination_ref, maximum))
    return tuple(result)


_LAST_CHOICES = {}  # kind -> (the armies asked about last, their choices)


def army_operation_choices(armies, kind):
    """Every pair of displayed slots the operation can be applied to, with its maximum.

    A decision asks this several times about the same tuple of armies: which
    kinds exist, which swaps the guard excludes, which pairs are offered. The
    armies are frozen, so the same tuple has the same choices.
    """
    if type(armies) is not tuple:
        return tuple(item for item in _operation_maxima(armies, kind) if item[2] > 0)
    last = _LAST_CHOICES.get(kind)
    if last is not None and last[0] is armies:
        return last[1]
    # A new tuple of the same frozen armies has the same choices: from one view to the next most armies are the
    # very objects of the view before (``_decoded_once``). The entry holds them, so their ids name nothing else.
    key = (kind, *map(id, armies))
    known = _CHOICES_BY_ARMIES.get(key)
    if known is None or any(held is not army for held, army in zip(known[0], armies)):
        known = (armies, _positive_operations(armies, kind))
        if len(_CHOICES_BY_ARMIES) >= 64:
            _CHOICES_BY_ARMIES.clear()  # bounded memory; a miss only computes again
        _CHOICES_BY_ARMIES[key] = known
    _LAST_CHOICES[kind] = (armies, known[1])
    return known[1]


_CHOICES_BY_ARMIES = {}  # (kind, ids of the armies) -> (those armies, their choices)


def has_army_operation(armies, kind):
    return bool(army_operation_choices(armies, kind))


def _replace_window_slots(window, changes):
    armies = tuple(replace(army, slots=tuple(changes.get(slot.ref, slot) for slot in army.slots)) for army in window.armies)
    primary = (None if window.army is None else tuple(Stack(slot.slot, slot.creature, slot.count) for slot in armies[0].slots if slot.count))
    return replace(window, armies=armies, army=primary)


def _arranged_window(window, action):
    _, source = army_slot(window.armies, action.selection)
    _, destination = army_slot(window.armies, action.destination)
    if action.kind == "swap_stacks":
        changes = {source.ref: replace(source, creature=destination.creature, count=destination.count),
                   destination.ref: replace(destination, creature=source.creature, count=source.count)}
    else:
        count = action.count if action.kind == "split_stack" else source.count
        changes = {source.ref: replace(source, count=source.count-count, creature=source.creature if source.count > count else None),
                   destination.ref: replace(destination, count=destination.count+count, creature=source.creature)}
    return _replace_window_slots(window, changes)


def _same_heroes(before, after, *, army_subjects=(), garrison_subjects=()):
    """Army speed may refresh movement_max, but cannot spend movement points."""
    old, new = {hero.handle: hero for hero in before}, {hero.handle: hero for hero in after}
    if old.keys() != new.keys():
        return False
    for ref, hero in old.items():
        refreshed = new[ref]
        if ref in army_subjects:
            refreshed = replace(refreshed, movement_max=hero.movement_max)
        if ref in garrison_subjects:
            refreshed = replace(refreshed, in_garrison=hero.in_garrison)
        if refreshed != hero:
            return False
    return True


def _army_totals(armies):
    totals = {}
    for army in armies:
        for slot in army.slots:
            if slot.count:
                totals[slot.creature] = totals.get(slot.creature, 0) + slot.count
    return totals


@dataclass(frozen=True)
class UpgradeChoice:
    ref: str
    creature: int

    def __post_init__(self):
        _text(self.ref)
        _integer(self.creature, high=2**31 - 1)


@dataclass(frozen=True)
class StackPanel:
    parent_context: Context
    source: ArmySlot
    offers: tuple[UpgradeChoice, ...]
    selected_upgrade_ref: str | None
    total_cost: tuple[int, ...] | None
    affordable: bool | None
    # native-commands-v1: whether the window shows its dismiss button (CGarrisonSlot::getDismiss); absent otherwise.
    dismissable: bool | None = None

    def __post_init__(self):
        if self.dismissable is not None and type(self.dismissable) is not bool:
            raise ValueError("The dismiss button is shown or not")
        if (type(self.parent_context) is not Context or self.parent_context.kind not in ("hero", "town", "exchange")
                or self.parent_context.kind == "town" and self.parent_context.panel != "overview"):
            raise ValueError("Stack popup requires its explicitly opened parent army window")
        if type(self.source) is not ArmySlot or not self.source.count:
            raise ValueError("Stack popup requires one displayed occupied slot")
        _tuple(self.offers, UpgradeChoice, "displayed upgrade buttons")
        if len(self.offers) > 3:
            raise ValueError("Native stack window displays at most three upgrade buttons")
        _unique([item.ref for item in self.offers], "upgrade reference")
        _unique([item.creature for item in self.offers], "upgrade creature")
        if self.selected_upgrade_ref is None:
            if self.total_cost is not None or self.affordable is not None:
                raise ValueError("Upgrade cost requires an explicitly selected button")
        else:
            if self.selected_upgrade_ref not in {item.ref for item in self.offers}:
                raise ValueError("Selected upgrade must be a displayed button")
            _tuple(self.total_cost, int, "displayed total upgrade cost")
            if len(self.total_cost) != 7 or type(self.affordable) is not bool:
                raise ValueError("Upgrade confirmation requires seven resource costs and availability")
            for amount in self.total_cost:
                _integer(amount)


@dataclass(frozen=True)
class TownPanel:
    kind: str
    controls: tuple[PanelControl, ...] = ()
    buildings: tuple[BuildingChoice, ...] = ()
    building: BuildingDetails | None = None
    recruitment: RecruitmentPanel | None = None
    armies: ArmyExchange | None = None
    tavern: TavernPanel | None = None

    def __post_init__(self):
        _tuple(self.controls, PanelControl, "town controls")
        _tuple(self.buildings, BuildingChoice, "hall buildings")
        _unique([control.ref for control in self.controls], "panel control")
        _unique([choice.ref for choice in self.buildings], "building choice")
        if len(self.controls) > 32 or len(self.buildings) > 128:
            raise ValueError("Town panel exceeds display bounds")
        if self.kind == "overview":
            if self.buildings or self.building is not None:
                raise ValueError("Overview cannot expose hall or building details")
        elif self.kind == "hall":
            if self.controls or self.building is not None:
                raise ValueError("Hall exposes only its displayed choices")
        elif self.kind == "building":
            if self.controls or self.buildings or type(self.building) is not BuildingDetails:
                raise ValueError("Building panel exposes only its selected detail")
        elif self.kind == "recruitment":
            if self.controls or self.buildings or self.building is not None or type(self.recruitment) is not RecruitmentPanel:
                raise ValueError("Recruitment exposes only its selected dwelling panel")
        elif self.kind == "tavern":
            if self.controls or self.buildings or self.building is not None or type(self.tavern) is not TavernPanel:
                raise ValueError("Tavern exposes only its displayed portrait cards and selected description")
        else:
            raise ValueError("Unsupported town panel payload")
        if self.kind != "recruitment" and self.recruitment is not None:
            raise ValueError("Recruitment details require an open recruitment panel")
        if self.kind != "tavern" and self.tavern is not None:
            raise ValueError("Tavern details require an open tavern panel")
        if self.armies is not None and (self.kind != "overview" or type(self.armies) is not ArmyExchange):
            raise ValueError("Both armies are visible only in the open town overview")


@dataclass(frozen=True)
class Tile:
    position: tuple[int, int, int]
    terrain: int
    road: int
    blocked: bool
    visitable: bool

    def __post_init__(self):
        _position(self.position)
        _integer(self.terrain, high=255)
        _integer(self.road, high=255)
        if type(self.blocked) is not bool or type(self.visitable) is not bool:
            raise ValueError("Tile flags must be boolean")


@dataclass(frozen=True)
class ObjectView:
    handle: str
    position: tuple[int, int, int]
    kind: int
    subtype: int
    owner: str
    # A neutral stack's size band as its hover text names it to any player, 1 "few" to 9 "legion"
    # (CCreature::CreatureQuantityId), sent only with EXPLORER_RL_STACK_SIZE=1; None otherwise.
    quantity: int | None = None
    # A neutral stack's threat level against the seat's strongest hero, as VCMI's popup names it with its interface
    # enhancements (CGCreature::getPopupText), 1 "effortless" to 12 "impossible", sent only with
    # EXPLORER_RL_THREAT=1 while the seat has a hero; None otherwise.
    threat: int | None = None

    def __post_init__(self):
        _text(self.handle)
        _position(self.position)
        _integer(self.kind, high=2**31 - 1)
        _integer(self.subtype, high=2**31 - 1)
        if self.owner not in ("self", "opponent", "neutral"):
            raise ValueError("Object ownership must be relative")
        if self.quantity is not None:
            _integer(self.quantity, low=1, high=STACK_SIZE_BANDS)
        if self.threat is not None:
            _integer(self.threat, low=1, high=THREAT_LEVELS)


@dataclass(frozen=True)
class Hero:
    handle: str
    position: tuple[int, int, int]
    movement: int
    movement_max: int | None = None
    in_garrison: bool | None = None

    def __post_init__(self):
        _text(self.handle)
        _position(self.position)
        _integer(self.movement)
        if self.movement_max is not None:
            _integer(self.movement_max)
        if self.in_garrison is not None and type(self.in_garrison) is not bool:
            raise ValueError("Hero garrison flag must be boolean")


@dataclass(frozen=True)
class Town:
    handle: str
    position: tuple[int, int, int]

    def __post_init__(self):
        _text(self.handle)
        _position(self.position)


@dataclass(frozen=True)
class Stack:
    slot: int
    creature: int
    count: int

    def __post_init__(self):
        _integer(self.slot, high=6)
        _integer(self.creature, high=2**31 - 1)
        _integer(self.count, low=1)


def _capability_cost(cost):
    if cost is not None:
        _tuple(cost, int, "displayed resource cost")
        if len(cost) != 7:
            raise ValueError("A displayed cost has seven resources")
        for amount in cost:
            _integer(amount, high=2**31 - 1)


@dataclass(frozen=True)
class CapabilityItem:
    ref: str
    kind: str
    subject: str | None
    id: int
    slot: int | None
    amount: int | None
    locked: bool
    cost: tuple[int, ...] | None
    x: int | None
    y: int | None
    z: int | None
    spell: int | None = None
    owner: str | None = None

    def __post_init__(self):
        _text(self.ref)
        if self.kind not in ("artifact", "spell", "world_object", "world_terrain", "creature_exact", "creature_quantity", "primary_skill", "hero_stat", "town_stat", "monster_intent"):
            raise ValueError("Unknown displayed capability item")
        if self.subject is not None:
            _text(self.subject)
        _integer(self.id, high=2**31 - 1, name="static content category")
        if self.slot is not None:
            _integer(self.slot, high=2**31 - 1)
        if self.amount is not None:
            _integer(self.amount, low=-(2**31) if self.kind == "hero_stat" else 0, high=2**31 - 1)
        if self.spell is not None:
            _integer(self.spell, high=2**31 - 1)
            if self.kind != "artifact":
                raise ValueError("Only artifact instances carry a contained scroll spell")
        if self.kind == "world_object":
            if self.owner not in ("self", "opponent", "neutral"):
                raise ValueError("World objects preserve their delivered relative owner")
        elif self.owner is not None:
            raise ValueError("Only world objects carry delivered map-icon ownership")
        if type(self.locked) is not bool:
            raise ValueError("Inventory lock is an explicit boolean")
        _capability_cost(self.cost)
        if self.kind in ("world_object", "world_terrain"):
            _position((self.x, self.y, self.z))
            if self.slot is not None or self.cost is not None or self.locked:
                raise ValueError("Delivered world-view item has no inventory or purchase fields")
            if self.kind == "world_terrain" and self.amount is not None:
                raise ValueError("Revealed terrain does not reveal movement or hidden object properties")
        elif any(value is not None for value in (self.x, self.y, self.z)):
            raise ValueError("Only a delivered world-view item exposes coordinates")
        if self.kind in ("creature_exact", "creature_quantity", "primary_skill", "hero_stat", "town_stat", "monster_intent"):
            if self.amount is None or self.locked or self.cost is not None:
                raise ValueError("Inspection statistics require an explicit displayed value without inventory flags")
            if self.kind in ("creature_exact", "creature_quantity"):
                _integer(self.slot, high=6)
                _integer(self.amount, low=1, high=2**31 - 1)
            elif self.slot is not None:
                raise ValueError("Only a displayed inspected creature occupies an army slot")
            if self.kind in ("primary_skill", "town_stat", "monster_intent"):
                _integer(self.id, high=3)
            elif self.kind == "hero_stat":
                _integer(self.id, high=2)


@dataclass(frozen=True)
class CapabilityChoice:
    ref: str
    kind: str
    subject: str
    destination: str | None
    artifact: int | None
    slot: int | None
    destination_slot: int | None
    spell: int | None
    skill: int | None
    skill_level: int | None
    resource_from: int | None
    resource_to: int | None
    give: int | None
    receive: int | None
    max_count: int | None
    x: int | None
    y: int | None
    cost: tuple[int, ...] | None

    def __post_init__(self):
        _text(self.ref)
        _text(self.subject)
        if self.kind not in CAPABILITY_ACTIONS:
            raise ValueError("Unknown typed capability choice")
        if self.destination is not None:
            _text(self.destination)
        for name in ("artifact", "slot", "destination_slot", "spell", "skill", "x", "y"):
            value = getattr(self, name)
            if value is not None:
                _integer(value, high=2**31 - 1, name=name)
        _capability_cost(self.cost)
        allowed = {
            "trade_resource": {"resource_from", "resource_to", "give", "receive", "max_count"},
            "buy_artifact": {"artifact", "cost"},
            "move_artifact": {"artifact", "slot", "destination", "destination_slot"},
            "assemble_artifact": {"artifact", "slot"},
            "disassemble_artifact": {"artifact", "slot"},
            "cast_adventure_spell": {"spell", "x", "y", "cost"},
            "choose_level_up": {"skill", "skill_level"},
            "choose_spell_target": {"spell", "destination", "x", "y"},
            "cancel_spell_target": {"spell"},
            "inspect_object": {"destination", "x", "y"},
            "build_boat": {"cost", "destination"},
        }[self.kind]
        for field in fields(self):
            if field.name not in {"ref", "kind", "subject"} | allowed and getattr(self, field.name) is not None:
                raise ValueError("Capability choice contains fields unrelated to its typed action")
        required = {
            "trade_resource": allowed,
            "buy_artifact": {"artifact", "cost"},
            "move_artifact": allowed,
            "assemble_artifact": allowed,
            "disassemble_artifact": allowed,
            "cast_adventure_spell": {"spell"},
            "choose_level_up": allowed,
            "choose_spell_target": {"spell", "destination"},
            "cancel_spell_target": {"spell"},
            "inspect_object": allowed,
            "build_boat": {"cost"},
        }[self.kind]
        if any(getattr(self, name) is None for name in required):
            raise ValueError("Capability choice omits a displayed argument")
        if self.kind == "trade_resource":
            _integer(self.resource_from, high=6)
            _integer(self.resource_to, high=6)
            if self.resource_from == self.resource_to:
                raise ValueError("Trade resources must differ")
            for value in (self.give, self.receive, self.max_count):
                _integer(value, low=1, high=2**31 - 1)
        if self.kind == "choose_level_up":
            _integer(self.skill_level, low=1, high=3)
        if (self.x is None) != (self.y is None):
            raise ValueError("Spell target coordinates form one displayed pair")


@dataclass(frozen=True)
class CapabilityPanel:
    ref: str
    kind: str
    parent_context: Context
    mandatory: bool
    hero_level: int | None
    primary_skill: int | None
    items: tuple[CapabilityItem, ...]
    choices: tuple[CapabilityChoice, ...]
    inspected_subject: str | None = None

    def __post_init__(self):
        _text(self.ref)
        if self.kind not in CAPABILITY_PANELS or type(self.parent_context) is not Context:
            raise ValueError("Capability panel requires an exact kind and parent context")
        if (type(self.mandatory) is not bool or self.kind == "spell_target" and not self.mandatory
                or self.kind not in ("level_up", "spell_target") and self.mandatory):
            raise ValueError("Only delivered skill/target queries are mandatory")
        _tuple(self.items, CapabilityItem, "displayed capability items")
        _tuple(self.choices, CapabilityChoice, "displayed capability choices")
        _unique([self.ref, *(item.ref for item in self.items), *(choice.ref for choice in self.choices)], "capability reference")
        allowed = {"marketplace": {"trade_resource"}, "purchases": {"buy_artifact"},
                   "artifacts": {"move_artifact", "assemble_artifact", "disassemble_artifact"},
                   "spellbook": {"cast_adventure_spell"}, "level_up": {"choose_level_up"},
                   "spell_target": {"choose_spell_target", "cancel_spell_target"}, "world_view": set(),
                   "visions": {"inspect_object"}, "shipyard": {"build_boat"}, "shipyards": {"build_boat"}}[self.kind]
        if any(choice.kind not in allowed for choice in self.choices):
            raise ValueError("Capability choices must belong to the displayed panel")
        if self.kind == "level_up":
            _integer(self.hero_level, low=2)
            _integer(self.primary_skill, high=3)
            if self.items or (len(self.choices) != 2 if self.mandatory else len(self.choices) > 1):
                raise ValueError("Level-up query requires its one or two native secondary-skill choices")
        elif self.hero_level is not None or self.primary_skill is not None:
            raise ValueError("Only a delivered level-up exposes its level and gained primary skill")
        if self.kind in ("marketplace", "level_up", "spell_target", "shipyard", "shipyards") and self.items:
            raise ValueError("This choice panel contains no inventory")
        if any(choice.kind == "build_boat" and (choice.destination is None) != (self.kind != "shipyards")
               for choice in self.choices):
            raise ValueError("Only a hero's remote shipyards name the shipyard of each boat")
        if self.kind == "world_view" and any(item.kind not in ("world_object", "world_terrain") for item in self.items):
            raise ValueError("World view contains only delivered objects")
        if self.inspected_subject is not None:
            _text(self.inspected_subject)
            if self.kind != "visions" or self.inspected_subject not in {choice.destination for choice in self.choices}:
                raise ValueError("Inspection requires a currently displayed Visions target")
        if self.kind == "visions":
            if self.inspected_subject is None and self.items:
                raise ValueError("Visions details require explicit target inspection")
            if any(item.kind not in ("creature_exact", "creature_quantity", "primary_skill", "hero_stat", "town_stat", "monster_intent") or item.subject != self.inspected_subject for item in self.items):
                raise ValueError("Visions reveals only the inspected target's displayed details")
        elif any(item.kind in ("creature_exact", "creature_quantity", "primary_skill", "hero_stat", "town_stat", "monster_intent") for item in self.items):
            raise ValueError("Inspection details require an open Visions panel")


_MAP_CONTEXT = Context()
_OTHER_LEVEL = Context(other_level=True)


@dataclass(frozen=True)
class Window:
    context: Context
    army: tuple[Stack, ...] | None
    primary_skills: tuple[int, int, int, int] | None = None
    mana: int | None = None
    level: int | None = None
    buildings: tuple[int, ...] | None = None
    faction: int | None = None
    town_panel: TownPanel | None = None
    armies: tuple[ArmyView, ...] | None = None
    stack_panel: StackPanel | None = None
    dialog_panel: DialogPanel | None = None
    capability_controls: tuple[str, ...] | None = None
    capability_panel: CapabilityPanel | None = None

    def __post_init__(self):
        if type(self.context) is not Context or self.context.kind == "map":
            raise ValueError("Window requires an explicit non-map context")
        if self.capability_controls is not None:
            _tuple(self.capability_controls, str, "available capability windows")
            _unique(self.capability_controls, "capability control")
            allowed = {"hero": ("artifacts", "spellbook", "visions", "shipyards"), "town": ("marketplace", "purchases", "shipyard"),
                       "exchange": ("artifacts",)}.get(self.context.kind, ())
            if any(control not in allowed for control in self.capability_controls):
                raise ValueError("Capability control does not belong to this open window")
        if self.context.kind == "capability":
            panel = self.capability_panel
            if (type(panel) is not CapabilityPanel or panel.kind != self.context.panel
                    or panel.mandatory and panel.ref != self.context.selection
                    or self.capability_controls != () or self.armies != ()
                    or any(value is not None for value in (self.army, self.primary_skills,
                        self.level, self.buildings, self.faction, self.town_panel, self.stack_panel, self.dialog_panel))):
                raise ValueError("Capability window exposes only its current explicit panel")
            if panel.kind == "spellbook":
                _integer(self.mana)
            elif self.mana is not None:
                raise ValueError("Only an open spellbook refreshes hero mana")
            return
        if self.capability_panel is not None:
            raise ValueError("Capability contents require an explicitly open capability window")
        if self.armies is not None:
            _tuple(self.armies, ArmyView, "displayed eligible armies")
            _unique([army.subject for army in self.armies], "displayed army subject")
            _unique([ref for army in self.armies for ref in (army.ref, *(slot.ref for slot in army.slots))], "army/slot reference")
        if self.context.kind == "dialog":
            if (type(self.dialog_panel) is not DialogPanel or self.dialog_panel.ref != self.context.selection
                    or self.armies != () or any(value is not None for value in (
                        self.army, self.primary_skills, self.mana, self.level, self.buildings,
                        self.faction, self.town_panel, self.stack_panel))):
                raise ValueError("Dialog exposes only its delivered immutable payload")
            return
        if self.dialog_panel is not None:
            raise ValueError("Dialog payload requires the active dialog context")
        if self.context.kind in ("exchange", "stack"):
            if any(value is not None for value in (self.army, self.primary_skills, self.mana, self.level,
                                                  self.buildings, self.faction, self.town_panel)):
                raise ValueError("Army exchange/stack popup cannot expose another window's private fields")
            if self.context.kind == "exchange":
                if self.stack_panel is not None or self.armies is None or len(self.armies) != 2:
                    raise ValueError("Exchange displays exactly its two native participant armies")
                if (tuple(army.subject for army in self.armies) != (self.context.subject, self.context.selection)
                        or self.armies[0].role != "hero" or self.armies[1].role not in ("hero", "joining_neutral", *OBJECT_GARRISON_ROLES)):
                    raise ValueError("Exchange rows must bind its two ordered native participants")
            else:
                if type(self.stack_panel) is not StackPanel or self.armies != () or self.stack_panel.source.ref != self.context.selection:
                    raise ValueError("Stack popup displays only its selected stack and no parent armies")
                if (self.context.panel == "overview") != (self.stack_panel.selected_upgrade_ref is None):
                    raise ValueError("Upgrade details require explicit matching stack panel")
            return
        if self.stack_panel is not None:
            raise ValueError("Stack details require the explicit stack popup")
        overlay = self.context.kind == "town" and self.context.panel in ("hall", "building", "recruitment", "tavern")
        if overlay:
            if self.army is not None or self.faction is not None or self.armies not in (None, ()):
                raise ValueError("Town overlays cannot refresh overview armies or faction")
        else:
            _tuple(self.army, Stack, "army")
            _unique([s.slot for s in self.army], "army slot")
            if self.armies is not None:
                if not self.armies or self.army != tuple(Stack(slot.slot, slot.creature, slot.count) for slot in self.armies[0].slots if slot.count):
                    raise ValueError("Primary displayed army must equal its explicit first row")
        if self.context.kind == "hero":
            if self.buildings is not None or self.faction is not None or self.town_panel is not None:
                raise ValueError("Hero window cannot expose town fields")
            if type(self.primary_skills) is not tuple or len(self.primary_skills) != 4:
                raise ValueError("Hero window requires four primary skills")
            for value in self.primary_skills:
                _integer(value)
            _integer(self.mana)
            _integer(self.level, low=1)
            if self.armies is not None and (len(self.armies) != 1 or self.armies[0].role != "hero" or self.armies[0].subject != self.context.subject):
                raise ValueError("Hero window exposes only its subject's army")
        else:
            if any(x is not None for x in (self.primary_skills, self.mana, self.level)):
                raise ValueError("Town window cannot expose hero fields")
            if self.buildings is not None:
                raise ValueError("Town building details are deferred in this interface")
            if not overlay:
                _integer(self.faction)
                if self.armies is not None and (len(self.armies) not in (1, 2) or self.armies[0].role not in ("town_garrison", "garrison_hero")
                        or len(self.armies) == 2 and self.armies[1].role != "visiting_hero"):
                    raise ValueError("Town overview exposes its upper army and optional actual visitor")
            if self.context.panel is not None:
                if type(self.town_panel) is not TownPanel or self.town_panel.kind != self.context.panel:
                    raise ValueError("Town context requires its matching explicit panel")
                if self.context.panel == "building" and self.context.selection != self.town_panel.building.ref:
                    raise ValueError("Selected building does not match detail payload")
                if self.context.panel == "recruitment" and self.context.selection != self.town_panel.recruitment.control_ref:
                    raise ValueError("Selected dwelling does not match recruitment payload")
            elif self.town_panel is not None:
                raise ValueError("Legacy town context cannot expose deeper panels")


@dataclass(frozen=True)
class OwnArmyStack:
    """Current non-battle statistics of an owned stack, delivered without a click."""
    slot: int
    creature: int
    count: int
    name_text_id: str
    attack: int
    defense: int
    damage_min: int
    damage_max: int
    health: int
    speed: int
    shots: int
    casts: int
    morale: int
    luck: int
    shooter: bool
    flying: bool
    undead: bool

    def __post_init__(self):
        _integer(self.slot, high=6)
        _integer(self.creature)
        _integer(self.count, low=1)
        if (type(self.name_text_id) is not str
                or re.fullmatch(r"creatures\.[A-Za-z0-9_.-]+\.name\.plural", self.name_text_id) is None):
            raise ValueError("Invalid public creature name text identifier")
        for name in ("attack", "defense", "damage_min", "damage_max", "speed", "shots", "casts"):
            _integer(getattr(self, name), name=name)
        _integer(self.health, low=1, name="stack creature health")
        if self.damage_min > self.damage_max:
            raise ValueError("Owned stack damage bounds are reversed")
        for name in ("morale", "luck"):
            _integer(getattr(self, name), low=-(2**31), high=2**31-1, name=name)
        for name in ("shooter", "flying", "undead"):
            if type(getattr(self, name)) is not bool:
                raise ValueError("Owned stack capability flags must be boolean")


@dataclass(frozen=True)
class OwnArmy:
    """One owned hero or town's actual army; a garrison hero is never duplicated."""
    subject: str
    role: str
    slots: tuple[OwnArmyStack, ...]

    def __post_init__(self):
        _text(self.subject)
        if self.role not in ("hero", "town_garrison"):
            raise ValueError("Passive army information is limited to owned heroes and towns")
        _tuple(self.slots, OwnArmyStack, "passive owned army slots")
        indices = tuple(slot.slot for slot in self.slots)
        if indices != tuple(sorted(set(indices))):
            raise ValueError("Passive owned army slots must be unique and ordered")


_CHECKED_TILES = [None, None, None]  # the tile tuple checked last, the map size it was checked for, its positions
_CHECKED_OBJECTS = [None, None]  # the object tuple checked last, and the tile tuple it was checked against


@dataclass(frozen=True)
class Observation:
    size: tuple[int, int, int]
    tiles: tuple[Tile, ...]
    objects: tuple[ObjectView, ...]
    resources: tuple[int, ...]
    heroes: tuple[Hero, ...]
    towns: tuple[Town, ...]
    window: Window | None = None
    army_information: str | None = None
    own_armies: tuple[OwnArmy, ...] | None = None
    # native-commands-v1, on the map of two levels: the adventure map's level switch, True while it shows each hero's
    # other level. None where there is no switch (another interface, one level, an open window).
    level_switch: bool | None = None

    def __post_init__(self):
        _position(self.size)
        if self.level_switch is not None and (type(self.level_switch) is not bool or self.window is not None
                                              or self.size[2] != 2):
            raise ValueError("The level switch is shown on the map of two levels")
        if any(n <= 0 for n in self.size) or self.size[2] > MAX_LEVELS:
            raise ValueError("The contextual interface reads one or two map levels")
        # Most observations carry the very tile tuple of the one before. Its
        # checks passed then and depend on nothing but the tuple and the size.
        checked = self.tiles is _CHECKED_TILES[0] and self.size == _CHECKED_TILES[1]
        # So do the objects: a view that left the map as it was carries the object tuple of the one before, and its
        # checks (types, bounds, on a visible tile, unique handles) depend on nothing but it and the tiles.
        objects_checked = checked and self.objects is _CHECKED_OBJECTS[0] and self.tiles is _CHECKED_OBJECTS[1]
        width, height, levels = self.size
        for name, cls in (("tiles", Tile), ("objects", ObjectView), ("heroes", Hero), ("towns", Town)):
            if checked and name == "tiles" or objects_checked and name == "objects":
                continue
            _tuple(getattr(self, name), cls, name)
            # Every entry checked its own position: three exact integers.
            if any(x >= width or y >= height or z >= levels for x, y, z in [entry.position for entry in getattr(self, name)]):
                raise ValueError("Observed position outside public map bounds")
        if checked:
            visible = _CHECKED_TILES[2]
        else:
            _unique([t.position for t in self.tiles], "visible tile")
            visible = frozenset(t.position for t in self.tiles)
            _CHECKED_TILES[:] = self.tiles, self.size, visible
        if not objects_checked:
            if any(obj.position not in visible for obj in self.objects):
                raise ValueError("Current object must be on a currently visible tile")
            _unique([entry.handle for entry in self.objects], "objects handle")
            _CHECKED_OBJECTS[:] = self.objects, self.tiles
        for name in ("heroes", "towns"):
            _unique([entry.handle for entry in getattr(self, name)], name + " handle")
        _unique([x.handle for x in (*self.heroes, *self.towns)], "own subject handle")
        if self.army_information is None:
            if self.own_armies is not None:
                raise ValueError("Passive own armies require their explicit information version")
        else:
            if self.army_information != OWN_ARMY_INFORMATION:
                raise ValueError("Unsupported passive own army information version")
            _tuple(self.own_armies, OwnArmy, "passive own armies")
            _unique([army.subject for army in self.own_armies], "passive own army subject")
            expected = {hero.handle: "hero" for hero in self.heroes}
            expected.update({town.handle: "town_garrison" for town in self.towns})
            if {army.subject: army.role for army in self.own_armies} != expected:
                raise ValueError("Passive armies must cover exactly the currently owned heroes and towns")
        _tuple(self.resources, int, "resources")
        if len(self.resources) != 7:
            raise ValueError("Expected seven resource amounts")
        for amount in self.resources:
            _integer(amount)
        if self.window is not None:
            if type(self.window) is not Window:
                raise ValueError("Expected typed active window")
            if self.own_armies is not None:
                passive = {army.subject: army for army in self.own_armies}
                for displayed in self.window.armies or ():
                    if displayed.subject in passive:
                        actual = tuple((slot.slot, slot.creature, slot.count) for slot in passive[displayed.subject].slots)
                        visible = tuple((slot.slot, slot.creature, slot.count) for slot in displayed.slots if slot.count)
                        if actual != visible:
                            raise ValueError("Passive owned army disagrees with its displayed army")
                stack_panel = self.window.stack_panel
                if stack_panel is not None and self.window.context.subject in passive:
                    source = stack_panel.source
                    actual = next((slot for slot in passive[self.window.context.subject].slots if slot.slot == source.slot), None)
                    if actual is None or (actual.creature, actual.count) != (source.creature, source.count):
                        raise ValueError("Passive owned stack disagrees with its displayed stack")
            own = (self.towns if self.window.context.kind == "town" else
                   (*self.heroes, *self.towns) if self.window.context.kind in ("stack", "capability") else self.heroes)
            stack = self.window.stack_panel
            if (stack is not None and stack.parent_context.kind == "exchange"
                    and self.window.context.subject == stack.parent_context.selection):
                own = (*own, *(obj for obj in self.objects if obj.owner == "neutral"
                    or obj.kind in GARRISON_OBJECT_KINDS and obj.owner in ("self", "opponent")))
            if self.window.context.subject not in {entry.handle for entry in own}:
                raise ValueError("Window subject must be an accessible owned object")
            if self.window.armies is not None:
                own_heroes = {hero.handle: hero for hero in self.heroes}
                for army in self.window.armies:
                    if army.role == "town_garrison":
                        if self.window.context.kind != "town" or army.subject != self.window.context.subject:
                            raise ValueError("Town army must bind the currently open town")
                    elif army.role == "joining_neutral":
                        if (self.window.context.kind != "exchange" or army.subject != self.window.context.selection):
                            raise ValueError("Joining army must bind the delivered neutral exchange")
                    elif army.role in OBJECT_GARRISON_ROLES:
                        obj = next((obj for obj in self.objects if obj.handle == army.subject), None)
                        expected_owner = "opponent" if army.role in ALLIED_GARRISON_ROLES else "self"
                        if (self.window.context.kind != "exchange" or army.subject != self.window.context.selection
                                or obj is None or obj.kind not in GARRISON_OBJECT_KINDS or obj.owner != expected_owner):
                            raise ValueError("Object garrison row must bind its visible owned or allied exchange participant")
                    elif army.subject not in own_heroes:
                        raise ValueError("Displayed hero army must be currently owned")
                    elif own_heroes[army.subject].in_garrison is not None and army.role in ("garrison_hero", "visiting_hero") and own_heroes[army.subject].in_garrison != (army.role == "garrison_hero"):
                        raise ValueError("Army role disagrees with visible hero garrison status")
            if self.window.stack_panel is not None and self.window.stack_panel.total_cost is not None:
                if self.window.stack_panel.affordable != all(available >= cost for available, cost in zip(self.resources, self.window.stack_panel.total_cost)):
                    raise ValueError("Upgrade affordability must match displayed total cost and own resources")
            if self.window.context.panel == "recruitment":
                panel = self.window.town_panel.recruitment
                # Pinned CCreature::maxAmount starts at this native integer cap
                # and the UI limits it by shared stock. Capacity is not a term.
                maximum = min(panel.stock, 2147483645,
                              *(amount // price for amount, price in zip(self.resources, panel.unit_cost) if price))
                if panel.slider_max != maximum:
                    raise ValueError("Recruitment slider must equal displayed stock/resource affordability")
            panel = self.window.town_panel
            if panel is not None and panel.tavern is not None:
                tavern = panel.tavern
                if tavern.recruit_status == "allowed" and self.resources[6] < tavern.gold_cost:
                    raise ValueError("Allowed hero recruitment must be affordable from visible gold")
                if tavern.recruit_status == "no_gold" and self.resources[6] >= tavern.gold_cost:
                    raise ValueError("Insufficient-gold status must match visible resources")
            capability = self.window.capability_panel
            if capability is not None:
                own_subjects = {entry.handle for entry in (*self.heroes, *self.towns)}
                visible_subjects = own_subjects | {entry.handle for entry in self.objects}
                for choice in capability.choices:
                    if choice.subject not in own_subjects:
                        raise ValueError("Capability actor must be a currently owned subject")
                    if choice.destination is not None and choice.destination not in (visible_subjects if choice.kind in ("inspect_object", "build_boat") else own_subjects):
                        raise ValueError("Capability destination must bind a displayed owned recipient")
                    if choice.x is not None and (choice.x >= self.size[0] or choice.y >= self.size[1]):
                        raise ValueError("Displayed spell target is outside map bounds")
                    if choice.kind == "trade_resource" and choice.max_count != min((2**31 - 1) // choice.give, self.resources[choice.resource_from] // choice.give):
                        raise ValueError("Trade lots must match visible funds and displayed native exchange rate")
                    if choice.kind in ("buy_artifact", "build_boat") and any(price > held for price, held in zip(choice.cost, self.resources)):
                        raise ValueError("Available purchase must be affordable from visible resources")
                for item in capability.items:
                    if item.subject is not None and item.subject not in (visible_subjects if capability.kind == "visions" else own_subjects):
                        raise ValueError("Capability inventory owner must be currently owned")
                    if item.kind in ("world_object", "world_terrain") and any(p >= bound for p, bound in zip((item.x, item.y, item.z), self.size)):
                        raise ValueError("Delivered world-view position is outside map bounds")
            if panel is not None and panel.armies is not None:
                exchange = panel.armies
                source = exchange.source
                if source.role == "town_garrison":
                    if source.subject != self.window.context.subject:
                        raise ValueError("Upper town army must bind the open town")
                elif source.subject not in {hero.handle for hero in self.heroes}:
                    raise ValueError("Garrisoned hero must be in this player's owned list")
                if exchange.destination is not None and exchange.destination.subject not in {hero.handle for hero in self.heroes}:
                    raise ValueError("Visiting hero must be in this player's owned list")
                upper = tuple(Stack(slot.slot, slot.creature, slot.count) for slot in source.slots if slot.count)
                if upper != self.window.army:
                    raise ValueError("Displayed upper army snapshots disagree")

    @property
    def context(self):
        return self.window.context if self.window is not None else (
            _OTHER_LEVEL if self.level_switch else _MAP_CONTEXT)


@dataclass(frozen=True)
class Offers:
    """Public rectangular coordinate domain, never a reachable-target mask."""
    context: Context
    size: tuple[int, int, int]
    hero_refs: tuple[str, ...] = ()
    town_refs: tuple[str, ...] = ()
    panel: TownPanel | None = None
    schema: str = ACTION_SCHEMA
    armies: tuple[ArmyView, ...] | None = None
    stack_panel: StackPanel | None = None
    movable_hero_refs: tuple[str, ...] | None = None
    dialog_panel: DialogPanel | None = None
    capability_controls: tuple[str, ...] | None = None
    capability_panel: CapabilityPanel | None = None
    # native-commands-v1: whether the map's level switch is shown (a map of two levels, the map context).
    level_switch: bool | None = None

    def __post_init__(self):
        profile = profile_for(self.schema)
        if self.schema != profile.action_schema:
            raise ValueError("Offers require an action schema")
        if self.level_switch is not None and (type(self.level_switch) is not bool or not profile.capabilities
                                              or (self.level_switch and (self.context.kind != "map" or self.size[2] != 2))):
            raise ValueError("The level switch belongs to the map of two levels")
        if self.context.other_level and self.level_switch is not True:
            raise ValueError("The other level is shown only where the level switch is")
        if type(self.context) is not Context:
            raise ValueError("Offers require a typed context")
        _position(self.size)
        if any(n <= 0 for n in self.size) or self.size[2] > MAX_LEVELS:
            raise ValueError("Invalid offer map bounds")
        for refs in (self.hero_refs, self.town_refs):
            _tuple(refs, str, "subject references")
            for ref in refs:
                _text(ref)
            _unique(refs, "offered subject")
        if self.context.kind != "map" and (self.hero_refs or self.town_refs):
            raise ValueError("Window support cannot expose map subject choices")
        if profile.army_management:
            _tuple(self.armies, ArmyView, "current army support")
            _tuple(self.movable_hero_refs, str, "movable hero references")
            _unique(self.movable_hero_refs, "movable hero")
            if not set(self.movable_hero_refs) <= set(self.hero_refs):
                raise ValueError("Movable heroes must be a subset of currently owned map subjects")
            if (self.context.kind == "stack") != (type(self.stack_panel) is StackPanel):
                raise ValueError("Stack support requires its current popup")
            if self.context.kind in ("map", "stack", "dialog") and self.armies:
                raise ValueError("Map/stack support cannot refresh parent armies")
        elif any(value is not None for value in (self.armies, self.stack_panel, self.movable_hero_refs)):
            raise ValueError("Army management support requires v6")
        _validate_context(self.context, profile)
        if profile.capabilities:
            _tuple(self.capability_controls, str, "capability controls")
            if (self.context.kind == "capability") != (type(self.capability_panel) is CapabilityPanel):
                raise ValueError("Capability support requires its current explicit panel")
        elif self.capability_controls is not None or self.capability_panel is not None:
            raise ValueError("Expanded capabilities require v8")
        if self.context.kind == "dialog":
            if type(self.dialog_panel) is not DialogPanel or self.dialog_panel.ref != self.context.selection:
                raise ValueError("Dialog choices must bind the active displayed query")
        elif self.dialog_panel is not None:
            raise ValueError("Dialog support requires an active v7 dialog")
        if self.context.kind == "town" and profile.town_economy:
            if type(self.panel) is not TownPanel or self.panel.kind != self.context.panel:
                raise ValueError("Town support must bind the displayed panel")
            _validate_panel(self.panel, profile)
        elif self.panel is not None:
            raise ValueError("This interface/context has no town panel support")

    @classmethod
    def from_observation(cls, observation, *, schema=ACTION_SCHEMA):
        if cls is Offers and type(observation) is Observation:
            # The offers are a function of the frozen observation; a repeated view is the same object.
            known = _OFFERS_BUILT.get((id(observation), schema))
            if known is not None and known[0] is observation:
                return known[1]
        if type(observation) is not Observation:
            raise ValueError("Expected typed observation")
        profile = profile_for(schema)
        _validate_observation(observation, profile)
        extra = {} if not profile.army_management else {
            "armies": observation.window.armies if observation.window else (),
            "stack_panel": observation.window.stack_panel if observation.window else None,
            "movable_hero_refs": tuple(h.handle for h in observation.heroes if not h.in_garrison)
                                 if observation.context.kind == "map" else (),
        }
        if profile.dialogs:
            extra["dialog_panel"] = observation.window.dialog_panel if observation.window else None
        if profile.capabilities:
            extra["capability_controls"] = observation.window.capability_controls if observation.window else ()
            extra["capability_panel"] = observation.window.capability_panel if observation.window else None
        if observation.context.kind != "map":
            built = cls(observation.context, observation.size, panel=observation.window.town_panel, schema=schema, **extra)
        else:
            if observation.level_switch is not None:
                if not profile.capabilities:
                    raise ValueError("The level switch requires the expanded interface")
                extra["level_switch"] = True
            built = cls(observation.context, observation.size, tuple(h.handle for h in observation.heroes),
                        tuple(t.handle for t in observation.towns), schema=schema, **extra)
        if cls is Offers:
            if len(_OFFERS_BUILT) >= 2048:
                _OFFERS_BUILT.clear()  # bounded memory; a miss only builds again
            _OFFERS_BUILT[id(observation), schema] = (observation, built)  # holds the observation: its id is its own
        return built

    def permits(self, action):
        if type(action) is not Action or action.schema != self.schema:
            return False
        if action.kind == "open_capability":
            return (action.subject == self.context.subject and self.capability_controls is not None
                    and action.panel in self.capability_controls)
        if self.context.kind == "capability":
            panel = self.capability_panel
            if action.subject != self.context.subject:
                return False
            if action.kind == "close_capability":
                return not panel.mandatory
            choice = next((item for item in panel.choices if item.ref == action.selection and item.kind == action.kind), None)
            return choice is not None and (choice.kind != "trade_resource" or action.count <= choice.max_count)
        if self.context.kind == "dialog":
            return (action.kind == "choose_dialog" and action.subject == self.context.subject
                    and action.selection in {choice.ref for choice in self.dialog_panel.choices})
        if self.armies is not None:
            if action.kind in ("split_stack", "merge_stacks", "swap_stacks"):
                maximum = army_operation_maximum(self.armies, action.kind, action.selection, action.destination)
                return action.subject == self.context.subject and maximum > 0 and (action.kind != "split_stack" or action.count <= maximum)
            if action.kind == "open_stack":
                army, slot = army_slot(self.armies, action.selection)
                return (action.subject == self.context.subject and slot is not None and slot.count > 0
                        )
            if action.kind == "swap_garrison":
                return (self.context.kind == "town" and self.context.panel == "overview"
                        and action.subject == self.context.subject and any(army.role in ("garrison_hero", "visiting_hero") for army in self.armies))
            if self.context.kind == "stack":
                if action.subject != self.context.subject:
                    return False
                if action.kind == "back":
                    return True
                if self.context.panel == "overview":
                    if action.kind == "dismiss_stack":
                        return self.stack_panel.dismissable is True
                    return action.kind == "select_upgrade" and action.selection in {item.ref for item in self.stack_panel.offers}
                return (action.kind == "upgrade_stack" and self.stack_panel.affordable
                        and action.selection == self.stack_panel.selected_upgrade_ref)
        if self.panel is not None:
            if self.context.panel == "overview":
                if action.kind == "transfer_stack":
                    return (action.subject == self.context.subject and self.panel.armies is not None
                            and action.count <= self.panel.armies.maximum(action.selection, action.destination))
                return action.kind == "close" or (action.kind == "open_panel"
                    and action.subject == self.context.subject
                    and any(control.panel == action.panel and (action.panel in ("hall", "tavern") or control.ref == action.selection)
                            for control in self.panel.controls))
            if action.subject != self.context.subject:
                return False
            if action.kind == "back":
                return True
            if self.context.panel == "hall":
                return action.kind == "open_building" and action.selection in {item.ref for item in self.panel.buildings}
            if self.context.panel == "tavern":
                tavern = self.panel.tavern
                if action.kind == "select_hero":
                    return action.selection in {item.ref for item in tavern.offers}
                return (action.kind == "hire_hero" and action.selection == tavern.selected_offer_ref
                        and tavern.recruit_status == "allowed")
            if self.context.panel == "recruitment":
                recruitment = self.panel.recruitment
                if action.kind == "select_recruit":
                    return action.selection in {item.ref for item in recruitment.offers}
                return (action.kind == "recruit" and action.selection == recruitment.selected_offer_ref
                        and action.count <= recruitment.slider_max and action.destination == recruitment.destination.ref)
            return (action.kind == "construct" and action.selection == self.panel.building.ref
                    and self.panel.building.status == "allowed")
        if self.context.kind != "map":
            return action.kind == "close"
        if action.kind == "end_turn":
            return True
        if action.kind == "switch_level":
            return self.level_switch is True
        if action.kind in ("open_hero", "move_to") and action.subject in self.hero_refs:
            return action.kind == "open_hero" or ((self.movable_hero_refs is None or action.subject in self.movable_hero_refs)
                                                  and action.x < self.size[0] and action.y < self.size[1])
        return action.kind == "open_town" and action.subject in self.town_refs


@dataclass(frozen=True)
class Result:
    status: str
    accepted: bool
    position: tuple[int, int, int] | None = None
    movement: int | None = None
    destination_reached: bool | None = None

    def __post_init__(self):
        if self.status not in ("reached", "movement_limit", "no_route_known", "interrupted",
                               "interaction", "hero_unavailable", "opened", "closed", "turn_ended", "rejected", "built",
                               "selected", "recruited", "no_capacity", "transferred", "hired", "split", "merged", "swapped", "garrison_swapped", "upgraded", "dialog_answered", "capability_applied", "inspected"):
            raise ValueError("Unsupported action result")
        if type(self.accepted) is not bool:
            raise ValueError("Result requires explicit action acceptance")
        if self.status in ("rejected", "no_capacity") and self.accepted:
            raise ValueError("Rejected result cannot be accepted")
        if self.status in ("opened", "closed", "turn_ended", "reached", "movement_limit", "no_route_known", "interaction", "built", "selected", "recruited", "transferred", "hired", "split", "merged", "swapped", "garrison_swapped", "upgraded", "dialog_answered", "capability_applied", "inspected") and not self.accepted:
            raise ValueError("Completed operation must be accepted")
        if self.position is not None:
            _position(self.position)
        if self.movement is not None:
            _integer(self.movement)
        if self.destination_reached is not None and type(self.destination_reached) is not bool:
            raise ValueError("destination_reached must be boolean")


NOTICE_TEXT_IDS = frozenset({
    "core.advevent.113", "hero.core.orrin.name", "hero.core.edric.name",
    "heroes.baseline.all_opponents_defeated", "heroes.baseline.opponent_won",
    "heroes.baseline.seven_days_without_town", "heroes.baseline.opponent_lost_last_town",
    *(f"core.restypes.{index}" for index in range(7)),
    *(f"core.mineevnt.{index}" for index in range(7)),
    *(f"core.genrltxt.{index}" for index in (1, 5, 7, 8, 30, 659)),
    *(f"core.arraytxt.{index}" for index in (*range(32, 42), *range(43, 58), *range(130, 136))),
})
TOWN_NOTICE_TEXT_IDS = frozenset({"core.genrltxt.17"})
MANAGEMENT_NOTICE_TEXT_IDS = frozenset({"core.genrltxt.18", "core.genrltxt.19", "core.genrltxt.275"})
DIALOG_TEXT_IDS = frozenset(f"core.advevent.{index}" for index in (0, 71, 84, 86, 90, 91, 146, 158, 187))
# native-commands-v1 families (the engine sends them only with EXPLORER_RL_NATIVE_COMMANDS): a dwelling's recruitment
# prompt, Pandora's box, the war machine factory and the Colosseum of the Magi.
# A guarded dwelling shows a general-text template and its guards' quantity word (CGDwelling: 173 + 3 x band).
_QUANTITY_WORD_TEXT_IDS = frozenset(f"core.arraytxt.{173 + 3 * band}" for band in range(9))
NATIVE_DIALOG_TEXT_IDS = frozenset({*(f"core.advevent.{index}" for index in (14, 32, 35, 41, 47, 119, 122, 148, 149, 151, 157)),
                                    "core.genrltxt.421",
                                    *_QUANTITY_WORD_TEXT_IDS, "mapObject.core.arena.arena.onSelect",
                                    "mapObject.hota.mapobjects.colosseumOfTheMagi.colosseumOfTheMagi.onSelect"})
DIALOG_NOTICE_TEXT_IDS = frozenset({
    *(f"core.advevent.{index}" for index in (1, 72, 73, 85, 87, 115, 145, 159, 160)),
    *(f"core.genrltxt.{index}" for index in (29, 139, 140, 141, 142, 147, 148)),
    "heroes.notice.comma_space",
})
CAPABILITY_NOTICE_TEXT_IDS = frozenset({*(f"core.genrltxt.{index}" for index in (70, 123, 124, 125, 135, 221, 335, 336, 337, 580)), "heroes.notice.period", "heroes.experiment.no_artifacts_v1"})
NECROMANCY_NOTICE_TEXT_IDS = frozenset({"core.genrltxt.145", "core.genrltxt.146"})
_REWARD_NOTICE_TEXT_ID = re.compile(r"(?:spell|skill|artifact)\." + _SCOPED + r"\.name")
# A visited map object's displayed name, as a dwelling's recruitment prompt substitutes it (native-commands-v1).
_MAP_OBJECT_NAME_TEXT_ID = re.compile(r"mapObject\.[a-z][a-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]{0,63}){1,4}\.name")
# An object class's own name (ObjectClass::getNameTextID), displayed for subtypes without a name of their own.
_OBJECT_CLASS_NAME_TEXT_ID = re.compile(r"object\.[a-z][a-z0-9_]*\.[A-Za-z][A-Za-z0-9_]{0,63}\.name")
# Creature bank prompts (CRewardableObject::onHeroVisit): H3 bank, Dragon Utopia, Crypt, Shipwreck; HotA banks.
_BANK_PROMPT_TEXT_IDS = frozenset(f"core.advevent.{index}" for index in (32, 41, 47, 119, 122))
_HOTA_BANK_PROMPT_TEXT_ID = re.compile(r"mapObject\.hota\.mapobjects\.creatureBank\.[A-Za-z][A-Za-z0-9_]{0,63}\.onGuarded")
_ARTIFACT_EVENT_TEXT_ID = re.compile(r"artifact\." + _SCOPED + r"\.event")
# VCMI CCreature::getName{Singular,Plural}TextID uses the plural "creatures"
# namespace. The producer must still prove the delivered template/operation
# sequence and that the referenced creature is legitimate player information.
_CREATURE_NOTICE_TEXT_ID = re.compile(r"creatures\." + _SCOPED + r"\.name\.(?:singular|plural)")
_NOTICE_CONTENT_ID = re.compile(r"core:[A-Za-z][A-Za-z0-9_]{0,63}")
# A creature bank's guard: a static definition of the base game or a mod, such as hota.factory's creatures.
_DIALOG_CREATURE_ID = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*){0,3}:[A-Za-z][A-Za-z0-9_]{0,63}")
NOTICE_RESOURCES = ("wood", "mercury", "ore", "sulfur", "crystal", "gems", "gold")


@dataclass(frozen=True)
class NoticeToken:
    """One delivered localized operation, never an unused MetaString pool entry."""
    op: str
    text_id: str | None = None
    number: int | None = None
    owner: str | None = None

    def __post_init__(self):
        if self.op in ("append_text", "replace_text"):
            if self.number is not None or (self.text_id is None) == (self.owner is None):
                raise ValueError("Notice text operation requires exactly one text ID or relative owner")
            if self.text_id is not None:
                if (type(self.text_id) is not str or self.text_id not in NOTICE_TEXT_IDS | TOWN_NOTICE_TEXT_IDS | MANAGEMENT_NOTICE_TEXT_IDS | DIALOG_TEXT_IDS | DIALOG_NOTICE_TEXT_IDS | NECROMANCY_NOTICE_TEXT_IDS | CAPABILITY_NOTICE_TEXT_IDS | NATIVE_DIALOG_TEXT_IDS
                        and _CREATURE_NOTICE_TEXT_ID.fullmatch(self.text_id) is None
                        and _MAP_OBJECT_NAME_TEXT_ID.fullmatch(self.text_id) is None
                        and _OBJECT_CLASS_NAME_TEXT_ID.fullmatch(self.text_id) is None
                        and _HOTA_BANK_PROMPT_TEXT_ID.fullmatch(self.text_id) is None
                        and _REWARD_NOTICE_TEXT_ID.fullmatch(self.text_id) is None
                        and _ARTIFACT_EVENT_TEXT_ID.fullmatch(self.text_id) is None
                        and _HERO_NAME_TEXT_ID.fullmatch(self.text_id) is None):
                    raise ValueError("Unsupported notice text ID")
            elif self.owner not in ("self", "opponent"):
                raise ValueError("Notice player reference must be relative")
        elif self.op in ("append_number", "replace_number", "replace_positive_number"):
            if self.text_id is not None or self.owner is not None:
                raise ValueError("Notice number operation cannot carry text or owner")
            # Native REPLACE_POSITIVE_NUMBER formats signed values, including
            # zero and negative numbers; its name does not restrict the value.
            _integer(self.number, low=-(2**63), high=2**63 - 1, name="notice number")
        elif self.op == "newline":
            if any(value is not None for value in (self.text_id, self.number, self.owner)):
                raise ValueError("Notice newline has no payload")
        else:
            raise ValueError("Unsupported notice operation")


@dataclass(frozen=True)
class DialogComponent:
    """One component actually delivered by the enumerated choice window."""
    kind: str
    resource: str | None = None
    amount: int | None = None
    skill: str | None = None
    # A creature's static core definition (native-commands-v1 creature banks); absent from every other component.
    content_id: str | None = None

    def __post_init__(self):
        _integer(self.amount, low=1, high=2**31 - 1, name="displayed dialog amount")
        if self.kind == "creature":
            if (self.resource is not None or self.skill is not None or type(self.content_id) is not str
                    or _DIALOG_CREATURE_ID.fullmatch(self.content_id) is None):
                raise ValueError("A guard component shows only its static creature definition and displayed count")
            return
        if self.content_id is not None:
            raise ValueError("Only a creature component carries a content definition")
        if self.kind == "level":
            if self.resource is not None or self.skill is not None or self.amount != 1:
                raise ValueError("A level component shows one level only")
            return
        if self.kind == "resource_cost":
            if self.resource not in ("gold", "gems") or self.skill is not None:
                raise ValueError("A displayed price is gold or gems with its amount")
            return
        if self.kind == "resource":
            if self.resource != "gold" or self.skill is not None:
                raise ValueError("Supported dialog resource is displayed gold only")
        elif self.kind == "experience":
            if self.resource is not None or self.skill is not None:
                raise ValueError("Experience component carries only its displayed amount")
        elif self.kind == "primary_skill":
            if self.resource is not None or self.skill not in ("attack", "defence", "spellpower", "knowledge"):
                raise ValueError("Primary-skill choice requires its displayed skill")
        else:
            raise ValueError("Unsupported adventure-dialog component")


@dataclass(frozen=True)
class DialogChoice:
    ref: str
    kind: str
    component_index: int | None = None

    def __post_init__(self):
        _text(self.ref)
        if self.kind not in ("accept", "decline", "pursue", "let_flee", "select_component", "cancel"):
            raise ValueError("Unsupported finite dialog choice")
        if self.kind == "select_component":
            _integer(self.component_index, high=1, name="displayed component index")
        elif self.component_index is not None:
            raise ValueError("Only component choices carry a displayed component reference")


@dataclass(frozen=True)
class DialogPanel:
    """Immutable delivered query, without native query IDs or hidden outcome data."""
    ref: str
    family: str
    text: tuple[NoticeToken, ...]
    components: tuple[DialogComponent, ...]
    selection: bool
    cancel: bool
    choices: tuple[DialogChoice, ...]

    def __post_init__(self):
        _text(self.ref)
        _tuple(self.text, NoticeToken, "dialog text")
        _tuple(self.components, DialogComponent, "dialog components")
        _tuple(self.choices, DialogChoice, "dialog choices")
        _unique([self.ref, *(choice.ref for choice in self.choices)], "dialog/choice reference")
        if type(self.selection) is not bool or type(self.cancel) is not bool:
            raise ValueError("Dialog flags must be explicit booleans")
        templates = {"guarded_mine": (84, 187), "neutral_free_join": (86,), "neutral_paid_join": (90,),
                     "neutral_flee": (91,), "chest": (146,), "arena": (0,),
                     "school_magic": (71,), "school_war": (158,),
                     "dwelling_recruit": (35,), "pandora_box": (14,), "war_machine_factory": (157,),
                     "tree_of_knowledge": (148, 149, 151)}
        native = {"colosseum": "mapObject.hota.mapobjects.colosseumOfTheMagi.colosseumOfTheMagi.onSelect",
                  "arena_choice": "mapObject.core.arena.arena.onSelect", "dwelling_guarded": "core.genrltxt.421"}
        allowed = (tuple(NoticeToken("append_text", text_id=f"core.advevent.{index}") for index in templates[self.family])
                   if self.family in templates else (NoticeToken("append_text", text_id=native[self.family]),)
                   if self.family in native else ())
        if self.family == "creature_bank" and self.text and self.text[0].op == "append_text" and (
                self.text[0].text_id in _BANK_PROMPT_TEXT_IDS
                or _HOTA_BANK_PROMPT_TEXT_ID.fullmatch(self.text[0].text_id or "") is not None):
            allowed = (self.text[0],)
        if not self.text or self.text[0] not in allowed:
            raise ValueError("Dialog family requires its exact delivered template")
        component_family = self.family in ("chest", "arena", "school_magic", "school_war", "colosseum", "arena_choice")
        if self.selection != component_family or self.cancel != (self.family not in ("chest", "arena")):
            raise ValueError("Dialog flags disagree with the enumerated native family")
        if self.family == "dwelling_recruit":
            if (len(self.text) != 3 or self.components or self.text[1].op != "replace_text"
                    or self.text[1].text_id is None or _MAP_OBJECT_NAME_TEXT_ID.fullmatch(self.text[1].text_id) is None
                    or self.text[2].op != "replace_text" or self.text[2].text_id is None
                    or _CREATURE_NOTICE_TEXT_ID.fullmatch(self.text[2].text_id) is None
                    or not self.text[2].text_id.endswith(".plural")):
                raise ValueError("A recruitment prompt shows only its dwelling's name and creatures")
        elif self.family == "dwelling_guarded":
            if (len(self.text) != 4 or self.components or self.text[1].op != "replace_text"
                    or self.text[1].text_id is None or _MAP_OBJECT_NAME_TEXT_ID.fullmatch(self.text[1].text_id) is None
                    or self.text[2] not in tuple(NoticeToken("replace_text", text_id=word) for word in _QUANTITY_WORD_TEXT_IDS)
                    or self.text[3].op != "replace_text" or self.text[3].text_id is None
                    or _CREATURE_NOTICE_TEXT_ID.fullmatch(self.text[3].text_id) is None):
                raise ValueError("A guarded dwelling shows its name, its guards' quantity word and creatures only")
        elif self.family == "tree_of_knowledge":
            prices = {"core.advevent.148": (), "core.advevent.149": (DialogComponent("resource_cost", "gold", 2000),),
                      "core.advevent.151": (DialogComponent("resource_cost", "gems", 10),)}
            if (len(self.text) != 2 or self.text[1].op != "replace_text" or self.text[1].text_id is None
                    or (_MAP_OBJECT_NAME_TEXT_ID.fullmatch(self.text[1].text_id) is None
                        and _OBJECT_CLASS_NAME_TEXT_ID.fullmatch(self.text[1].text_id) is None)
                    or self.components != (DialogComponent("level", amount=1),) + prices[self.text[0].text_id]):
                raise ValueError("The Tree of Knowledge shows its name, one level and its exact price")
        elif self.family == "creature_bank":
            if (len(self.text) != 2 or self.text[1].op != "replace_text" or self.text[1].text_id is None
                    or (_MAP_OBJECT_NAME_TEXT_ID.fullmatch(self.text[1].text_id) is None
                        and _OBJECT_CLASS_NAME_TEXT_ID.fullmatch(self.text[1].text_id) is None)
                    or len(self.components) > 4 or any(item.kind != "creature" for item in self.components)):
                raise ValueError("A creature bank shows its prompt, its name and its guards only")
        elif self.family in ("neutral_free_join", "neutral_paid_join", "neutral_flee"):
            name = self.text[-1]
            if (name.op != "replace_text" or name.text_id is None or _CREATURE_NOTICE_TEXT_ID.fullmatch(name.text_id) is None):
                raise ValueError("Neutral dialog needs only its rendered creature-name replacement")
            if self.family == "neutral_paid_join":
                if (len(self.text) != 4 or any(token.op != "replace_number" or token.number < 1 for token in self.text[1:3])
                        or not name.text_id.endswith(".plural") or self.components != (
                            DialogComponent("resource", "gold", self.text[2].number),)):
                    raise ValueError("Paid join must bind its displayed count and price to the gold component")
            elif len(self.text) != 2 or self.components:
                raise ValueError("Free join/flee cannot expose an undisplayed creature count or component")
        elif len(self.text) != 1:
            raise ValueError("This dialog template has no displayed substitutions")
        if self.family == "guarded_mine" and self.components:
            raise ValueError("Guarded mine confirmation has no reward components")
        if self.family == "chest" and (len(self.components) != 2 or self.components[0].kind != "resource"
                or self.components[0].amount not in (1000, 1500, 2000) or self.components[1].kind != "experience"):
            raise ValueError("Chest exposes its actual ordered gold and native experience choices")
        if self.family in ("pandora_box", "war_machine_factory") and self.components:
            raise ValueError("This confirmation shows no components")
        skills = {"arena": ("attack", "defence", 2), "school_magic": ("spellpower", "knowledge", 1),
                  "school_war": ("attack", "defence", 1), "colosseum": ("spellpower", "knowledge", 2),
                  "arena_choice": ("attack", "defence", 2)}
        if self.family in skills:
            first, second, amount = skills[self.family]
            if self.components != (DialogComponent("primary_skill", amount=amount, skill=first),
                                   DialogComponent("primary_skill", amount=amount, skill=second)):
                raise ValueError("Skill dialog must preserve its exact ordered displayed bonuses")
        if component_family:
            expected = (("select_component", 0), ("select_component", 1)) + ((("cancel", None),) if self.cancel else ())
        else:
            expected = tuple((kind, None) for kind in (("pursue", "let_flee") if self.family == "neutral_flee" else ("accept", "decline")))
        if tuple((choice.kind, choice.component_index) for choice in self.choices) != expected:
            raise ValueError("Dialog choices must exactly match its displayed finite choice semantics")


@dataclass(frozen=True)
class NoticeComponent:
    kind: str
    resource: str | None = None
    amount: int | None = None
    owner: str | None = None
    # Static content definition shown by a delivered informational component;
    # never an instance identifier, inventory query or description/utility text.
    content_id: str | None = None
    skill: str | None = None

    def __post_init__(self):
        if self.kind == "primary_skill":
            _integer(self.amount, low=1, high=1, name="displayed primary bonus")
            if (self.skill not in ("attack", "defence", "spellpower", "knowledge") or self.amount != 1
                    or any(value is not None for value in (self.resource, self.owner, self.content_id))):
                raise ValueError("Scholar primary bonus requires its actual displayed skill and +1")
            return
        if self.skill is not None:
            raise ValueError("Only a primary-skill notice carries a primary skill")
        if self.kind in ("resource", "resource_per_day"):
            if self.resource not in NOTICE_RESOURCES or self.owner is not None or self.content_id is not None:
                raise ValueError("Resource notice component requires only a known resource and amount")
            _integer(self.amount, low=-(2**31), high=2**31 - 1, name="notice resource amount")
        elif self.kind == "flag":
            if (self.resource is not None or self.amount is not None or self.content_id is not None
                    or self.owner not in ("self", "opponent")):
                raise ValueError("Flag notice component requires only a relative player")
        elif self.kind in ("artifact", "spell_scroll"):
            if (any(value is not None for value in (self.resource, self.amount, self.owner))
                    or type(self.content_id) is not str or _NOTICE_CONTENT_ID.fullmatch(self.content_id) is None):
                raise ValueError("Trophy notice component requires only a static core content ID")
        elif self.kind == "creature":
            if (self.resource is not None or self.owner is not None or type(self.content_id) is not str
                    or _NOTICE_CONTENT_ID.fullmatch(self.content_id) is None):
                raise ValueError("Raised creature requires only its displayed static core definition and count")
            _integer(self.amount, low=1, high=2**31 - 1, name="displayed raised creature count")
        elif self.kind in ("secondary_skill", "spell"):
            if (self.resource is not None or self.owner is not None or type(self.content_id) is not str
                    or _NOTICE_CONTENT_ID.fullmatch(self.content_id) is None):
                raise ValueError("Learned skill/spell requires its displayed static core definition")
            if self.kind == "secondary_skill":
                _integer(self.amount, low=1, high=3, name="displayed skill mastery")
            elif self.amount is not None:
                raise ValueError("Learned spell has no displayed numeric amount")
        else:
            raise ValueError("Unsupported notice component")


@dataclass(frozen=True)
class Notice:
    """An informational engine notification: no reply, window operation or reward.

    ``modal`` is the native presentation mode, not authorization to fabricate a
    query acknowledgement. Ordered tokens describe only delivered operations;
    template semantics and entitlement remain the native producer's obligation.
    """
    display_mode: str
    text: tuple[NoticeToken, ...]
    components: tuple[NoticeComponent, ...]

    def __post_init__(self):
        if self.display_mode not in ("auto", "modal", "info"):
            raise ValueError("Unsupported informational notice display mode")
        _tuple(self.text, NoticeToken, "notice text")
        _tuple(self.components, NoticeComponent, "notice components")
        if len(self.text) > 512 or len(self.components) > 128:
            raise ValueError("Notice exceeds bounded token/component limits")
        if (len(self.text) > 64 or len(self.components) > 32) and not (_scholar_notice(self) or _eagle_eye_notice(self)):
            raise ValueError("Only exact delivered spell lists may use the larger notice bounds")


def _no_capacity_notice(notice):
    return (type(notice) is Notice and notice.display_mode == "modal" and not notice.components
            and notice.text == (NoticeToken("append_text", text_id="core.genrltxt.17"),))


def _garrison_notice(notice):
    if type(notice) is not Notice or notice.display_mode != "modal" or notice.components or not notice.text:
        return False
    first = notice.text[0]
    if first in (NoticeToken("append_text", text_id="core.genrltxt.19"), NoticeToken("append_text", text_id="core.genrltxt.275")):
        return len(notice.text) == 1
    return (first == NoticeToken("append_text", text_id="core.genrltxt.18") and len(notice.text) == 2
            and notice.text[1].op == "replace_number" and notice.text[1].number >= 0)


def _scholar_notice(notice):
    """Exact normalized own-hero Scholar spell-list grammar; native checks ownership."""
    text, components = notice.text, notice.components
    token = lambda index: NoticeToken("append_text", text_id=f"core.genrltxt.{index}")
    def hero(item):
        return item.op == "replace_text" and item.text_id is not None and _HERO_NAME_TEXT_ID.fullmatch(item.text_id) is not None
    if (notice.display_mode != "modal" or len(text) < 6 or text[0] != token(139) or not hero(text[1])
            or len(components) < 2 or components[0].kind != "secondary_skill" or components[0].content_id != "core:scholar"
            or any(item.kind != "spell" for item in components[1:])):
        return False
    at, used, partner, sections = 2, 1, None, 0
    for start, end in ((140, 142), (147, 148)):
        if sections:
            if at < len(text) and text[at] == token(141):
                at += 1
            else:
                return at == len(text) and used == len(components)
        if at >= len(text) or text[at] != token(start):
            if sections:
                return False
            continue
        at += 1
        stop = next((index for index in range(at, len(text)) if text[index] == token(end)), None)
        if stop is None or stop + 1 >= len(text) or not hero(text[stop + 1]):
            return False
        names = tuple(item for item in text[at:stop] if item.op == "append_text" and item.text_id is not None
                      and item.text_id.startswith("spell.core."))
        if not names or used + len(names) > len(components):
            return False
        expected = []
        for index, item in enumerate(components[used:used + len(names)]):
            if index:
                expected.append(token(141) if index == len(names) - 1 else NoticeToken("append_text", text_id="heroes.notice.comma_space"))
            expected.append(NoticeToken("append_text", text_id=f"spell.core.{item.content_id[5:]}.name"))
        if tuple(expected) != text[at:stop] or partner is not None and partner != text[stop + 1]:
            return False
        partner = text[stop + 1]
        used += len(names)
        at, sections = stop + 2, sections + 1
    return sections > 0 and at == len(text) and used == len(components)


def _dialog_notice(notice):
    if not notice.text:
        return False
    first, rest = notice.text[0], notice.text[1:]
    if first.op != "append_text":
        return False
    if first.text_id == "core.genrltxt.139":
        return _scholar_notice(notice)
    if first.text_id in ("core.advevent.87", "core.genrltxt.29"):
        return notice.display_mode == "modal" and not rest and not notice.components
    if first.text_id in {f"core.advevent.{index}" for index in (1, 72, 73, 85, 159, 160)}:
        return notice.display_mode == "auto" and not rest and not notice.components
    if first.text_id == "core.advevent.115":
        return (notice.display_mode == "auto" and not rest and len(notice.components) == 1
                and notice.components[0].kind in ("primary_skill", "secondary_skill", "spell"))
    if first.text_id == "core.advevent.145" and notice.display_mode == "auto" and len(notice.components) == 1:
        artifact = notice.components[0]
        return artifact.kind == "artifact" and rest == (NoticeToken("replace_text", text_id=f"artifact.core.{artifact.content_id[5:]}.name"),)
    return False


def _necromancy_notice(notice):
    """Exact automatic native result; it creates no action, query or reward."""
    if notice.display_mode != "auto" or len(notice.components) != 1:
        return False
    creature = notice.components[0]
    if creature.kind != "creature":
        return False
    plural = creature.amount > 1
    expected = (NoticeToken("append_text", text_id="core.genrltxt.145" if plural else "core.genrltxt.146"),)
    if plural:
        expected += (NoticeToken("replace_number", number=creature.amount),)
    expected += (NoticeToken("replace_text", text_id=f"creatures.core.{creature.content_id[5:]}.name.{'plural' if plural else 'singular'}"),)
    return notice.text == expected


def _eagle_eye_notice(notice):
    """Exact delivered spell-learning list; ownership is checked by the producer."""
    if notice.display_mode != "modal" or not notice.components or len(notice.text) < 4:
        return False
    if notice.text[0] != NoticeToken("append_text", text_id="core.genrltxt.221"):
        return False
    hero = notice.text[1]
    if hero.op != "replace_text" or hero.text_id is None or _HERO_NAME_TEXT_ID.fullmatch(hero.text_id) is None:
        return False
    if any(item.kind != "spell" for item in notice.components):
        return False
    if len({item.content_id for item in notice.components}) != len(notice.components):
        return False
    expected = list(notice.text[:2])
    for index, item in enumerate(notice.components):
        if index:
            expected.append(NoticeToken("append_text", text_id="core.genrltxt.141"
                if index == len(notice.components) - 1 else "heroes.notice.comma_space"))
        expected.append(NoticeToken("replace_text" if index == 0 else "append_text",
                                   text_id=f"spell.core.{item.content_id[5:]}.name"))
    expected.append(NoticeToken("append_text", text_id="heroes.notice.period"))
    return notice.text == tuple(expected)


def _capability_notice(notice):
    if _eagle_eye_notice(notice):
        return True
    if (notice.display_mode == "auto" and len(notice.components) == 1
            and notice.components[0].kind == "artifact"
            and notice.text == (NoticeToken("append_text",
                text_id=f"artifact.core.{notice.components[0].content_id[5:]}.event"),)):
        return True
    if (notice.display_mode == "auto" and not notice.components
            and notice.text in ((NoticeToken("append_text", text_id="core.genrltxt.580"),),
                                (NoticeToken("append_text", text_id="heroes.experiment.no_artifacts_v1"),))):
        return True
    if notice.display_mode != "modal" or notice.components:
        return False
    if notice.text in tuple((NoticeToken("append_text", text_id=f"core.genrltxt.{index}"),)
                            for index in (70, 123, 124, 125, 135, 335)):
        return True
    return (len(notice.text) == 2 and notice.text[0] in (NoticeToken("append_text", text_id="core.genrltxt.336"), NoticeToken("append_text", text_id="core.genrltxt.337"))
            and notice.text[1].op == "replace_text" and notice.text[1].text_id is not None
            and _HERO_NAME_TEXT_ID.fullmatch(notice.text[1].text_id) is not None)


def _validate_notice(notice, profile):
    if any(token.text_id in CAPABILITY_NOTICE_TEXT_IDS or token.text_id is not None
           and _ARTIFACT_EVENT_TEXT_ID.fullmatch(token.text_id) is not None for token in notice.text):
        if not profile.capabilities or not _capability_notice(notice):
            raise ValueError("Expanded notice requires its exact delivered v8 grammar")
        return
    if not profile.dialogs and (len(notice.text) > 64 or len(notice.components) > 32):
        raise ValueError("Legacy notices retain their original bounded payload limits")
    if (any(token.text_id in NECROMANCY_NOTICE_TEXT_IDS for token in notice.text)
            or any(component.kind == "creature" for component in notice.components)):
        if not profile.dialogs or not _necromancy_notice(notice):
            raise ValueError("Necromancy requires its exact automatic v7 delivered notice grammar")
        return
    additional = (any(token.text_id is not None and (token.text_id in DIALOG_NOTICE_TEXT_IDS
                   or _REWARD_NOTICE_TEXT_ID.fullmatch(token.text_id) is not None) for token in notice.text)
                  or any(component.kind in ("primary_skill", "secondary_skill", "spell") for component in notice.components))
    if additional:
        if not profile.dialogs or not _dialog_notice(notice):
            raise ValueError("New informational content requires its exact v7 delivered notice grammar")
        return
    if any(token.text_id in DIALOG_TEXT_IDS for token in notice.text):
        raise ValueError("Strategic dialog templates are not informational notices")
    if any(token.text_id in MANAGEMENT_NOTICE_TEXT_IDS for token in notice.text):
        if not profile.army_management or not _garrison_notice(notice):
            raise ValueError("Garrison UI rejection requires its exact v6 displayed template")
    additional_hero_names = tuple(token for token in notice.text
                                 if token.text_id is not None and _HERO_NAME_TEXT_ID.fullmatch(token.text_id)
                                 and token.text_id not in NOTICE_TEXT_IDS)
    if additional_hero_names and (not profile.hero_recruitment or notice.display_mode != "modal"
            or notice.components or len(notice.text) != 2
            or notice.text[0] != NoticeToken("append_text", text_id="core.genrltxt.1")
            or notice.text[1].op != "replace_text" or len(additional_hero_names) != 1
            or notice.text[1] != additional_hero_names[0]):
        raise ValueError("Recruited-hero name requires the exact v5 level-cap notice")
    if any(token.text_id in TOWN_NOTICE_TEXT_IDS for token in notice.text):
        if not profile.town_economy or not _no_capacity_notice(notice):
            raise ValueError("Town capacity notice requires its exact v3-only displayed template")


@dataclass(frozen=True)
class VisibleEvent:
    kind: str
    subject: str | None = None
    object_kind: int | None = None
    object_subtype: int | None = None
    owner: str | None = None
    side: str | None = None
    won: bool | None = None
    notice: Notice | None = None
    partner: str | None = None
    dialog: DialogPanel | None = None
    capability: CapabilityPanel | None = None

    def __post_init__(self):
        if self.kind in ("capability_requested", "level_gained"):
            _text(self.subject)
            if (type(self.capability) is not CapabilityPanel
                    or self.kind == "level_gained" and (self.capability.kind != "level_up" or self.capability.mandatory)
                    or self.kind == "capability_requested" and not (self.capability.mandatory or self.capability.kind in ("world_view", "shipyard"))
                    or any(value is not None for value in (self.object_kind, self.object_subtype, self.owner,
                        self.side, self.won, self.notice, self.partner, self.dialog))):
                raise ValueError("Capability request contains only its owned actor and exact delivered query")
            return
        if self.capability is not None:
            raise ValueError("Only a delivered capability request carries a capability query")
        if self.kind == "dialog_requested":
            _text(self.subject)
            if type(self.dialog) is not DialogPanel or any(value is not None for value in (
                    self.object_kind, self.object_subtype, self.owner, self.side, self.won, self.notice, self.partner)):
                raise ValueError("Dialog event contains only its own executing hero and immutable payload")
            return
        if self.dialog is not None:
            raise ValueError("Only a dialog-requested event carries a delivered query payload")
        if self.kind in GARRISON_EVENTS:
            _text(self.subject)
            _text(self.partner)
            if (self.subject == self.partner or self.object_kind not in GARRISON_OBJECT_KINDS
                    or self.owner not in ("self", "ally")
                    or self.object_kind == 53 and (self.owner != "self" or self.kind == "garrison_locked_requested")
                    or any(value is not None for value in (
                        self.object_subtype, self.side, self.won, self.notice))):
                raise ValueError("Garrison request binds the executing hero and visible object with native permissions")
            return
        if self.kind in ("army_exchange_requested", "army_join_requested"):
            _text(self.subject)
            _text(self.partner)
            if self.subject == self.partner or any(value is not None for value in (
                    self.object_kind, self.object_subtype, self.owner, self.side, self.won, self.notice)):
                raise ValueError("Own-hero exchange event contains only two distinct participants")
            return
        if self.partner is not None:
            raise ValueError("Only own-hero exchange carries a partner")
        if self.kind == "notice":
            if type(self.notice) is not Notice or any(value is not None for value in (
                    self.subject, self.object_kind, self.object_subtype, self.owner, self.side, self.won)):
                raise ValueError("Notice event requires only a typed notice")
            return
        if self.kind not in ("visit", "battle_start", "battle_complete", "turn_end", "hero_lost"):
            raise ValueError("Unsupported visible event")
        if self.notice is not None:
            raise ValueError("Only a notice event can carry notice content")
        if self.subject is not None:
            _text(self.subject)
        for value in (self.object_kind, self.object_subtype):
            if value is not None:
                _integer(value, high=2**31 - 1)
        if self.owner is not None and self.owner not in ("self", "opponent", "neutral"):
            raise ValueError("Event ownership must be relative")
        if self.side is not None and self.side not in ("attacker", "defender"):
            raise ValueError("Invalid battle side")
        if self.won is not None and type(self.won) is not bool:
            raise ValueError("Invalid battle result")


_PAYLOADS = {
    "view": {"observation"}, "event": {"event"}, "context": {"context", "revision", "decision_seq"},
    "context_invalidated": {"context", "revision", "reason"},
    "context_opened": {"context", "revision", "reason"},
    "decision": {"observation", "offers", "revision"}, "submitted": {"action", "decision_seq"},
    "consumed": {"consumer", "decision_seq"}, "issued": {"command_index", "decision_seq"},
    "acknowledged": {"command_index", "accepted", "decision_seq"}, "result": {"result", "decision_seq"},
    "superseded": {"decision_seq", "reason"}, "terminal": {"outcome"},
}


_PAYLOAD_NAMES = tuple(sorted(set().union(*_PAYLOADS.values())))  # every field that is some kind's payload


def _validate_context(context, profile):
    if context.other_level and not profile.capabilities:
        raise ValueError("The level switch requires the expanded interface")
    if context.kind == "capability" and not profile.capabilities:
        raise ValueError("Expanded capability windows require v8")
    if context.kind == "dialog" and not profile.dialogs:
        raise ValueError("Adventure choice dialogs require v7")
    if context.kind in ("exchange", "stack") and not profile.army_management:
        raise ValueError("Army exchange and stack popup contexts require v6")
    if profile == WINDOWS_PROFILE and (context.panel is not None or context.selection is not None):
        raise ValueError("History v2 cannot contain town panels")
    if context.panel == "tavern" and not profile.hero_recruitment:
        raise ValueError("Tavern context requires history v5")
    if profile.town_economy and context.kind == "town" and context.panel is None:
        raise ValueError("Town economy history requires an explicit town panel")


def _validate_panel(panel, profile):
    if not profile.hero_recruitment and (panel.tavern is not None or any(control.panel == "tavern" for control in panel.controls)):
        raise ValueError("Tavern payload and controls require history v5")
    expected = profile.army_transfer and panel.kind == "overview"
    if expected != (panel.armies is not None):
        raise ValueError("Explicit displayed armies belong only to v4 town overview")


_VALIDATED = {}  # (id of an observation, profile) -> the observation, for the few validated last


def _validate_observation(observation, profile):
    # An observation is frozen, and it is checked against one profile several times on its way in (decoded, given
    # its offers, put in a view and a decision frame): once is the same answer. The entry holds the observation,
    # so its id names nothing else while it is kept, and only an observation that passed is kept.
    key = (id(observation), profile)
    known = _VALIDATED.get(key)
    if known is not None and known is observation:
        return
    _check_observation(observation, profile)
    if len(_VALIDATED) >= 4096:
        _VALIDATED.clear()  # bounded memory; a miss only checks again
    _VALIDATED[key] = observation


def _check_observation(observation, profile):
    _validate_context(observation.context, profile)
    if observation.level_switch is not None and not profile.capabilities:
        raise ValueError("The level switch requires the expanded interface")
    if observation.army_information is not None and not profile.capabilities:
        raise ValueError("Passive own army information requires history v8")
    if any(profile.army_management != (hero.in_garrison is not None) for hero in observation.heroes):
        raise ValueError("Explicit garrison flags belong only to v6 owned hero rosters")
    if observation.window is not None:
        window = observation.window
        if profile.capabilities != (window.capability_controls is not None):
            raise ValueError("Capability controls are explicit only in v8 windows")
        if window.capability_panel is not None:
            if not profile.capabilities:
                raise ValueError("Capability contents require v8")
            _validate_context(window.capability_panel.parent_context, profile)
        if not profile.capabilities and any(army.role in ("joining_neutral", *OBJECT_GARRISON_ROLES) for army in (window.armies or ())):
            raise ValueError("Delivered neutral and object garrisons require v8")
        if (window.stack_panel is not None and window.context.subject not in
                {item.handle for item in (*observation.heroes, *observation.towns)}):
            if not profile.capabilities or window.stack_panel.offers:
                raise ValueError("A neutral or object garrison stack is inspection-only in v8")
        if profile.army_management != (window.armies is not None):
            raise ValueError("General displayed army rows belong only to v6 windows")
        if window.stack_panel is not None:
            if not profile.army_management:
                raise ValueError("Stack popup requires v6")
            _validate_context(window.stack_panel.parent_context, profile)
        if window.dialog_panel is not None and not profile.dialogs:
            raise ValueError("Delivered dialog payload requires v7")
    if profile == WINDOWS_PROFILE and observation.window is not None and observation.window.town_panel is not None:
        raise ValueError("History v2 cannot contain town economy data")
    if observation.window is not None and observation.window.town_panel is not None:
        _validate_panel(observation.window.town_panel, profile)


@dataclass(frozen=True)
class Frame:
    episode: str
    player: int
    seq: int
    day: int
    kind: str
    observation: Observation | None = None
    context: Context | None = None
    offers: Offers | None = None
    revision: int | None = None
    decision_seq: int | None = None
    action: Action | None = None
    consumer: str | None = None
    result: Result | None = None
    event: VisibleEvent | None = None
    reason: str | None = None
    outcome: str | None = None
    command_index: int | None = None
    accepted: bool | None = None
    # A decision's per-hero threat levels, sent only with EXPLORER_RL_HERO_THREAT=1: ``(stack, hero, level)`` for each
    # visible neutral stack and each of the seat's heroes on the map, the level VCMI's popup names with that hero
    # selected, 1 "effortless" to 12 "impossible", from their strengths at the decision. With
    # EXPLORER_RL_TOWN_THREAT=1, ``(town, hero, level)`` for each visible neutral town too, the level of a stack as
    # strong as its garrison. The guard's fights and towns rules read them (heroes.game.guard); the policy is not
    # shown them. None otherwise.
    hero_threats: tuple[tuple[str, str, int], ...] | None = None
    schema: str = SCHEMA

    def __post_init__(self):
        profile = profile_for(self.schema)
        if self.schema != profile.history_schema or self.kind not in _PAYLOADS:
            raise ValueError("Unsupported contextual history schema/kind")
        _text(self.episode, "episode")
        _integer(self.player, high=1)
        _integer(self.seq)
        _integer(self.day, low=1)
        payload = {name for name in _PAYLOAD_NAMES if getattr(self, name) is not None}
        if payload != _PAYLOADS[self.kind]:
            raise ValueError("Missing or extraneous frame payload")
        for name, cls in _TYPED_PAYLOADS:
            value = getattr(self, name)
            if value is not None and type(value) is not cls:
                raise ValueError(f"Expected typed {name}")
        for name in ("revision", "command_index"):
            if getattr(self, name) is not None:
                _integer(getattr(self, name))
        if self.decision_seq is not None:
            _integer(self.decision_seq, high=self.seq - 1)
        if self.consumer is not None and self.consumer not in ("adapter", "engine"):
            raise ValueError("Consumption layer must be explicit")
        if self.outcome is not None and self.outcome not in ("win", "loss"):
            raise ValueError("Only natural win/loss terminal messages are supported")
        if self.reason is not None:
            _text(self.reason, "boundary reason")
        if self.accepted is not None and type(self.accepted) is not bool:
            raise ValueError("Native acknowledgement requires boolean acceptance")
        if self.hero_threats is not None:
            _validate_hero_threats(self)
        if self.context is not None:
            _validate_context(self.context, profile)
        if self.observation is not None:
            _validate_observation(self.observation, profile)
        if self.action is not None and self.action.schema != profile.action_schema:
            raise ValueError("Action/history schema mismatch")
        if self.result is not None and profile == WINDOWS_PROFILE and self.result.status in ("built", "selected", "recruited", "no_capacity"):
            raise ValueError("History v2 cannot contain town economy results")
        if self.result is not None and not profile.army_transfer and self.result.status == "transferred":
            raise ValueError("Army transfer results require history v4")
        if self.result is not None and not profile.hero_recruitment and self.result.status == "hired":
            raise ValueError("Hero recruitment results require history v5")
        if not profile.army_management and (self.kind == "context_opened"
                or self.event is not None and self.event.kind == "army_exchange_requested"
                or self.result is not None and self.result.status in ("split", "merged", "swapped", "garrison_swapped", "upgraded")):
            raise ValueError("Army management records require v6")
        if self.kind == "context_opened":
            opened_contexts = (("own_hero_exchange", "exchange"),) + ((("adventure_dialog", "dialog"),) if profile.dialogs else ())
            if profile.capabilities:
                opened_contexts += (("capability_dialog", "capability"), ("neutral_join", "exchange"), ("object_garrison", "exchange"))
            if (self.reason, self.context.kind) not in opened_contexts:
                raise ValueError("Only a supported delivered query can open a context asynchronously")
        if not profile.dialogs and (self.event is not None and self.event.kind == "dialog_requested"
                                   or self.result is not None and self.result.status == "dialog_answered"):
            raise ValueError("Adventure dialog records require v7")
        if not profile.capabilities and (self.event is not None and self.event.kind in
                ("capability_requested", "level_gained", "army_join_requested", *GARRISON_EVENTS)
                or self.result is not None and self.result.status == "capability_applied"):
            raise ValueError("Expanded capability records require v8")
        if self.event is not None and self.event.notice is not None:
            _validate_notice(self.event.notice, profile)
        if self.kind == "decision" and not _offers_of(self.offers, self.observation, profile.action_schema):
            raise ValueError("Offers must preserve complete context and all coordinate support")


def _validate_hero_threats(frame):
    if frame.kind != "decision":
        raise ValueError("Per-hero threat levels come with a decision")
    levels = frame.hero_threats
    if type(levels) is not tuple or any(type(entry) is not tuple or len(entry) != 3 for entry in levels):
        raise ValueError("Per-hero threat levels must be an immutable tuple of (stack, hero, level) triples")
    for stack, hero, level in levels:
        _text(stack)
        _text(hero)
        _integer(level, low=1, high=THREAT_LEVELS, name="threat level")
    _unique([(stack, hero) for stack, hero, _ in levels], "stack and hero of a threat level")


_FRAME_BASE = frozenset(("schema", "episode", "player", "seq", "day", "kind"))
_FRAME_TEMPLATE = None  # (every field of Frame in order, with its default or None, the fields without a default)


def _new_frame(data):
    """``Frame(**data)``: the same frozen object, its fields put in its ``__dict__`` at once and in field order instead
    of one ``object.__setattr__`` each, then the same ``__post_init__``."""
    global _FRAME_TEMPLATE
    if _FRAME_TEMPLATE is None:
        every = fields(Frame)
        if any(item.default_factory is not MISSING for item in every):
            raise TypeError("Frame fields with a default factory are built by Frame itself")
        _FRAME_TEMPLATE = ({item.name: None if item.default is MISSING else item.default for item in every},
                           frozenset(item.name for item in every if item.default is MISSING))
    template, required = _FRAME_TEMPLATE
    if not required <= data.keys() or not template.keys() >= data.keys():
        try:
            return Frame(**data)  # raises what a missing or unknown field raises
        except TypeError as exc:
            raise ValueError("Incomplete contextual frame") from exc
    frame = object.__new__(Frame)
    values = dict(template)
    values.update(data)  # existing keys keep their place: the field order
    frame.__dict__.update(values)
    frame.__post_init__()
    return frame


_TYPED_PAYLOADS = (("observation", Observation), ("context", Context), ("offers", Offers),
                   ("action", Action), ("result", Result), ("event", VisibleEvent))
_OFFERS_BUILT = {}  # (id of an observation, schema) -> (the observation, the offers Offers.from_observation built)


def _offers_of(offers, observation, schema):
    """Whether ``offers`` are those of ``observation``: equal to what ``Offers.from_observation`` builds from it.

    The offers it built for the same observation are those: the very object needs no second building.
    """
    known = _OFFERS_BUILT.get((id(observation), schema))
    if known is not None and known[0] is observation and known[1] is offers:
        return True
    return offers == Offers.from_observation(observation, schema=schema)


class Forgotten:
    """What is left of a frame once what it carried was dropped: that it was there, and what it answered.

    A game of 150,000 decisions has a million frames per seat. Once a frame
    has been read, a trajectory needs its kind, its number and the decision
    it belongs to, and nothing of its observation, offers, action or result.
    """
    __slots__ = ("seq", "day", "kind", "decision_seq", "reason")
    observation = offers = action = result = event = context = None

    def __init__(self, frame):
        self.seq, self.day, self.kind = frame.seq, frame.day, frame.kind
        self.decision_seq, self.reason = frame.decision_seq, frame.reason


def without_view(frame):
    """What remains of ``frame`` once it has been read: see ``Forgotten``."""
    return frame if type(frame) is Forgotten else Forgotten(frame)


class PlayerHistory:
    """Append-only one-player stream. It does not allocate or update neural state."""

    def __init__(self, episode: str, player: int, *, schema=SCHEMA):
        _text(episode, "episode")
        _integer(player, high=1)
        self.episode, self.player = episode, player
        self.profile = profile_for(schema)
        if schema != self.profile.history_schema:
            raise ValueError("PlayerHistory requires a history schema")
        self.schema = schema
        self._frames = []
        self._forgotten = 0  # frames before this one no longer hold what they showed
        self.context = Context()
        self.revision = -1
        self.day = 1
        self.decision = None
        self.action = None
        self.consumed = False
        self.consumer = None
        self.capacity_notice = False
        self.garrison_notice = False
        self.pending_exchange = None
        self.exchange_ready = False
        self.pending_dialog = None
        self.dialog_ready = False
        self.active_dialog = None
        self.dialog_refs = set()
        self.pending_capability = None
        self.active_capability = None
        self.capability_refs = set()
        self.pending_join = False
        self.active_join = False
        self.pending_garrison = None
        self.active_garrison = None
        # The hero whose movement or dialog answer a level-up interrupted: VCMI finishes that visit only once the
        # level-up is answered, so the visited object's garrison window follows the level-up's answer.
        self.level_up_visit = None
        self.inspected_subject = None
        self.stack_origin = None
        self.context_changes = 0
        self.commands = 0
        self.accepted_commands = 0
        self.native_rejected = False
        self.pending_command = None
        self.terminal = None

    @property
    def frames(self):
        return tuple(self._frames)

    @property
    def frame_count(self):
        """len(self.frames), without copying them."""
        return len(self._frames)

    def forget(self, before):
        """Drop what the frames before ``before`` carried; see ``Forgotten``.

        The caller keeps every frame from the seat's last decision on: the
        checks of later frames look for the latest observation, and it is there.
        """
        frames = self._frames
        before = min(before, len(frames))
        for index in range(self._forgotten, before):
            frames[index] = Forgotten(frames[index])
        self._forgotten = max(self._forgotten, before)

    def emit(self, kind, day=None, **payload):
        data = {"episode": self.episode, "player": self.player, "seq": len(self._frames),
                "day": self.day if day is None else day, "kind": kind, "schema": self.schema}
        if payload.keys() <= _field_set(Frame) and not payload.keys() & data.keys():
            data.update(payload)
            frame = _new_frame(data)  # Frame(...) with these fields, as decode_frame builds one
        else:
            frame = Frame(self.episode, self.player, len(self._frames), self.day if day is None else day, kind,
                          schema=self.schema, **payload)
        self.append(frame)
        return frame

    def append(self, frame):
        if type(frame) is not Frame or (frame.episode, frame.player, frame.schema) != (self.episode, self.player, self.schema):
            raise ValueError("Cross-player/episode/schema or untyped frame")
        if frame.seq != len(self._frames) or frame.day < self.day:
            raise ValueError("Missing, repeated, reordered or decreasing-day frame")
        kind = frame.kind
        if self.terminal is not None and kind not in ("view", "event", "context_invalidated"):
            raise ValueError("Only final visible observations may follow terminal")
        if kind in ("view", "decision"):
            if frame.observation.context != self.context:
                raise ValueError("Window fields need an explicit matching context change")
            if self.context.kind == "dialog" and frame.observation.window.dialog_panel != self.active_dialog:
                raise ValueError("Dialog snapshots must preserve the exact delivered event payload")
            if self.context.kind == "capability" and self.active_capability is not None and frame.observation.window.capability_panel != self.active_capability:
                raise ValueError("Native capability query snapshots must preserve the delivered payload")
            if self.context.kind == "capability" and self.context.panel == "visions":
                inspected = frame.observation.window.capability_panel.inspected_subject
                if inspected is not None and inspected != self.inspected_subject:
                    raise ValueError("Visions details require this history's explicit target inspection")
            if self.context.kind == "exchange" and any(army.role == "joining_neutral" for army in frame.observation.window.armies) != self.active_join:
                raise ValueError("Neutral army exposure requires its recorded live joining query")
            if self.context.kind == "exchange":
                rows = tuple(army for army in frame.observation.window.armies if army.role in OBJECT_GARRISON_ROLES)
                expected = self.active_garrison
                if bool(rows) != (expected is not None) or rows and (rows[0].subject, rows[0].role) != expected[:2]:
                    raise ValueError("Object garrison exposure and permissions require its recorded live native query")
                if expected is not None and not any(obj.handle == expected[0] and obj.kind == expected[2]
                        for obj in frame.observation.objects):
                    raise ValueError("Object garrison query cannot change its visible object kind")
            if (self.context.kind == "stack" and self.context.subject not in
                    {item.handle for item in (*frame.observation.heroes, *frame.observation.towns)}
                    and not (self.active_join or self.active_garrison is not None
                             and self.context.subject == self.active_garrison[0])):
                raise ValueError("Non-hero stack inspection requires its active native joining or garrison query")
        if kind in ("view", "event") and self.decision is not None and self.action is None:
            raise ValueError("Supersede held decision before adding visible history")
        if kind == "decision":
            if self.pending_exchange is not None or self.pending_dialog is not None or self.pending_capability is not None:
                raise ValueError("Pending native query must open before another decision")
            if self.decision is not None or self.action is not None:
                raise ValueError("Prior decision/action has not completed")
            if frame.revision <= self.revision:
                raise ValueError("Decision revisions must advance locally")
            self.revision = frame.revision
            self.decision = frame
        elif kind == "submitted":
            self._match_decision(frame)
            if self.action is not None or not self.decision.offers.permits(frame.action):
                raise ValueError("Action must match current contextual support")
            self.action = frame.action
        elif kind == "consumed":
            self._match_action(frame)
            if self.consumed:
                raise ValueError("Duplicate action consumption")
            if (self.action.kind in ("construct", "transfer_stack", "hire_hero", "split_stack", "merge_stacks", "swap_stacks", "upgrade_stack", "dismiss_stack", "choose_dialog", *CAPABILITY_MUTATIONS)
                    or self.action.kind == "close" and self.context.kind == "exchange") and frame.consumer != "engine":
                raise ValueError("Construction, transfer and hero hiring require native engine consumption")
            if self.profile.army_management and self.action.kind in ("open_stack", "select_upgrade", "back") and frame.consumer != "adapter":
                raise ValueError("Stack navigation requires adapter consumption")
            if self.action.kind in ("open_capability", "close_capability", "inspect_object", "switch_level") and frame.consumer != "adapter":
                raise ValueError("Explicit capability navigation requires adapter consumption")
            self.consumed = True
            self.consumer = frame.consumer
            if self.action.kind == "inspect_object":
                self.inspected_subject = next(item.destination for item in self.decision.observation.window.capability_panel.choices
                                              if item.ref == self.action.selection)
        elif kind == "issued":
            self._match_consumed(frame)
            if self.action.kind not in ("move_to", "end_turn", "construct", "recruit", "transfer_stack", "hire_hero",
                                        "split_stack", "merge_stacks", "swap_stacks", "upgrade_stack", "dismiss_stack", "swap_garrison", "choose_dialog", *CAPABILITY_MUTATIONS) and not (
                    self.action.kind == "close" and self.decision.observation.context.kind == "exchange"):
                raise ValueError("Navigation cannot issue native game commands")
            if self.action.kind == "recruit" and (self.consumer != "engine" or self.capacity_notice):
                raise ValueError("Recruitment issuance requires native consumption without capacity rejection")
            if self.profile.army_management and (self.consumer != "engine" or self.garrison_notice):
                raise ValueError("Native issuance requires engine consumption without UI rejection")
            if self.action.kind == "choose_dialog" and (self.context != Context() or self.context_changes != 1):
                raise ValueError("Dialog must return to map before issuing its explicit native reply")
            if self.action.kind in ("cast_adventure_spell", "choose_level_up", "choose_spell_target", "cancel_spell_target") and (self.context != Context() or self.context_changes != 1):
                raise ValueError("Spell/query command requires explicit map return before native issuance")
            if self.action.kind == "build_boat" and (self.context != self._context_target() or self.context_changes != 1):
                raise ValueError("The shipyard window closes before its native command")
            if (self.pending_command is not None or frame.command_index != self.commands or self.native_rejected
                    or self.action.kind != "move_to" and self.commands != 0):
                raise ValueError("Native commands require ordered acknowledgement; rejected steps stop execution")
            self.pending_command = frame.command_index
            self.commands += 1
        elif kind == "acknowledged":
            self._match_consumed(frame)
            if self.pending_command != frame.command_index:
                raise ValueError("Native acknowledgement has no matching issued command")
            self.pending_command = None
            self.accepted_commands += int(frame.accepted)
            self.native_rejected = self.native_rejected or not frame.accepted
        elif kind == "context":
            self._match_consumed(frame)
            expected = self._context_target()
            if expected != frame.context or frame.revision <= self.revision:
                raise ValueError("Context change must match consumed navigation and advance revision")
            if self.action.kind in ("construct", "recruit", "hire_hero") and self.commands != 1:
                raise ValueError("Purchase closes its panel only after genuine native issuance")
            if self.action.kind in ("open_panel", "open_building", "back", "construct", "select_recruit", "recruit", "select_hero", "hire_hero", "open_stack", "select_upgrade", "upgrade_stack", "dismiss_stack", "close", "choose_dialog", "open_capability", "close_capability", *CAPABILITY_ACTIONS) and self.context_changes:
                raise ValueError("Town action has already emitted its context transition")
            if self.action.kind == "move_to" and (self.context_changes or self.commands):
                raise ValueError("A move returns the view to its hero's level once, before its first command")
            if self.action.kind == "open_stack":
                self.stack_origin = self.decision.observation
            self.context, self.revision = frame.context, frame.revision
            self.context_changes += 1
            self.inspected_subject = None
            if self.action.kind == "choose_dialog":
                self.active_dialog = None
            if self.action.kind in ("close_capability", "cast_adventure_spell", "choose_level_up", "choose_spell_target", "cancel_spell_target", "build_boat"):
                self.active_capability = None
            if self.action.kind == "close":
                self.active_join = False
                self.active_garrison = None
        elif kind == "context_opened":
            if frame.reason == "capability_dialog":
                if (self.decision is not None or self.action is not None or self.pending_capability is None
                        or self.pending_capability[0] != frame.context or self.context != Context()
                        or frame.revision <= self.revision):
                    raise ValueError("Capability opening requires its delivered request and completed parent action")
                self.active_capability = self.pending_capability[1]
                self.pending_capability = None
            elif frame.reason == "adventure_dialog":
                if (self.decision is not None or self.action is not None or not self.dialog_ready
                        or self.context != Context() or self.pending_dialog is None
                        or self.pending_dialog[0] != frame.context or frame.revision <= self.revision):
                    raise ValueError("Dialog context must follow its recorded request and completed parent action")
                self.active_dialog = self.pending_dialog[1]
                self.pending_dialog, self.dialog_ready = None, False
            else:
                if (self.decision is not None or self.action is not None or not self.exchange_ready
                        or self.context != Context() or self.pending_exchange != frame.context
                        or frame.revision <= self.revision):
                    raise ValueError("Exchange context must follow its recorded encounter and completed parent movement")
                self.pending_exchange, self.exchange_ready = None, False
                if (frame.reason == "neutral_join") != self.pending_join:
                    raise ValueError("Exchange type must match the delivered native query")
                if (frame.reason == "object_garrison") != (self.pending_garrison is not None):
                    raise ValueError("Garrison opening must match the delivered object query")
                self.active_join, self.pending_join = self.pending_join, False
                self.active_garrison, self.pending_garrison = self.pending_garrison, None
            self.context, self.revision = frame.context, frame.revision
        elif kind == "event" and frame.event.kind in ("capability_requested", "level_gained"):
            event = frame.event
            observed = next((item.observation for item in reversed(self._frames) if item.observation is not None), None)
            own = {hero.handle for hero in observed.heroes} if observed else set()
            panel = event.capability
            refs = {panel.ref, *(item.ref for item in panel.items), *(item.ref for item in panel.choices)}
            if event.subject not in own or refs & self.capability_refs:
                raise ValueError("Capability event requires its owned actor and fresh delivered references")
            if event.kind == "capability_requested":
                if self.pending_capability is not None or self.pending_dialog is not None or self.pending_exchange is not None or self.context != Context():
                    raise ValueError("A new native capability query cannot overlap an existing one")
                if self.action is not None and (not self.consumed or self.consumer != "engine" or self.commands < 1):
                    raise ValueError("Capability query must follow genuine native command issuance")
                if panel.kind in ("spell_target", "world_view") and (self.action is None or self.action.kind not in ("cast_adventure_spell", "choose_spell_target")):
                    raise ValueError("Spell window must follow this player's explicit cast")
                if panel.kind == "shipyard" and (self.action is None or self.action.kind not in ("move_to", "choose_dialog")
                                                 or self.action.subject != event.subject):
                    raise ValueError("A map shipyard's window follows its visit by this hero")
                if panel.parent_context != Context():
                    raise ValueError("Delivered native capability query returns to the adventure map")
                if (panel.kind == "level_up" and self.action is not None and self.action.subject == event.subject
                        and (self.action.kind in ("move_to", "choose_dialog")
                             or self.action.kind == "choose_level_up" and self.level_up_visit == event.subject)):
                    self.level_up_visit = event.subject
                self.pending_capability = (Context("capability", event.subject, panel.kind, panel.ref), panel)
            self.capability_refs.update(refs)
        elif kind == "event" and frame.event.kind == "dialog_requested":
            event = frame.event
            observed = next((item.observation for item in reversed(self._frames) if item.observation is not None), None)
            own = {hero.handle for hero in observed.heroes} if observed else set()
            refs = {event.dialog.ref, *(choice.ref for choice in event.dialog.choices)}
            if (self.action is None or self.action.kind not in ("move_to", "choose_dialog") or not self.consumed
                    or self.consumer != "engine" or self.commands < 1 or self.context != Context()
                    or self.pending_dialog is not None or self.pending_exchange is not None
                    or event.subject != self.action.subject or event.subject not in own
                    or refs & self.dialog_refs):
                raise ValueError("Dialog request must bind the current own-hero native action and fresh opaque choices")
            self.pending_dialog = (Context("dialog", event.subject, None, event.dialog.ref), event.dialog)
            self.dialog_refs.update(refs)
        elif kind == "event" and frame.event.kind in ("army_exchange_requested", "army_join_requested", *GARRISON_EVENTS):
            observed = next((item.observation for item in reversed(self._frames) if item.observation is not None), None)
            own = {hero.handle for hero in observed.heroes} if observed else set()
            joining = frame.event.kind == "army_join_requested"
            visible_neutrals = {item.handle for item in observed.objects if item.owner == "neutral"} if observed else set()
            garrison = frame.event.kind in GARRISON_EVENTS
            participants = visible_neutrals if joining else own
            if garrison:
                participants = {item.handle for item in observed.objects if item.kind == frame.event.object_kind
                                and item.owner == ("opponent" if frame.event.owner == "ally" else "self")} if observed else set()
            parents = ("move_to", "choose_dialog") if joining or garrison else ("move_to",)
            if garrison and self.level_up_visit is not None and self.level_up_visit == frame.event.subject:
                parents += ("choose_level_up",)  # the visit the level-up interrupted goes on
            if (self.action is None or self.action.kind not in parents
                    or not self.consumed or self.consumer != "engine" or self.commands < 1
                    or self.pending_exchange is not None or self.pending_dialog is not None or frame.event.subject != self.action.subject
                    or frame.event.subject not in own or frame.event.partner not in participants or self.context != Context()):
                raise ValueError("Exchange encounter must bind the current native action and its visible participants")
            self.pending_exchange = Context("exchange", frame.event.subject, None, frame.event.partner)
            self.pending_join = joining
            self.pending_garrison = ((frame.event.partner, _object_garrison_role(
                frame.event.owner, frame.event.kind == "garrison_locked_requested"), frame.event.object_kind) if garrison else None)
        elif kind == "event" and frame.event.notice is not None and _garrison_notice(frame.event.notice):
            if (self.action is None or self.action.kind != "swap_garrison" or not self.consumed
                    or self.consumer != "adapter" or self.commands or self.garrison_notice):
                raise ValueError("Garrison rejection requires one consumed adapter attempt without native issuance")
            self.garrison_notice = True
        elif kind == "event" and frame.event.notice is not None and _no_capacity_notice(frame.event.notice):
            if (self.action is None or self.action.kind != "recruit" or not self.consumed
                    or self.consumer != "adapter" or self.commands != 0 or self.capacity_notice
                    or self.context != self.decision.observation.context):
                raise ValueError("Capacity notice requires one consumed, unissued recruitment attempt")
            self.capacity_notice = True
        elif kind == "context_invalidated":
            if (self.context.kind == "map" or frame.context != Context() or frame.revision <= self.revision
                    or self.decision is not None or self.action is not None
                    or frame.reason not in ("subject_unavailable", "terminal")):
                raise ValueError("Invalidation closes an unavailable window after explicit supersession")
            self.context, self.revision = frame.context, frame.revision
        elif kind == "result":
            self._match_consumed(frame)
            if self.pending_command is not None:
                raise ValueError("Action result precedes native acknowledgement")
            self._check_result(frame.result)
            if self.pending_exchange is not None:
                allowed_parent = (("move_to", "interaction"), ("choose_dialog", "dialog_answered")) if self.pending_join or self.pending_garrison is not None else (("move_to", "interaction"),)
                if self.pending_garrison is not None and self.level_up_visit is not None:
                    allowed_parent += (("choose_level_up", "capability_applied"),)
                if (self.action.kind, frame.result.status) not in allowed_parent:
                    raise ValueError("Pending exchange requires the parent move interaction result")
                self.exchange_ready = True
            if self.pending_dialog is not None:
                expected = "interaction" if self.action.kind == "move_to" else "dialog_answered"
                if self.action.kind not in ("move_to", "choose_dialog") or frame.result.status != expected:
                    raise ValueError("Pending dialog requires its completed acknowledged parent action")
                self.dialog_ready = True
            if self.action.kind == "choose_level_up" and self.pending_capability is None:
                self.level_up_visit = None  # the interrupted visit has ended, or goes on in its garrison window
            if self.context.kind != "stack":
                self.stack_origin = None
            self._clear_action()
        elif kind == "superseded":
            self._match_decision(frame)
            self.level_up_visit = None
            self.pending_exchange, self.exchange_ready = None, False
            self.pending_dialog, self.dialog_ready = None, False
            self.pending_capability, self.pending_join = None, False
            self.pending_garrison = None
            self._clear_action()
        elif kind == "terminal":
            if self.decision is not None or self.action is not None:
                raise ValueError("Explicitly supersede outstanding decisions/actions before terminal")
            self.pending_exchange, self.exchange_ready = None, False
            self.pending_dialog, self.dialog_ready = None, False
            self.pending_capability, self.pending_join = None, False
            self.pending_garrison = None
            self.level_up_visit = None
            self.terminal = frame.outcome
        if kind in ("view", "decision") and self.context.kind == "capability" and self.context.panel == "visions":
            self.inspected_subject = frame.observation.window.capability_panel.inspected_subject
        self._frames.append(frame)
        self.day = frame.day

    def _match_decision(self, frame):
        if self.decision is None or frame.decision_seq != self.decision.seq:
            raise ValueError("Frame does not reference this player's current decision")

    def _match_action(self, frame):
        self._match_decision(frame)
        if self.action is None:
            raise ValueError("Action was not submitted")

    def _match_consumed(self, frame):
        self._match_action(frame)
        if not self.consumed:
            raise ValueError("Action was submitted but not consumed")

    def _clear_action(self):
        self.decision, self.action = None, None
        self.consumed, self.commands, self.accepted_commands, self.pending_command = False, 0, 0, None
        self.consumer, self.capacity_notice, self.garrison_notice = None, False, False
        self.context_changes = 0
        self.native_rejected = False

    def _context_target(self):
        action = self.action
        before = self.decision.observation.context
        if action.kind == "open_capability":
            return Context("capability", action.subject, action.panel)
        if action.kind == "close_capability":
            return self.decision.observation.window.capability_panel.parent_context
        if action.kind in ("cast_adventure_spell", "choose_level_up", "choose_spell_target", "cancel_spell_target"):
            return Context()
        if action.kind == "build_boat":  # CShipyardWindow closes on Build
            return self.decision.observation.window.capability_panel.parent_context
        if action.kind == "open_hero":
            return Context("hero", action.subject)
        if action.kind == "open_town":
            return Context("town", action.subject, "overview" if self.profile.town_economy else None)
        if action.kind in ("close", "choose_dialog"):
            return Context()
        if action.kind == "open_panel":
            return Context("town", action.subject, action.panel, action.selection)
        if action.kind == "open_building":
            return Context("town", action.subject, "building", action.selection)
        if action.kind == "open_stack":
            army, _ = army_slot(self.decision.observation.window.armies, action.selection)
            return Context("stack", army.subject, "overview", action.selection)
        if action.kind == "select_upgrade":
            return replace(before, panel="upgrade")
        if action.kind in ("upgrade_stack", "dismiss_stack"):
            return self.decision.observation.window.stack_panel.parent_context
        if action.kind == "back":
            if before.kind == "stack":
                return (replace(before, panel="overview") if before.panel == "upgrade"
                        else self.decision.observation.window.stack_panel.parent_context)
            return Context("town", action.subject, "hall" if before.panel == "building" else "overview")
        if action.kind in ("construct", "recruit", "hire_hero"):
            return Context("town", action.subject, "overview")
        if action.kind in ("select_recruit", "select_hero"):
            return before
        if action.kind == "switch_level":
            return replace(before, other_level=None if before.other_level else True)
        if action.kind == "move_to" and before.other_level:
            return Context()  # the adventure map follows the moving hero back to its own level
        return None

    def _check_result(self, result):
        action = self.action
        if action.kind in ("open_capability", "close_capability", *CAPABILITY_ACTIONS):
            navigation = action.kind in ("open_capability", "close_capability")
            if any(value is not None for value in (result.position, result.movement, result.destination_reached)):
                raise ValueError("Capability result cannot manufacture movement metadata")
            expected = ("opened" if action.kind == "open_capability" else "closed" if navigation
                        else "inspected" if action.kind == "inspect_object" else "capability_applied")
            if result.status != (expected if result.accepted else "rejected"):
                raise ValueError("Capability result must match its typed action")
            if navigation:
                if (not result.accepted or self.consumer != "adapter" or self.commands or self.context_changes != 1
                        or self.context != self._context_target()):
                    raise ValueError("Capability navigation requires one exact adapter context transition")
            elif action.kind == "inspect_object":
                if (not result.accepted or self.consumer != "adapter" or self.commands or self.context_changes
                        or self.context != self.decision.observation.context):
                    raise ValueError("Inspection stays in its explicit panel without mutating the native game")
            else:
                target = self._context_target()
                if (self.consumer != "engine" or self.commands != 1 or self.accepted_commands != int(result.accepted)
                        or self.native_rejected == result.accepted or self.context_changes != int(target is not None)
                        or self.context != (target or self.decision.observation.context)):
                    raise ValueError("Capability mutation requires its real native acknowledgement and exact context")
        elif action.kind == "choose_dialog":
            if (result != Result("dialog_answered", True) or self.consumer != "engine" or self.commands != 1
                    or self.accepted_commands != 1 or self.native_rejected or self.context_changes != 1
                    or self.context != Context()):
                raise ValueError("Dialog result requires exactly one accepted reply and explicit map return")
        elif action.kind in ("split_stack", "merge_stacks", "swap_stacks", "swap_garrison", "open_stack", "select_upgrade", "upgrade_stack", "dismiss_stack") or (
                action.kind == "back" and self.decision.observation.context.kind == "stack"):
            self._check_management_result(result)
        elif action.kind == "transfer_stack":
            self._check_transfer_result(result)
        elif action.kind == "move_to":
            if result.status not in ("reached", "movement_limit", "no_route_known", "interrupted",
                                     "interaction", "hero_unavailable", "rejected"):
                raise ValueError("Incorrect movement result")
            if result.status != "hero_unavailable" and (result.position is None or result.movement is None):
                raise ValueError("Movement results require observed position and points")
            if result.status == "reached" and result.destination_reached is not True:
                raise ValueError("Reached status requires observed arrival")
            if self.native_rejected and result.status not in ("interrupted", "rejected", "hero_unavailable"):
                raise ValueError("Rejected native movement requires an interruption, rejection or unavailable hero")
            if result.status == "no_route_known" and result.destination_reached is not False:
                raise ValueError("A known-route failure cannot claim arrival")
            before = next(hero for hero in self.decision.observation.heroes if hero.handle == action.subject)
            changed = ((result.position is not None and result.position != before.position)
                       or (result.movement is not None and result.movement != before.movement))
            if result.status == "no_route_known" and (self.commands != 0 or changed):
                raise ValueError("Known-route failure requires no native command or movement effect")
            if (changed or result.status == "interaction") and self.accepted_commands == 0:
                raise ValueError("Movement effects require an acknowledged accepted native command")
            if result.position is not None:
                if any(p >= n for p, n in zip(result.position, self.decision.observation.size)):
                    raise ValueError("Movement result outside public map bounds")
                level = 1 - before.position[2] if self.decision.observation.context.other_level else before.position[2]
                actual = result.position == (action.x, action.y, level)
                if result.destination_reached is not actual:
                    raise ValueError("Destination flag must reflect actual position")
            elif result.destination_reached is not None:
                raise ValueError("Cannot claim arrival without observed position")
            if self.context_changes != int(bool(self.decision.observation.context.other_level)):
                raise ValueError("A move from the other level's view returns it to the hero's level exactly once")
        else:
            if any(x is not None for x in (result.position, result.movement, result.destination_reached)):
                raise ValueError("Only movement has movement-result fields")
            expected = {"open_hero": "opened", "open_town": "opened", "close": "closed", "end_turn": "turn_ended",
                        "switch_level": "opened",
                        "open_panel": "opened", "open_building": "opened", "back": "closed", "construct": "built",
                        "select_recruit": "selected", "recruit": "recruited", "select_hero": "selected", "hire_hero": "hired"}
            if result.status not in (expected[action.kind], "rejected", *( ("no_capacity",) if action.kind == "recruit" else () )):
                raise ValueError("Incorrect contextual result")
            target = self._context_target()
            if action.kind == "close" and self.decision.observation.context.kind == "exchange":
                if (self.consumer != "engine" or self.commands != 1 or self.accepted_commands != int(result.accepted)
                        or self.context_changes != 1 or self.context != Context()):
                    raise ValueError("Closing an exchange requires one native query reply and explicit map return")
            if action.kind == "end_turn" and result.accepted and (self.commands != 1 or self.accepted_commands != 1):
                raise ValueError("Successful turn ending requires exactly one accepted native command")
            if action.kind == "end_turn" and not result.accepted and self.accepted_commands != 0:
                raise ValueError("Accepted native turn ending cannot be reported as rejected")
            if action.kind == "recruit" and result.status == "no_capacity":
                observed = next((frame.observation for frame in reversed(self._frames)
                                 if frame.observation is not None), self.decision.observation)
                if (self.consumer != "adapter" or self.commands != 0 or self.accepted_commands != 0
                        or not self.capacity_notice or self.context_changes != 0
                        or self.context != self.decision.observation.context
                        or observed.resources != self.decision.observation.resources
                        or observed.window != self.decision.observation.window):
                    raise ValueError("No-capacity result requires its visible UI rejection without native issuance")
            elif action.kind in ("construct", "recruit", "hire_hero"):
                if (self.commands != 1 or self.accepted_commands != int(result.accepted)
                        or self.context != target or self.capacity_notice):
                    raise ValueError("Purchase requires one native acknowledgement and explicit overview return")
            if action.kind == "hire_hero":
                self._check_hire_effect(result)
            if action.kind in ("select_recruit", "select_hero"):
                observed = next((frame.observation for frame in reversed(self._frames)
                                 if frame.observation is not None), self.decision.observation)
                if self.consumer != "adapter" or observed.context != self.context:
                    raise ValueError("Card selection requires adapter consumption in the same panel")
                panel = observed.window.town_panel
                selected = panel.tavern if action.kind == "select_hero" else panel.recruitment
                if result.accepted and selected.selected_offer_ref != action.selection:
                    raise ValueError("Selection result must match the visible selected card")
                if action.kind == "select_hero" and result.accepted:
                    before = self.decision.observation
                    old = before.window.town_panel.tavern
                    if (observed.resources != before.resources or observed.heroes != before.heroes
                            or observed.towns != before.towns or selected.offers != old.offers
                            or selected.gold_cost != old.gold_cost or selected.recruit_status != old.recruit_status):
                        raise ValueError("Selecting a tavern card cannot change game state or unselected cards")
                if not result.accepted and (self.context_changes != 0 or self.revision != self.decision.revision
                                            or observed.window != self.decision.observation.window):
                    raise ValueError("Rejected selection cannot change the displayed card or context revision")
            if result.accepted and action.kind != "end_turn" and self.context != target:
                raise ValueError("Navigation result requires matching explicit context change")
            if action.kind == "switch_level" and (not result.accepted or self.consumer != "adapter" or self.commands
                                                  or self.context_changes != 1):
                raise ValueError("The level switch is one adapter view change without a native command")
            if result.accepted and action.kind in ("open_panel", "open_building", "back", "construct", "select_recruit", "recruit", "select_hero", "hire_hero") and self.context_changes != 1:
                raise ValueError("Successful town operation requires its explicit context revision")
            if not result.accepted and action.kind not in ("construct", "recruit", "hire_hero") and self.context != self.decision.observation.context:
                raise ValueError("Rejected navigation cannot have changed context")

    def _check_management_result(self, result):
        action, before = self.action, self.decision.observation
        observed = next((item.observation for item in reversed(self._frames) if item.observation is not None), before)
        expected_status = {"split_stack": "split", "merge_stacks": "merged", "swap_stacks": "swapped",
                           "swap_garrison": "garrison_swapped", "open_stack": "opened",
                           "select_upgrade": "selected", "upgrade_stack": "upgraded", "dismiss_stack": "dismissed",
                           "back": "closed"}[action.kind]
        if result.status not in (expected_status, "rejected") or any(value is not None for value in (
                result.position, result.movement, result.destination_reached)):
            raise ValueError("Army operation has an incompatible result")
        if action.kind in ("split_stack", "merge_stacks", "swap_stacks", "swap_garrison"):
            if (self.context_changes or self.revision != self.decision.revision or self.context != before.context
                    or observed.context != before.context or observed.resources != before.resources
                    or observed.towns != before.towns):
                raise ValueError("Army arrangement preserves its current window, revision, towns and resources")
            if action.kind == "swap_garrison" and self.consumer == "adapter":
                if result.accepted or self.commands or not self.garrison_notice or observed != before:
                    raise ValueError("Blocked garrison swap needs its exact UI notice and no state effect")
                return
            if self.consumer != "engine" or self.commands != 1 or self.accepted_commands != int(result.accepted):
                raise ValueError("Army operation requires one matching native acknowledgement")
            if not result.accepted:
                if observed.window != before.window or observed.heroes != before.heroes:
                    raise ValueError("Rejected army operation cannot mutate displayed armies")
                return
            if action.kind == "swap_garrison":
                if replace(observed.window, armies=before.window.armies, army=before.window.army) != before.window:
                    raise ValueError("Garrison swap cannot change unrelated town window details")
                if _army_totals(observed.window.armies) != _army_totals(before.window.armies):
                    raise ValueError("Native garrison swap must conserve every displayed creature")
                participants = {army.subject for army in before.window.armies if army.role != "town_garrison"}
                if not _same_heroes(before.heroes, observed.heroes, army_subjects=participants, garrison_subjects=participants):
                    raise ValueError("Garrison swap can change only the owned heroes' displayed garrison flags")
                old_upper, old_visitor = before.window.armies[0], next((army for army in before.window.armies if army.role == "visiting_hero"), None)
                new_upper, new_visitor = observed.window.armies[0], next((army for army in observed.window.armies if army.role == "visiting_hero"), None)
                if old_visitor is not None:
                    if new_upper.role != "garrison_hero" or new_upper.subject != old_visitor.subject:
                        raise ValueError("Visitor must become the displayed garrison hero")
                    if old_upper.role == "garrison_hero":
                        if (new_visitor is None or new_visitor.subject != old_upper.subject
                                or replace(new_visitor, role=old_upper.role) != old_upper
                                or replace(new_upper, role=old_visitor.role) != old_visitor):
                            raise ValueError("Occupied garrison swap must exchange the two hero roles without changing their armies")
                    elif new_visitor is not None:
                        raise ValueError("Entering an empty garrison leaves no visitor")
                elif (new_upper.role != "town_garrison" or any(slot.count for slot in new_upper.slots)
                      or new_visitor is None or new_visitor.subject != old_upper.subject
                      or replace(new_visitor, role=old_upper.role) != old_upper):
                    raise ValueError("Leaving the garrison must reveal the same visiting hero")
                return
            expected = _arranged_window(before.window, action)
            participants = {army_slot(before.window.armies, ref)[0].subject for ref in (action.selection, action.destination)}
            if observed.window != expected or not _same_heroes(before.heroes, observed.heroes, army_subjects=participants):
                raise ValueError("Army acknowledgement must match the exact displayed slot effect")
            return
        if action.kind == "dismiss_stack":
            if (self.consumer != "engine" or self.commands != 1 or self.accepted_commands != int(result.accepted)
                    or self.context_changes != 1 or self.context != before.window.stack_panel.parent_context
                    or self.stack_origin is None):
                raise ValueError("Dismissal requires one native command and explicit return to its frozen parent")
            source = before.window.stack_panel.source
            expected_window = self.stack_origin.window
            if result.accepted:
                expected_window = _replace_window_slots(expected_window, {source.ref: replace(source, creature=None, count=0)})
            if (observed.window != expected_window or observed.resources != before.resources
                    or not _same_heroes(before.heroes, observed.heroes,
                                        army_subjects=(before.context.subject,) if result.accepted else ())
                    or observed.towns != before.towns):
                raise ValueError("Dismissal receipt must empty exactly the shown stack and change nothing else")
            return
        if action.kind == "upgrade_stack":
            if (self.consumer != "engine" or self.commands != 1 or self.accepted_commands != int(result.accepted)
                    or self.context_changes != 1 or self.context != before.window.stack_panel.parent_context
                    or self.stack_origin is None):
                raise ValueError("Upgrade requires one native command and explicit return to its frozen parent")
            panel = before.window.stack_panel
            target = next(item.creature for item in panel.offers if item.ref == action.selection)
            expected_window = self.stack_origin.window
            if result.accepted:
                expected_window = _replace_window_slots(expected_window, {panel.source.ref: replace(panel.source, creature=target)})
            resources = tuple(amount - (cost if result.accepted else 0) for amount, cost in zip(before.resources, panel.total_cost))
            if (observed.window != expected_window or observed.resources != resources
                    or not _same_heroes(before.heroes, observed.heroes,
                                        army_subjects=(before.context.subject,) if result.accepted else ())
                    or observed.towns != before.towns):
                raise ValueError("Upgrade receipt must bind the selected whole stack and exact displayed cost")
            return
        if (self.consumer != "adapter" or self.commands or self.accepted_commands
                or observed.resources != before.resources or observed.heroes != before.heroes or observed.towns != before.towns):
            raise ValueError("Stack navigation cannot issue commands or change game state")
        if not result.accepted:
            if self.context_changes or observed.window != before.window or self.context != before.context:
                raise ValueError("Rejected stack navigation must preserve the current popup")
            return
        if self.context_changes != 1 or observed.context != self._context_target() or self.context != observed.context:
            raise ValueError("Stack navigation requires its exact explicit context transition")
        if action.kind == "open_stack":
            _, source = army_slot(before.window.armies, action.selection)
            panel = observed.window.stack_panel
            if panel.parent_context != before.context or panel.source != source:
                raise ValueError("Stack popup must bind the previously displayed selected slot and parent")
        elif action.kind == "select_upgrade":
            old, new = before.window.stack_panel, observed.window.stack_panel
            if (replace(new, selected_upgrade_ref=None, total_cost=None, affordable=None) != old
                    or new.selected_upgrade_ref != action.selection):
                raise ValueError("Upgrade confirmation must bind only the selected displayed button")
        elif before.context.panel == "upgrade":
            expected = replace(before.window, context=replace(before.context, panel="overview"),
                               stack_panel=replace(before.window.stack_panel, selected_upgrade_ref=None, total_cost=None, affordable=None))
            if observed.window != expected:
                raise ValueError("Cancelling upgrade returns the unchanged stack overview")
        elif self.stack_origin is None or observed.window != self.stack_origin.window:
            raise ValueError("Closing stack popup returns its unchanged frozen parent")

    def _check_hire_effect(self, result):
        before = self.decision.observation
        observed = next((frame.observation for frame in reversed(self._frames)
                         if frame.observation is not None), before)
        tavern = before.window.town_panel.tavern
        expected_resources = list(before.resources)
        if result.accepted:
            expected_resources[6] -= tavern.gold_cost
        prior = {hero.handle: hero for hero in before.heroes}
        current = {hero.handle: hero for hero in observed.heroes}
        if (observed.resources != tuple(expected_resources) or observed.towns != before.towns
                or any(current.get(ref) != hero for ref, hero in prior.items())
                or len(current) != len(prior) + int(result.accepted)):
            raise ValueError("Hero recruitment must match exact gold cost and one newly owned hero")
        # The selected native hero definition and visiting placement are proved
        # by native receipts/replay; opaque handles do not encode that identity.

    def _check_transfer_result(self, result):
        if result.status not in ("transferred", "rejected") or any(value is not None for value in (
                result.position, result.movement, result.destination_reached)):
            raise ValueError("Transfer result cannot claim movement or another operation")
        before = self.decision.observation
        observed = next((frame.observation for frame in reversed(self._frames)
                         if frame.observation is not None), before)
        if (self.consumer != "engine" or self.commands != 1 or self.accepted_commands != int(result.accepted)
                or self.context_changes != 0 or self.revision != self.decision.revision
                or observed.context != before.context or self.context != before.context
                or observed.resources != before.resources):
            raise ValueError("Transfer requires one acknowledgement, unchanged overview and unchanged resources")
        expected = before.window
        if result.accepted:
            action = self.action
            exchange = expected.town_panel.armies
            if exchange.maximum(action.selection, action.destination) < action.count:
                raise ValueError("Transfer quantity exceeds the displayed exact native support")
            source = next(slot for slot in exchange.source.slots if slot.ref == action.selection)
            def changed(slot, *, receiving):
                count = slot.count + action.count if receiving else slot.count - action.count
                return replace(slot, count=count, creature=source.creature if count else None)
            upper = replace(exchange.source, slots=tuple(changed(slot, receiving=False) if slot.ref == action.selection
                                                        else slot for slot in exchange.source.slots))
            lower = replace(exchange.destination, slots=tuple(changed(slot, receiving=True) if slot.ref == action.destination
                                                             else slot for slot in exchange.destination.slots))
            panel = replace(expected.town_panel, armies=ArmyExchange(upper, lower))
            expected = replace(expected, town_panel=panel,
                               army=tuple(Stack(slot.slot, slot.creature, slot.count) for slot in upper.slots if slot.count))
        if observed.window != expected:
            raise ValueError("Transfer acknowledgement must match the exact displayed two-army effect")

def _record(raw, cls):
    if type(raw) is not dict or not _field_set(cls).issuperset(raw):
        raise ValueError(f"Unknown fields in {cls.__name__}")
    return dict(raw)


def _array(raw):
    if type(raw) is not list:
        raise ValueError("Expected JSON array")
    return tuple(raw)


def _decode_simple(raw, cls, tuple_fields=()):
    data = _record(raw, cls)
    for name in tuple_fields:
        if data.get(name) is not None:
            data[name] = _array(data[name])
    try:
        return cls(**data)
    except TypeError as exc:
        raise ValueError(f"Missing or invalid {cls.__name__} fields") from exc


def _decode_context(raw, profile):
    data = _record(raw, Context)
    if profile == WINDOWS_PROFILE or data.get("kind", "map") not in ("town", "stack", "exchange", "dialog", "capability"):
        if {"panel", "selection"} & data.keys():
            raise ValueError("Panel fields are absent from this context/schema")
    elif not {"panel", "selection"} <= data.keys():
        raise ValueError("Town v3 context requires explicit panel and selection")
    if "other_level" in data and data["other_level"] is not True:
        raise ValueError("The other level is written only when shown")
    context = _decode_simple(data, Context)
    _validate_context(context, profile)
    return context


def _exact_record(raw, cls):
    data = _record(raw, cls)
    if set(data) != _field_set(cls):
        raise ValueError(f"Incomplete {cls.__name__} wire payload")
    return data


def decode_town_panel(raw, *, schema=TOWN_SCHEMA):
    profile = profile_for(schema)
    if schema != profile.history_schema or not profile.town_economy:
        raise ValueError("Town panel requires its explicit history schema")
    data = _record(raw, TownPanel)
    expected = {"kind", "controls", "buildings", "building"}
    if data.get("kind") == "recruitment":
        expected.add("recruitment")
    if profile.army_transfer and data.get("kind") == "overview":
        expected.add("armies")
    if profile.hero_recruitment and data.get("kind") == "tavern":
        expected.add("tavern")
    if set(data) != expected:
        raise ValueError("Town panel payload must match its exact displayed panel")
    data["controls"] = tuple(_decode_simple(item, PanelControl) for item in _array(data["controls"]))
    data["buildings"] = tuple(_decode_simple(item, BuildingChoice) for item in _array(data["buildings"]))
    if data["building"] is not None:
        building = _exact_record(data["building"], BuildingDetails)
        building["cost"] = _array(building["cost"])
        nodes = 0

        def requirement(raw_node, depth=0):
            nonlocal nodes
            nodes += 1
            if nodes > 128 or depth > 16:
                raise ValueError("Displayed requirement expression exceeds bounds")
            node = _exact_record(raw_node, Requirement)
            node["children"] = tuple(requirement(child, depth + 1) for child in _array(node["children"]))
            return Requirement(**node)

        if building["requirements"] is not None:
            building["requirements"] = requirement(building["requirements"])
        data["building"] = BuildingDetails(**building)
    if "recruitment" in data:
        recruitment = _exact_record(data["recruitment"], RecruitmentPanel)
        recruitment["offers"] = tuple(_decode_simple(offer, RecruitChoice) for offer in _array(recruitment["offers"]))
        recruitment["unit_cost"] = _array(recruitment["unit_cost"])
        recruitment["destination"] = _decode_simple(recruitment["destination"], RecruitDestination)
        data["recruitment"] = RecruitmentPanel(**recruitment)
    if "tavern" in data:
        tavern = _exact_record(data["tavern"], TavernPanel)
        tavern["offers"] = tuple(HeroRecruitChoice(**_exact_record(offer, HeroRecruitChoice)) for offer in _array(tavern["offers"]))
        if tavern["selected_detail"] is not None:
            tavern["selected_detail"] = HeroRecruitDetails(**_exact_record(tavern["selected_detail"], HeroRecruitDetails))
        data["tavern"] = TavernPanel(**tavern)
    if "armies" in data:
        exchange = _exact_record(data["armies"], ArmyExchange)
        for key in ("source", "destination"):
            if exchange[key] is not None:
                army = _exact_record(exchange[key], ArmyView)
                army["slots"] = tuple(ArmySlot(**_exact_record(slot, ArmySlot)) for slot in _array(army["slots"]))
                exchange[key] = ArmyView(**army)
        data["armies"] = ArmyExchange(**exchange)
    return TownPanel(**data)


def decode_army(raw):
    data = _exact_record(raw, ArmyView)
    data["slots"] = tuple(ArmySlot(**_exact_record(slot, ArmySlot)) for slot in _array(data["slots"]))
    return ArmyView(**data)


def decode_stack_panel(raw, profile):
    if not profile.army_management:
        raise ValueError("Stack panel requires v6")
    data = _record(raw, StackPanel)
    if set(data) not in (_field_set(StackPanel), _field_set(StackPanel) - {"dismissable"}):
        raise ValueError("Incomplete StackPanel wire payload")
    data["parent_context"] = _decode_context(data["parent_context"], profile)
    data["source"] = ArmySlot(**_exact_record(data["source"], ArmySlot))
    data["offers"] = tuple(UpgradeChoice(**_exact_record(item, UpgradeChoice)) for item in _array(data["offers"]))
    if data["total_cost"] is not None:
        data["total_cost"] = _array(data["total_cost"])
    return StackPanel(**data)


def _dialog_component_record(raw):
    """A dialog component's exact fields; content_id is written for creature components only."""
    data = _record(raw, DialogComponent)
    if set(data) not in (_field_set(DialogComponent), _field_set(DialogComponent) - {"content_id"}):
        raise ValueError("Incomplete DialogComponent wire payload")
    return data


def decode_dialog_panel(raw, *, schema=DIALOGS_SCHEMA):
    if not profile_for(schema).dialogs:
        raise ValueError("Adventure dialog payload requires v7")
    data = _exact_record(raw, DialogPanel)
    data["text"] = tuple(NoticeToken(**_exact_record(token, NoticeToken)) for token in _array(data["text"]))
    data["components"] = tuple(DialogComponent(**_dialog_component_record(item)) for item in _array(data["components"]))
    data["choices"] = tuple(DialogChoice(**_exact_record(item, DialogChoice)) for item in _array(data["choices"]))
    return DialogPanel(**data)


def decode_capability_panel(raw, *, schema=EXPANDED_SCHEMA):
    profile = profile_for(schema)
    if schema != profile.history_schema or not profile.capabilities:
        raise ValueError("Capability panel requires its explicit v8 history schema")
    data = _exact_record(raw, CapabilityPanel)
    data["parent_context"] = _decode_context(data["parent_context"], profile)
    for name, cls in (("items", CapabilityItem), ("choices", CapabilityChoice)):
        rows = []
        for raw_row in _array(data[name]):
            row = _exact_record(raw_row, cls)
            if row["cost"] is not None:
                row["cost"] = _array(row["cost"])
            rows.append(cls(**row))
        data[name] = tuple(rows)
    return CapabilityPanel(**data)


_TILE_FIELDS = frozenset(("position", "terrain", "road", "blocked", "visitable"))
_TILE_CACHE = {}
_DECODED_LIMIT = 4096
_DECODED = {}  # (decoder, marshal bytes of a raw value) -> what the decoder made of it


def _decoded_once(decoder, raw, *context):
    """``decoder(raw, *context)``, as one shared object for every raw value that is exactly the same.

    From one view to the next most of an observation stays as it was: every
    army but the one just rearranged, the heroes that did not move. Equal
    marshal bytes mean equal values of identical exact types (marshal refuses
    subclasses and keeps bool, int and float apart), and only a successful
    decoding is kept, so the frozen value returned is the one decoding would
    build again. ``context`` is whatever else the decoder reads; it is hashable.
    """
    try:
        key = (decoder, marshal.dumps(raw), *context)
    except ValueError:
        return decoder(raw, *context)
    value = _DECODED.get(key)
    if value is None:
        value = decoder(raw, *context)
        if len(_DECODED) >= _DECODED_LIMIT:
            _DECODED.clear()  # bounded memory; a miss only decodes again
        _DECODED[key] = value
    return value


def _decode_own_stack(raw):
    return OwnArmyStack(**_exact_record(raw, OwnArmyStack))


def _decode_own_army(raw):
    row = _exact_record(raw, OwnArmy)
    row["slots"] = tuple(_decoded_once(_decode_own_stack, slot) for slot in _array(row["slots"]))
    return OwnArmy(**row)


def _decode_town_panel(raw, schema):
    return decode_town_panel(raw, schema=schema)


def _decode_capability_panel(raw, schema):
    return decode_capability_panel(raw, schema=schema)


def _decode_hero(raw):
    return _decode_simple(raw, Hero, ("position",))


def _decode_town(raw):
    return _decode_simple(raw, Town, ("position",))


_TILE_CACHE_LIMIT = 65536
_LAST_TILES = [None, None]  # marshal bytes of the last decoded raw tile list, and its tiles


def _decode_tile(raw):
    """_decode_simple(raw, Tile, ("position",)), sharing one frozen Tile per exact value.

    Only a dict of exactly the Tile fields, with a list of three exact ints as
    position, exact int terrain and road and exact bool flags, is shared: its
    decoding is a function of those seven values, and the key keeps every
    value's exact type in a fixed place, so 1 and True never share. Anything
    else takes the unchanged path, and failures are never cached.
    """
    if type(raw) is dict and len(raw) == 5 and _TILE_FIELDS.issuperset(raw):
        position, terrain, road, blocked, visitable = (raw["position"], raw["terrain"], raw["road"],
                                                       raw["blocked"], raw["visitable"])
        if (type(position) is list and len(position) == 3 and type(position[0]) is int and type(position[1]) is int
                and type(position[2]) is int and type(terrain) is int and type(road) is int
                and type(blocked) is bool and type(visitable) is bool):
            key = (position[0], position[1], position[2], terrain, road, blocked, visitable)
            tile = _TILE_CACHE.get(key)
            if tile is None:
                tile = _decode_simple(raw, Tile, ("position",))
                if len(_TILE_CACHE) >= _TILE_CACHE_LIMIT:
                    _TILE_CACHE.clear()  # bounded memory; a miss only decodes again
                _TILE_CACHE[key] = tile
            return tile
    return _decode_simple(raw, Tile, ("position",))


def _decode_tiles(raw):
    """The decoded tiles of a raw tile list, reusing the previous list's when it is the same.

    Equal marshal bytes mean equal values of identical exact types (marshal
    refuses subclasses and keeps bool, int and float apart), and the previous
    list decoded successfully, so its tiles are exactly what decoding returns.
    """
    items = _array(raw)
    try:
        blob = marshal.dumps(raw)
    except ValueError:
        blob = None
    if blob is not None and blob == _LAST_TILES[0]:
        return _LAST_TILES[1]
    tiles = tuple(_decode_tile(item) for item in items)
    if blob is not None:
        _LAST_TILES[:] = blob, tiles
    return tiles


_TILE_PLACES = [None, None]  # the tile tuple indexed last, and the place of each of its positions


_TILES_MADE = {}  # id of a tuple _changed_tiles made lately -> (the tuple, the one it was made from, the places replaced, every position's place)


def _changed_tiles(tiles, raw):
    """``tiles`` with each tile of the raw list in the place of the one at its position."""
    items = _array(raw)
    if not items:
        return tiles
    made = _TILES_MADE.get(id(tiles))
    if made is not None and made[0] is tiles:
        places = made[3]  # a changed tile keeps its position: a tuple made here has the places of the one before it
    else:
        if tiles is not _TILE_PLACES[0]:
            _TILE_PLACES[:] = tiles, {tile.position: place for place, tile in enumerate(tiles)}
        places = _TILE_PLACES[1]
    changed, replaced = list(tiles), set()
    for item in items:
        tile = _decode_tile(item)
        place = places.get(tile.position)
        if place is None or place in replaced or tile == tiles[place]:
            raise ValueError("A changed tile must replace a different tile of the previous view, once")
        replaced.add(place)
        changed[place] = tile
    result = tuple(changed)
    if len(_TILES_MADE) >= 16:  # a few per seat: what a tuple was made from is asked while it is the newest
        del _TILES_MADE[next(iter(_TILES_MADE))]
    _TILES_MADE[id(result)] = (result, tiles, tuple(replaced), places)  # holds the tuple, so its id names nothing else
    return result


def tiles_made_from(tiles):
    """``(the tuple these tiles were made from, the places replaced)`` if ``_changed_tiles`` made them lately, else None.

    A hero's step changes two tiles of four hundred. Whoever keeps something
    computed from a tile tuple can make it for the next tuple from these
    places instead of from every tile.
    """
    made = _TILES_MADE.get(id(tiles))
    return (made[1], made[2]) if made is not None and made[0] is tiles else None


def decode_observation(raw, *, schema=SCHEMA, unchanged_map=None):
    """The typed observation of raw.

    ``unchanged_map`` is the ``(tiles, objects)`` of the seat's previous view,
    already decoded. A raw observation that names neither takes them; they are
    what decoding its own copy of that unchanged map would return. One that
    names its objects and, as ``tile_changes``, the tiles that differ from the
    previous view's takes the previous tiles with those replaced.
    """
    profile = profile_for(schema)
    if schema != profile.history_schema:
        raise ValueError("Observation decoding requires its enclosing history schema")
    changed = None
    if type(raw) is dict and "tile_changes" in raw:
        if unchanged_map is None or "tiles" in raw or "objects" not in raw:
            raise ValueError("Tile changes need the previous view's tiles and this view's objects")
        changed = _changed_tiles(unchanged_map[0], raw["tile_changes"])
        raw = {name: value for name, value in raw.items() if name != "tile_changes"}
    data = _record(raw, Observation)
    if "level_switch" in data and (type(data["level_switch"]) is not bool or not profile.capabilities):
        raise ValueError("The level switch is written only where it is shown, in the expanded interface")
    if ("army_information" in data) != ("own_armies" in data):
        raise ValueError("Passive own army fields must be present together")
    if "army_information" in data:
        if data["army_information"] != OWN_ARMY_INFORMATION:
            raise ValueError("Unsupported passive own army information version")
        data["own_armies"] = tuple(_decoded_once(_decode_own_army, army) for army in _array(data["own_armies"]))
    for name in ("size", "resources"):
        if name in data:
            data[name] = _array(data[name])
    if "tiles" in data:
        data["tiles"] = _decode_tiles(data["tiles"])
    elif changed is not None:
        data["tiles"] = changed
    if "objects" in data:
        data["objects"] = tuple(_decode_simple(item, ObjectView, ("position",)) for item in _array(data["objects"]))
    for name, decoder in (("heroes", _decode_hero), ("towns", _decode_town)):
        if name in data:
            data[name] = tuple(_decoded_once(decoder, item) for item in _array(data[name]))
    if unchanged_map is not None and "tiles" not in data and "objects" not in data:
        data["tiles"], data["objects"] = unchanged_map
    if data.get("window") is not None:
        # A window that is exactly the window of an earlier view is that window: the same frozen value, decoded
        # once, so the model builds its tree once (policy._KEPT_TYPES).
        data["window"] = _decoded_once(_decode_window, data["window"], schema)
    try:
        observation = Observation(**data)
        _validate_observation(observation, profile)
        return observation
    except TypeError as exc:
        raise ValueError("Incomplete observation") from exc



def _decode_window(raw, schema):
    profile = profile_for(schema)
    window = _record(raw, Window)
    if (profile.capabilities != ("capability_controls" in window)
            or profile.capabilities != ("capability_panel" in window)):
        raise ValueError("Capability controls and contents are explicit only in v8 windows")
    if "capability_controls" in window:
        window["capability_controls"] = _array(window["capability_controls"])
    if window.get("capability_panel") is not None:
        window["capability_panel"] = _decoded_once(_decode_capability_panel, window["capability_panel"], schema)
    if profile.dialogs != ("dialog_panel" in window):
        raise ValueError("dialog_panel is explicit in v7 windows and absent in older profiles")
    if window.get("dialog_panel") is not None:
        window["dialog_panel"] = decode_dialog_panel(window["dialog_panel"], schema=schema)
    window["context"] = _decode_context(window.get("context"), profile)
    if profile == WINDOWS_PROFILE or window["context"].kind != "town":
        if "town_panel" in window:
            raise ValueError("Town economy fields are absent from this context/schema")
    else:
        window["town_panel"] = _decoded_once(_decode_town_panel, window.get("town_panel"), profile.history_schema)
    if "armies" in window:
        window["armies"] = tuple(_decoded_once(decode_army, item) for item in _array(window["armies"]))
    if window.get("stack_panel") is not None:
        window["stack_panel"] = decode_stack_panel(window["stack_panel"], profile)
    if window.get("army") is not None:
        window["army"] = tuple(_decode_simple(item, Stack) for item in _array(window["army"]))
    for name in ("primary_skills", "buildings"):
        if window.get(name) is not None:
            window[name] = _array(window[name])
    try:
        return Window(**window)
    except TypeError as exc:
        raise ValueError("Incomplete window") from exc


def decode_notice(raw, *, schema=SCHEMA):
    """Allowlisted JSON notice; unused pools/raw text/engine IDs are rejected."""
    data = _record(raw, Notice)
    data["text"] = tuple(_decode_simple(token, NoticeToken) for token in _array(data.get("text")))
    data["components"] = tuple(_decode_simple(component, NoticeComponent)
                               for component in _array(data.get("components")))
    try:
        notice = Notice(**data)
        profile = profile_for(schema)
        if schema != profile.history_schema:
            raise ValueError("Notice decoding requires its enclosing history schema")
        _validate_notice(notice, profile)
        return notice
    except TypeError as exc:
        raise ValueError("Incomplete informational notice") from exc


_FIELD_NAMES = {}
_FIELD_SETS = {}


def _field_names(cls):
    names = _FIELD_NAMES.get(cls)
    if names is None:
        names = _FIELD_NAMES[cls] = tuple(field.name for field in fields(cls))
    return names


def _field_set(cls):
    names = _FIELD_SETS.get(cls)
    if names is None:
        names = _FIELD_SETS[cls] = frozenset(_field_names(cls))
    return names


# Exact JSON leaf types: neither tuples nor dataclasses, so _wire returns them unchanged.
_WIRE_LEAVES = frozenset((str, int, bool, float, type(None)))


def _wire(value):
    """Detached canonical JSON, omitting additive fields from their older schema."""
    kind = type(value)
    if kind in _WIRE_LEAVES:
        return value
    # These frozen scalar records dominate visible-map serialization. Keep
    # each result detached while avoiding generic field traversal per tile.
    if kind is Tile:
        return {"position": list(value.position), "terrain": value.terrain, "road": value.road,
                "blocked": value.blocked, "visitable": value.visitable}
    if kind is ObjectView:
        wired = {"handle": value.handle, "position": list(value.position), "kind": value.kind,
                 "subtype": value.subtype, "owner": value.owner}
        if value.quantity is not None:
            wired["quantity"] = value.quantity
        if value.threat is not None:
            wired["threat"] = value.threat
        return wired
    if kind is Town:
        return {"handle": value.handle, "position": list(value.position)}
    if isinstance(value, tuple):
        return [item if type(item) in _WIRE_LEAVES else _wire(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        data = {}
        for name in _field_names(kind):
            item = getattr(value, name)
            data[name] = item if type(item) in _WIRE_LEAVES else _wire(item)
        if kind is Context and value.panel is None and value.kind not in ("exchange", "dialog"):
            del data["panel"], data["selection"]
        if kind is Context and value.other_level is None:
            del data["other_level"]
        elif kind is Action and value.schema == ACTION_SCHEMA:
            for name in ("panel", "selection", "count", "destination"):
                del data[name]
        elif kind is Window:
            for name in ("town_panel", "armies", "stack_panel", "dialog_panel", "capability_controls", "capability_panel"):
                if getattr(value, name) is None:
                    del data[name]
        elif kind is Hero and value.in_garrison is None:
            del data["in_garrison"]
        elif kind is Observation:
            if value.army_information is None:
                del data["army_information"], data["own_armies"]
            if value.level_switch is None:
                del data["level_switch"]
        elif kind is VisibleEvent:
            for name in ("partner", "dialog", "capability"):
                if getattr(value, name) is None:
                    del data[name]
        elif kind is Offers:
            del data["schema"]  # bound by the enclosing frame's explicit schema
            for name in ("panel", "armies", "stack_panel", "movable_hero_refs", "dialog_panel", "capability_controls", "capability_panel",
                         "level_switch"):
                if getattr(value, name) is None:
                    del data[name]
        elif kind is TownPanel:
            for name in ("recruitment", "armies", "tavern"):
                if getattr(value, name) is None:
                    del data[name]
        elif kind is NoticeComponent:
            for name in ("content_id", "skill"):
                if getattr(value, name) is None:
                    del data[name]
        return data
    return value


def encode_action(action):
    if type(action) is not Action:
        raise ValueError("Expected typed contextual action")
    return _wire(action)


def encode_observation(observation, *, schema=SCHEMA):
    if type(observation) is not Observation:
        raise ValueError("Expected typed contextual observation")
    profile = profile_for(schema)
    if schema != profile.history_schema:
        raise ValueError("Observation encoding requires its enclosing history schema")
    _validate_observation(observation, profile)
    data = _wire(observation)
    if profile.dialogs and data["window"] is not None:
        data["window"]["dialog_panel"] = _wire(observation.window.dialog_panel)
    if profile.capabilities and data["window"] is not None:
        data["window"]["capability_panel"] = _wire(observation.window.capability_panel)
    return data


def encode_offers(offers):
    if type(offers) is not Offers:
        raise ValueError("Expected typed contextual offers")
    return _wire(offers)


def encode_frame(frame):
    if type(frame) is not Frame:
        raise ValueError("Expected typed contextual frame")
    # The observation is encoded once, by its schema-aware encoder below.
    data = {name: None if name == "observation" else _wire(getattr(frame, name)) for name in _field_names(Frame)}
    if frame.observation is not None:
        data["observation"] = encode_observation(frame.observation, schema=frame.schema)
    return data


def decode_frame(raw, *, observation=None, offers=None):
    """The typed frame of raw. ``observation``, when given, is the frame's
    observation, already decoded by the caller: from this raw's own, or from
    the earlier view that a decision without one refers to. ``offers``, when
    given, are the frame's typed offers (raw then carries none)."""
    return _decode_frame_record(_record(raw, Frame), observation, offers)


def _decode_frame_record(data, observation=None, offers=None):
    """``decode_frame`` of a record that ``_record`` checked and that the caller hands over: it is changed here."""
    if offers is not None:
        if type(offers) is not Offers or "offers" in data:
            raise ValueError("Typed offers replace the wire offers")
        data["offers"] = offers
    if not _FRAME_BASE <= data.keys():
        raise ValueError("History JSON requires explicit schema and base fields")
    profile = profile_for(data["schema"])
    if data["schema"] != profile.history_schema:
        raise ValueError("Expected a history schema")
    if observation is not None:
        data["observation"] = observation
    elif data.get("observation") is not None:
        data["observation"] = decode_observation(data["observation"], schema=profile.history_schema)
    if data.get("hero_threats") is not None:
        data["hero_threats"] = tuple(_array(entry) for entry in _array(data["hero_threats"]))
    if data.get("context") is not None:
        data["context"] = _decode_context(data["context"], profile)
    if data.get("action") is not None and profile == WINDOWS_PROFILE:
        if type(data["action"]) is not dict or {"panel", "selection", "count", "destination"} & data["action"].keys():
            raise ValueError("Action v2 cannot carry town economy fields")
    for name, cls in (("action", Action), ("result", Result)):
        if data.get(name) is not None:
            data[name] = _decode_simple(data[name], cls, ("position",) if name == "result" else ())
    if data.get("event") is not None:
        event = _record(data["event"], VisibleEvent)
        if event.get("notice") is not None:
            event["notice"] = decode_notice(event["notice"], schema=profile.history_schema)
        if event.get("dialog") is not None:
            event["dialog"] = decode_dialog_panel(event["dialog"], schema=profile.history_schema)
        if event.get("capability") is not None:
            event["capability"] = decode_capability_panel(event["capability"], schema=profile.history_schema)
        data["event"] = _decode_simple(event, VisibleEvent)
    if offers is None and data.get("offers") is not None:
        offer = _record(data["offers"], Offers)
        if "schema" in offer or profile == WINDOWS_PROFILE and "panel" in offer:
            raise ValueError("Unsupported offer schema/panel wire field")
        offer["schema"] = profile.action_schema
        offer["context"] = _decode_context(offer.get("context"), profile)
        if "panel" in offer:
            offer["panel"] = decode_town_panel(offer["panel"], schema=profile.history_schema)
        if "armies" in offer:
            offer["armies"] = tuple(decode_army(item) for item in _array(offer["armies"]))
        if "stack_panel" in offer:
            offer["stack_panel"] = decode_stack_panel(offer["stack_panel"], profile)
        if "dialog_panel" in offer:
            offer["dialog_panel"] = decode_dialog_panel(offer["dialog_panel"], schema=profile.history_schema)
        if "capability_panel" in offer:
            offer["capability_panel"] = decode_capability_panel(offer["capability_panel"], schema=profile.history_schema)
        for name in ("size", "hero_refs", "town_refs", "movable_hero_refs", "capability_controls"):
            if name in offer:
                offer[name] = _array(offer[name])
        try:
            data["offers"] = Offers(**offer)
        except TypeError as exc:
            raise ValueError("Incomplete offers") from exc
    return _new_frame(data)
