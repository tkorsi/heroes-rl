"""The interaction guard: actions the policy may not sample although the game offers them.

Self-play would otherwise spend its time on free actions that change nothing:
reopening the same window, shuffling stacks back and forth, walking into the
same wall. The guard removes those from the policy's choices. It is a
restriction on what is sampled, not game legality and not reward shaping: the
engine's offers and the recorded history stay as they are.

A ``Tracker`` follows one seat's frames and, at every decision, returns the
``GuardSupport`` that says what is currently excluded:

* a navigation step already taken twice since the visible world last changed
* any stack management by a hero or town that already did 32 such moves today
* a swap that would recreate an army layout already seen since the last progress
* a move to an unrevealed tile, to the hero's own tile, to its previous target
  or to a target that failed since the last progress
* repeating the previous command exactly, and reopening a town right after closing it

Three daily budgets can be set through the guard's name (``version``). They
change what a policy may sample and so the games it plays; the standard guard
has only the first, at 32:

* ``stack-moves``: stack management per hero or town
* ``windows``: optional window navigation (opening a hero, a town, a panel, a
  stack, a capability) per hero or town
* ``decisions``: answers of the whole seat; past it the seat may only close
  what is open, answer what it must and end its turn

Two further rules can be set the same way. They take nothing from a seat that
it could use, only steps that lead nowhere, and they too change the games a
policy samples (journal, 2026-12-03: such steps were four fifths of all
decisions):

* ``useful-windows``: a building may be opened in the hall only while it can
  be built (its panel offers nothing else), and a tavern's heroes may be looked
  through only while one can be hired; a stack whose window showed no upgrade,
  a hall with nothing to build and a tavern where no hero can be hired may not
  be opened again until the visible world changes
* ``reorders``: swaps and splits between two slots of one and the same army
  per day; moving a stack between armies and merging are not counted

A third rule, ``tour``, coarsens what the policy is asked (journal, 2026-12-12,
"Coarser actions ..."). Each own town is walked once a day, and again when a
hero arrives in it: the guard opens it, then its hall, each of its recruitment
panels and its tavern, one after another, and in a building panel the policy
opened it builds. Those steps leave the seat one permitted action each. The
policy still chooses what to build, what and how many to recruit, whom to hire,
which stacks move between the garrison and a visiting hero, where heroes go and
when the turn ends. Hero, stack and exchange windows and optional capability
panels are never opened (an open one may only be closed), stacks are not
reordered inside one army, and answers to dialogs are left to the policy. Every
step of a walk is an action the engine offers; nothing is answered for the seat.

A fourth rule, ``targets``, coarsens where a hero may be sent (journal,
2026-12-13, "targets1 ..."). Without it a hero may be moved to any revealed tile
of its level, several hundred choices of which a resource pile is one. With it a
hero may be moved only to the tile of a visible object (a pile, chest, mine,
dwelling, town, neutral stack, enemy hero and so on; not the seat's own heroes
on the map) or to a frontier tile: an open, revealed tile next to a tile of the
map not yet revealed, on the hero's kind of terrain (water from a boat, land
otherwise). The engine still finds the route and the policy still chooses which
target and when; the other rules on moves stay as they are.

A fifth rule, ``restless``, keeps heroes from idling (journal, 2026-12-13,
"restless1 ..."). Without it a seat may end its turn with every hero where it
stood: in kept training games it did so on nine days in ten. With it the seat
may not end its turn while a hero on the map, not in a garrison, with movement
left has not tried a move that day and still has a permitted target. Each such
hero must try one move a day; where it goes is the policy's choice, among the
targets the other rules leave, and after one move, accepted or not, it may
stay. Past a daily decision budget the seat may still end its turn.

The rule has a second form, ``restless-2``, with a defender (journal,
2026-12-13, "restless at play time ..."). Under the first, a hero in its own
town has to leave it every day, and Nullkiller took towns left empty. Under the
second, a hero standing in one of the seat's own towns while an enemy hero is in
view need not move: the policy may hold the town or leave it. When no enemy
hero is in view, every hero still tries a move a day.

A sixth rule, ``fights``, keeps heroes out of fights they cannot win (journal,
2026-12-13, "fights ..."). On the benchmark the policies' heroes lost every
fight against a neutral stack that VCMI's popup names "challenging" or worse
against them, and nine in ten of those it names "much stronger". With the rule
at level L a hero may not be moved onto a visible neutral stack whose threat
level against that very hero is L or more, nor onto the eight tiles around it,
where the stack would attack it (VCMI's guard zone: a path stops at the first
guarded tile, so for a stack in view these are the only moves that start such a
fight). The levels are those of the popup, 1 "effortless" to 12 "impossible",
which a player sees for the selected hero; the engine sends them with each
decision, for each hero of the seat on the map, from the strengths at the
decision (``Frame.hero_threats``, EXPLORER_RL_HERO_THREAT=1). The policy is not
shown them. A hero with no other target counts as having none under the
restless rule. The engine plans a move on what the seat knows, so a stack first
seen on the way can still be met; and a stack may be stronger when its battle
starts than at the decision (journal, 2026-12-13, "fightplay ...").

A seventh rule, ``towns``, does the same for neutral towns (journal,
2026-12-13, "fightplay ..."): under the fights rule the heroes kept from
hopeless stacks went on to assault neutral towns they could not take. With the
rule at level L a hero may not be moved onto a visible neutral town, its gate,
whose level against that very hero is L or more: the level the popup would name
for a neutral stack as strong as the town's garrison. The engine sends these
with each decision too (EXPLORER_RL_TOWN_THREAT=1).

Both kinds of seat play every rule. The Python seats do through this module,
the reference; the native seats (``heroes.model.native``) through native.cpp's
port of it, which has to answer every decision as this module does.
"""
import functools
from collections import Counter
from dataclasses import dataclass

from . import contract as c

VERSION = "visible-interaction-budget-hero-relative-stack-cycle-v1"
NAVIGATION_LIMIT = 2
MANAGEMENT_LIMIT = 32
_BUDGETS = ("stack-moves", "windows", "decisions")
_RULES = ("reorders", "useful-windows", "tour", "targets", "restless", "fights", "towns")  # after the budgets
HERO_OBJECT = 34  # VCMI's object id of a hero (heroes.mechanics.HERO)
MONSTER_OBJECT = 54  # VCMI's object id of a neutral stack (Obj::MONSTER)
TOWN_OBJECT = 98  # VCMI's object id of a town (Obj::TOWN)


def version(*, stack_moves=None, windows=None, decisions=None, reorders=None, useful_windows=False, tour=False,
            targets=False, restless=False, fights=None, towns=None):
    """The guard's name with these daily budgets and rules: ``VERSION`` itself for the standard guard."""
    name = VERSION
    for label, value in zip(_BUDGETS, (stack_moves, windows, decisions)):
        if value is not None and (label, value) != ("stack-moves", MANAGEMENT_LIMIT):
            if type(value) is not int or value < 1:
                raise ValueError("A daily budget is a positive integer")
            name += f"+{label}-{value}"
    if reorders is not None:
        if type(reorders) is not int or reorders < 1:
            raise ValueError("A daily budget is a positive integer")
        name += f"+reorders-{reorders}"
    if useful_windows:
        name += "+useful-windows-1"
    if tour:
        name += "+tour-1"
    if targets:
        name += "+targets-1"
    if restless:
        if restless is not True and (type(restless) is not int or restless not in (1, 2)):
            raise ValueError("The restless rule has the forms 1 and 2")
        name += f"+restless-{int(restless)}"
    if fights is not None:
        if type(fights) is not int or not 2 <= fights <= c.THREAT_LEVELS:
            raise ValueError(f"The fights rule takes a threat level from 2 to {c.THREAT_LEVELS}")
        name += f"+fights-{fights}"
    if towns is not None:
        if type(towns) is not int or not 2 <= towns <= c.THREAT_LEVELS:
            raise ValueError(f"The towns rule takes a threat level from 2 to {c.THREAT_LEVELS}")
        name += f"+towns-{towns}"
    return name


def _parsed(name):
    base, *parts = name.split("+")
    values = dict.fromkeys(_BUDGETS + _RULES)
    for part in parts:
        label, _, value = part.rpartition("-")
        values[label] = int(value) if value.isdigit() else None
    found = (values["stack-moves"] or MANAGEMENT_LIMIT, values["windows"], values["decisions"])
    rules = (values["reorders"], values["useful-windows"] == 1)
    touring, targeting = values["tour"] == 1, values["targets"] == 1
    resting = values["restless"] if values["restless"] in (1, 2) else 0
    fighting = values["fights"] if values["fights"] in range(2, c.THREAT_LEVELS + 1) else None
    sieging = values["towns"] if values["towns"] in range(2, c.THREAT_LEVELS + 1) else None
    # Only the one spelling ``version`` gives is a name: the same guard never has two.
    if (base != VERSION or 0 in found or 0 in rules[:1] or version(
            stack_moves=found[0], windows=found[1], decisions=found[2], reorders=rules[0],
            useful_windows=rules[1], tour=touring, targets=targeting, restless=resting, fights=fighting,
            towns=sieging) != name):
        raise ValueError(f"Unsupported interaction guard {name!r}; this code implements {VERSION}")
    return found, rules, touring, targeting, resting, fighting or 0, sieging or 0


def budgets(name):
    """``(stack moves, windows, decisions)`` of a guard name; None where the guard sets no budget."""
    return _parsed(name)[0]


def rules(name):
    """``(reorders, useful windows)`` of a guard name: the daily limit or None, and whether the rule is on."""
    return _parsed(name)[1]


def tour(name):
    """Whether a guard name has the tour rule (the module's description). The Python seats play it here; the
    native seats (heroes.model.native) follow this module rule for rule, as they do for every rule below."""
    return name is not None and _parsed(name)[2]


def targets(name):
    """Whether a guard name has the targets rule (the module's description)."""
    return name is not None and _parsed(name)[3]


def restless(name):
    """The form of the restless rule a guard name has (the module's description): 1 or 2, or 0 without the rule."""
    return 0 if name is None else _parsed(name)[4]


def fights(name):
    """The threat level of a guard name's fights rule (the module's description), 2 to 12, or 0 without the rule.
    It refuses something only on an engine that sends each hero's levels."""
    return 0 if name is None else _parsed(name)[5]


def towns(name):
    """The threat level of a guard name's towns rule (the module's description), 2 to 12, or 0 without the rule.
    It refuses something only on an engine that sends each hero's levels against neutral towns."""
    return 0 if name is None else _parsed(name)[6]


# Teleport entrances (VCMI object IDs): one-way monolith entrance, two-way monolith, subterranean gate, whirlpool.
TELEPORT_ENTRANCE_KINDS = frozenset((43, 45, 103, 111))
TELEPORT_KINDS = TELEPORT_ENTRANCE_KINDS | {44}  # with the one-way monolith exit


@functools.lru_cache(maxsize=256)
def _teleport_cells(cells):
    """One set object per distinct set of cells, so the row-major cache (keyed by the set's id) stays bounded."""
    return frozenset(cells)


def _hopeless(decision, hero, level, towns=0):
    """Under the fights rule at ``level`` and the towns rule at ``towns`` (0: off, as ``level`` 0 is): the tiles of
    the level ``hero`` (an observed ``Hero``) stands on that it may not be moved to at ``decision`` (a decision
    frame), as a frozenset of ``(x, y)``: each visible neutral stack whose threat level against it is ``level`` or
    more, and the eight tiles around it; each visible neutral town whose level against it is ``towns`` or more, its
    gate. A decision sent without levels refuses nothing, nor does an object without one against the hero."""
    stacks, gates = {}, {}
    for item in decision.observation.objects:
        if level and item.kind == MONSTER_OBJECT:
            stacks[item.handle] = item.position
        elif towns and item.kind == TOWN_OBJECT and item.owner == "neutral":
            gates[item.handle] = item.position
    refused = set()
    for subject, hero_handle, threat in decision.hero_threats or ():
        if hero_handle != hero.handle:
            continue
        position = stacks.get(subject)
        if position is not None and threat >= level and position[2] == hero.position[2]:
            x, y, _ = position
            refused.update((x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
        position = gates.get(subject)
        if position is not None and threat >= towns and position[2] == hero.position[2]:
            refused.add(tuple(position[:2]))
    return frozenset(refused)


def _defenders(observation):
    """Under the restless rule's second form: the seat's heroes standing in one of its own towns while an enemy hero
    is in view, as a frozenset of handles; none while no enemy hero is."""
    if not any(item.kind == HERO_OBJECT and item.owner == "opponent" for item in observation.objects):
        return frozenset()
    towns = frozenset(town.position for town in observation.towns)
    return frozenset(hero.handle for hero in observation.heroes if hero.position in towns)


NAVIGATION_KINDS = frozenset({
    "open_hero", "open_town", "open_panel", "open_building", "open_stack",
    "open_capability", "select_recruit", "select_hero", "select_upgrade",
    "inspect_object",
})
MANAGEMENT_KINDS = frozenset({
    "split_stack", "merge_stacks", "swap_stacks", "transfer_stack",
    "swap_garrison", "move_artifact", "assemble_artifact", "disassemble_artifact",
})


_ARRANGEMENTS = frozenset(("split_stack", "merge_stacks", "swap_stacks"))  # charged to the armies of offers.armies


_REORDERS = frozenset(("swap_stacks", "split_stack"))  # inside one army these change its order, not what it holds


def _opened_nothing(action, offers):
    """Whether the window ``action`` opened, now shown by ``offers``, holds nothing to do but to leave it."""
    context = offers.context
    if action.kind == "open_stack":
        return (context.kind == "stack" and context.panel == "overview" and not offers.stack_panel.offers
                and not offers.stack_panel.dismissable)
    if action.kind == "open_panel" and context.kind == "town" and offers.panel is not None:
        if action.panel == "hall" and context.panel == "hall":
            return not any(item.status == "allowed" for item in offers.panel.buildings)
        if action.panel == "tavern" and context.panel == "tavern" and offers.panel.tavern is not None:
            return offers.panel.tavern.recruit_status != "allowed"
    return False


def _mandatory(offers):
    return (offers.context.kind == "dialog" or
            offers.capability_panel is not None and offers.capability_panel.mandatory)


def nav_key(action, observation, offers):
    """Resolve optional navigation to displayed semantics, never revision refs.

    Recruitment controls have no semantic dwelling identifier in v8, so their
    fixed displayed position distinguishes controls. Slot identities deliberately
    exclude creature counts and layout, which free rearrangement can change.
    """
    if action.kind not in NAVIGATION_KINDS or _mandatory(offers):
        return None
    prefix = (action.kind, action.subject or "")
    if action.kind in ("open_hero", "open_town"):
        return prefix
    if action.kind == "open_capability":
        return (*prefix, action.panel)
    if action.kind == "open_panel":
        controls = offers.panel.controls
        if action.panel != "recruitment":
            return (*prefix, action.panel)
        entries = [item for item in controls if item.panel == "recruitment"]
        index = next(index for index, item in enumerate(entries) if item.ref == action.selection)
        return (*prefix, action.panel, str(index))
    if action.kind == "open_building":
        item = next(item for item in offers.panel.buildings if item.ref == action.selection)
        return (*prefix, item.name_text_id)
    if action.kind == "select_recruit":
        item = next(item for item in offers.panel.recruitment.offers if item.ref == action.selection)
        return (*prefix, str(item.creature))
    if action.kind == "select_hero":
        item = next(item for item in offers.panel.tavern.offers if item.ref == action.selection)
        return (*prefix, item.name_text_id, str(item.portrait))
    if action.kind == "open_stack":
        army, slot = c.army_slot(offers.armies, action.selection)
        return (action.kind, army.subject, str(slot.slot))
    if action.kind == "select_upgrade":
        item = next(item for item in offers.stack_panel.offers if item.ref == action.selection)
        return (*prefix, str(offers.stack_panel.source.slot), str(item.creature))
    item = next(item for item in offers.capability_panel.choices if item.ref == action.selection)
    return (*prefix, item.destination)


def _command_key(action, observation, offers):
    """Identify a command by visible targets, without revision-scoped refs."""
    kind, context = action.kind, offers.context
    navigation = nav_key(action, observation, offers)
    if navigation is not None:
        target = navigation[2:]
    elif kind == "move_to":
        # The level switch's other level is another tile of the same coordinates (native-commands-v1).
        target = (action.x, action.y, "other") if context.other_level else (action.x, action.y)
    elif kind == "recruit":
        panel = offers.panel.recruitment
        card = next(card for card in panel.offers if card.ref == action.selection)
        target = (card.creature, panel.destination.role)
    elif kind == "construct":
        target = (offers.panel.building.name_text_id,)
    elif kind == "hire_hero":
        card = next(card for card in offers.panel.tavern.offers if card.ref == action.selection)
        target = (card.name_text_id, card.portrait)
    elif kind in c.CAPABILITY_ACTIONS:
        choice = next(choice for choice in offers.capability_panel.choices if choice.ref == action.selection)
        target = (choice.artifact, choice.slot, choice.destination, choice.destination_slot,
                  choice.spell, choice.skill, choice.skill_level, choice.resource_from,
                  choice.resource_to, choice.x, choice.y)
    else:
        target = (action.selection, action.destination)
    return tuple("" if item is None else str(item) for item in (
        kind, context.kind, context.panel, context.subject, action.subject, *target, action.count))


def management_subjects(action, observation, offers):
    """Charge both actors, preventing budget renewal by reversing a transfer."""
    if action.kind not in MANAGEMENT_KINDS:
        return ()
    subjects = set()
    if action.kind in ("move_artifact", "assemble_artifact", "disassemble_artifact"):
        choice = next(item for item in offers.capability_panel.choices if item.ref == action.selection)
        subjects.add(choice.subject)
        if choice.destination is not None:
            subjects.add(choice.destination)
    elif action.kind == "swap_garrison":
        subjects.add(action.subject)
        subjects.update(army.subject for army in offers.armies)
    else:
        armies = offers.armies or ()
        if action.kind == "transfer_stack" and offers.panel is not None and offers.panel.armies is not None:
            exchange = offers.panel.armies
            armies = (exchange.source,) + ((exchange.destination,) if exchange.destination else ())
        for ref in (action.selection, action.destination):
            army, _ = c.army_slot(armies, ref)
            if army is not None:
                subjects.add(army.subject)
    return tuple(sorted(subjects or {action.subject}))


def _swap_key(armies, source, destination):
    left, a = c.army_slot(armies, source)
    right, b = c.army_slot(armies, destination)
    first, second = sorted(((left.subject, a.slot), (right.subject, b.slot)))
    return (*first, *second)


def _army_layout(observation, armies):
    # Semantic subjects/slots survive window closure and revision-ref changes.
    rows = {}
    for army in observation.own_armies or ():
        slots = [(None, 0)] * 7
        for slot in army.slots:
            slots[slot.slot] = (slot.creature, slot.count)
        rows[army.subject] = tuple(slots)
    for army in armies:
        rows[army.subject] = tuple((slot.creature, slot.count) for slot in army.slots)
    return tuple(sorted(rows.items()))


def _blocked_swaps(observation, offers, seen):
    armies = offers.armies or ()
    if not armies:
        return ()
    layout = _army_layout(observation, armies)
    return tuple(sorted({key for key, swapped in _swapped_layouts(layout, armies) if swapped in seen}))


_SWAP_KEYS = {}  # ids of the armies -> (the armies, the keys of the swaps they offer, each once, in order)


def _swap_keys(armies):
    """The key of every swap ``armies`` offer, each once, in the order the offers list them: a function of the armies."""
    cache_key = tuple(map(id, armies))
    known = _SWAP_KEYS.get(cache_key)
    if known is not None and all(held is army for held, army in zip(known[0], armies)):
        return known[1]
    keys = tuple(dict.fromkeys(_swap_key(armies, source, destination)
                               for source, destination, _ in c.army_operation_choices(armies, "swap_stacks")))
    if len(_SWAP_KEYS) >= 256:
        _SWAP_KEYS.clear()  # bounded memory; a miss only computes again
    _SWAP_KEYS[cache_key] = (armies, keys)  # holds the armies, so their ids name nothing else
    return keys


_SWAPPED = {}  # (layout, ids of the armies) -> (the armies, ((swap key, the layout after that swap), ...))


def _swapped_layouts(layout, armies):
    """Each swap the armies offer, by its key, with the layout it would leave: a function of the two alone.

    A seat decides again and again in the same window; only the layouts it has seen grow.
    """
    cache_key = (layout, *map(id, armies))
    known = _SWAPPED.get(cache_key)
    if known is not None and all(held is army for held, army in zip(known[0], armies)):
        return known[1]
    found = {}
    # The layout is sorted by subject (each subject once) and a swap keeps the subjects: the swapped layout,
    # sorted, has its rows in the same places.
    places = {subject: index for index, (subject, _) in enumerate(layout)}
    for key in _swap_keys(armies):
        left, a, right, b = key
        i, j = places[left], places[right]
        x, y = layout[i][1][a], layout[j][1][b]
        rows = list(layout)
        slots = list(rows[i][1]); slots[a] = y; rows[i] = (left, tuple(slots))
        slots = list(rows[j][1]); slots[b] = x; rows[j] = (right, tuple(slots))
        found[key] = tuple(rows)
    if len(_SWAPPED) >= 256:
        _SWAPPED.clear()  # bounded memory; a miss only computes again
    _SWAPPED[cache_key] = (armies, tuple(found.items()))  # holds the armies, so their ids name nothing else
    return _SWAPPED[cache_key][1]


TOUR_LIMIT = 4  # walks of one town a day; past it the town counts as walked (a window the engine keeps closing)


def _tour_key(action):
    """The identity of a step of the tour: kind, subject, panel and selection."""
    return (action.kind, action.subject or "", action.panel or "", action.selection or "")


def _visitors(observation, town):
    """The heroes visiting ``town`` (standing on it, not in its garrison), as a frozenset of handles."""
    place = next((item.position for item in observation.towns if item.handle == town), None)
    return frozenset(hero.handle for hero in observation.heroes if hero.position == place and not hero.in_garrison)


def _tour_action(step, schema):
    """The action of a step of the tour (``_tour_key``)."""
    kind, subject, panel, selection = step
    return c.Action(kind, subject, panel=panel or None, selection=selection or None, schema=schema)


def _tour_panels(offers):
    """The town panels a walk opens, in its order: the hall, each recruitment panel, the tavern; as (panel key, step)."""
    town, controls = offers.context.subject, offers.panel.controls if offers.panel is not None else ()
    found = [(("hall",), ("open_panel", town, "hall", "")) for control in controls if control.panel == "hall"][:1]
    recruitment = [control for control in controls if control.panel == "recruitment"]
    found += [(("recruitment", str(index)), ("open_panel", town, "recruitment", control.ref))
              for index, control in enumerate(recruitment)]
    found += [(("tavern",), ("open_panel", town, "tavern", "")) for control in controls if control.panel == "tavern"][:1]
    return found


@dataclass(frozen=True)
class GuardSupport:
    blocked_navigation: tuple[tuple[str, ...], ...] = ()
    blocked_management_subjects: tuple[str, ...] = ()
    movable_heroes: tuple[str, ...] = ()
    blocked_coordinates: tuple[tuple[str, int, int], ...] = ()
    previous_command: tuple[str, ...] | None = None
    blocked_swaps: tuple[tuple[str, int, str, int], ...] = ()
    blocked_window_subjects: tuple[str, ...] = ()  # heroes and towns past their daily window budget
    exhausted: bool = False  # the seat is past its daily decision budget
    blocked_reorders: tuple[str, ...] = ()  # armies past their daily swaps within themselves
    useful_windows: bool = False  # a building is opened only while it can be built
    tour: bool = False  # the tour rule (the module's description)
    tour_step: tuple[str, ...] | None = None  # the walk's next step, the one permitted action (``_tour_key``)
    targets: bool = False  # the targets rule (the module's description)
    restless_heroes: tuple[str, ...] = ()  # under the restless rule: heroes on the map that have not tried a move today
    hopeless: tuple[tuple[str, frozenset], ...] = ()  # fights and towns rules: (hero, the tiles it may not be moved to)

    def permits(self, action, observation, offers):
        kind = action.kind if type(action) is c.Action else None
        if (kind in _ARRANGEMENTS and self.blocked_management_subjects and offers.armies
                and not _mandatory(offers) and kind not in ("close", "back", "close_capability")):
            # Every path below ends in False for a rearrangement whose subject is past its budget, whether or not
            # the offers permit it: answered here without the offers' and the repeat's checks.
            army_slot = c.army_slot
            subjects = {army.subject for army, _ in (army_slot(offers.armies, action.selection),
                                                     army_slot(offers.armies, action.destination)) if army is not None}
            if (subjects or {action.subject}) & set(self.blocked_management_subjects):
                return False
        if kind in _REORDERS and self.blocked_reorders and offers.armies and not _mandatory(offers):
            # A swap or a split inside one army changes only its order: past the army's daily number it is excluded.
            left, _ = c.army_slot(offers.armies, action.selection)
            right, _ = c.army_slot(offers.armies, action.destination)
            if (left is not None and right is not None and left.subject == right.subject
                    and left.subject in self.blocked_reorders):
                return False
        swap_key = None
        if kind == "swap_stacks" and self.blocked_swaps and offers.armies and not _mandatory(offers):
            # So does a swap the layouts already seen exclude.
            left, a = c.army_slot(offers.armies, action.selection)
            right, b = c.army_slot(offers.armies, action.destination)
            if a is not None and b is not None:
                swap_key = _swap_key(offers.armies, action.selection, action.destination)
                if swap_key in self.blocked_swaps:
                    return False
        if not offers.permits(action):
            return False
        if self.tour and not _mandatory(offers):
            verdict = self._tour_permits(action, offers)
            if verdict is not None:
                return verdict
        if _mandatory(offers) or action.kind in ("close", "back", "close_capability"):
            return True
        if self.exhausted:
            return action.kind == "end_turn"
        if self._repeats_command(action, observation, offers):
            return action.kind == "end_turn" and not self._map_has_alternative(observation, offers)
        if action.kind == "end_turn":
            return not self._restless(observation, offers)
        if action.kind == "switch_level":
            # Shown only when it leads somewhere: a movable hero has a permitted target on the level it would show;
            # never right after itself (switching back is the same view).
            if self.previous_command is not None and self.previous_command[0] == "switch_level":
                return False
            other = not offers.context.other_level
            return any(next(self._coordinates_on(subject, observation, offers, other), None) is not None
                       for subject in self.movable_heroes)
        if action.kind == "move_to":
            return self._permits_movement(action.subject, action.x, action.y,
                                          self._revealed_coordinates(action.subject, observation),
                                          self._refused(action.subject))
        if action.kind == "swap_stacks":
            if self.blocked_swaps and (swap_key if swap_key is not None else
                                       _swap_key(offers.armies, action.selection, action.destination)) in self.blocked_swaps:
                return False
        if action.kind in MANAGEMENT_KINDS:
            # Nothing is blocked: no subject can be. Otherwise the subjects charged, as management_subjects lists them.
            return not self.blocked_management_subjects or not set(
                management_subjects(action, observation, offers)).intersection(self.blocked_management_subjects)
        if self.useful_windows and action.kind == "open_building":
            # The panel of a building that cannot be built offers nothing but the way back.
            if next(item for item in offers.panel.buildings if item.ref == action.selection).status != "allowed":
                return False
        if (self.useful_windows and action.kind == "select_hero" and offers.panel is not None
                and offers.panel.tavern is not None and offers.panel.tavern.recruit_status != "allowed"):
            return False  # no hero can be hired here now, whichever is looked at
        key = nav_key(action, observation, offers)
        return key not in self.blocked_navigation and (key is None or key[1] not in self.blocked_window_subjects)

    def _tour_permits(self, action, offers):
        """Under the tour rule: True or False when the rule decides, None when the other rules do."""
        kind, context = action.kind, offers.context
        if self.tour_step is not None:
            # A step of the walk is the only choice, whatever the other rules would say of the navigation.
            return _tour_key(action) == self.tour_step
        if context.kind == "map":
            return None if kind in ("move_to", "end_turn") else False
        if context.kind != "town":
            return kind in ("close", "back", "close_capability")  # windows the walk never opens: only the way out
        panel = context.panel
        if panel == "overview":
            if kind in ("close", "swap_garrison", "transfer_stack"):
                return None
            if kind in _ARRANGEMENTS:
                # Stacks move between the garrison and a visiting hero; one army is not reordered.
                left, _ = c.army_slot(offers.armies or (), action.selection)
                right, _ = c.army_slot(offers.armies or (), action.destination)
                return None if left is not None and right is not None and left.subject != right.subject else False
            return False  # the panels were opened by the walk; stack windows are not opened
        allowed = {"hall": ("open_building", "back"), "recruitment": ("select_recruit", "recruit", "back"),
                   "tavern": ("select_hero", "hire_hero", "back"), "building": ("construct", "back")}
        return None if kind in allowed.get(panel, ("back",)) else False

    def _restless(self, observation, offers):
        """Under the restless rule: whether a hero that has not tried a move today still has a permitted target."""
        return any(next(self.movement_coordinates(subject, observation, offers), None) is not None
                   for subject in self.restless_heroes if subject in self.movable_heroes)

    def _repeats_command(self, action, observation, offers):
        return (self.previous_command is not None and self.previous_command[0] == action.kind
                and self.previous_command == _command_key(action, observation, offers))

    def _map_has_alternative(self, observation, offers):
        return (any(self.permits(c.Action(kind, subject, schema=offers.schema), observation, offers)
                    for kind, refs in (("open_hero", offers.hero_refs), ("open_town", offers.town_refs))
                    for subject in refs)
                or any(next(self.movement_coordinates(subject, observation, offers), None) is not None
                       for subject in self.movable_heroes))

    def repeated_quantity(self, action, observation, offers):
        previous = self.previous_command
        if (previous is not None and previous[0] == action.kind and not _mandatory(offers)
                and previous[:-1] == _command_key(action, observation, offers)[:-1]):
            return int(previous[-1])
        return None

    def _revealed_coordinates(self, subject, observation, other_level=None):
        # Membership in the current observation is the whole rule. Blocked and
        # visitable flags and route feasibility are not consulted. The level is the hero's, or with the level switch
        # (native-commands-v1) its other one.
        if other_level is None:
            other_level = observation.context.other_level
        hero = next((hero for hero in observation.heroes if hero.handle == subject), None)
        level = None if hero is None else (1 - hero.position[2] if other_level else hero.position[2])
        if hero is not None and hero.movement == 0:
            # Only the teleport it stands on can take it anywhere: the visible teleport objects on that level.
            return _teleport_cells(tuple(sorted({o.position[:2] for o in observation.objects
                                                 if o.kind in TELEPORT_KINDS and o.position[2] == level
                                                 and o.position != hero.position})))
        if self.targets:
            return _targets(observation, hero, level)
        return _revealed(observation.tiles, level)

    def _refused(self, subject):
        """Under the fights or the towns rule: the tiles hero ``subject`` may not be moved to (``_hopeless``); none
        otherwise."""
        return next((tiles for hero, tiles in self.hopeless if hero == subject), frozenset())

    def _permits_movement(self, subject, x, y, revealed, refused=frozenset()):
        return (subject in self.movable_heroes
                and (subject, x, y) not in self.blocked_coordinates
                and (x, y) in revealed and (x, y) not in refused)

    def movement_coordinates(self, subject, observation, offers):
        """The coordinates the hero may move to, as row-major indices in ascending order."""
        return self._coordinates_on(subject, observation, offers, observation.context.other_level)

    def _coordinates_on(self, subject, observation, offers, other_level):
        """movement_coordinates on the hero's level, or on its other one."""
        width, height, _ = offers.size
        if other_level and self.hopeless:
            return iter(())  # the fights and towns rules judge the hero's own level only: nothing elsewhere
        revealed = self._revealed_coordinates(subject, observation, other_level)
        refused = self._refused(subject)
        return (index for index in _row_major(revealed, width)
                if offers.permits(c.Action("move_to", subject, index % width, index // width,
                                           schema=offers.schema))
                and self._permits_movement(subject, index % width, index // width, revealed, refused))


_ROW_MAJOR = {}  # (id of a set of revealed cells, width) -> (the set, its cells as row-major indices in ascending order)


def _row_major(revealed, width):
    """``sorted(y * width + x for x, y in revealed)``, once for the same set (``_revealed`` keeps it per tile tuple)."""
    known = _ROW_MAJOR.get((id(revealed), width))
    if known is None or known[0] is not revealed:
        known = (revealed, tuple(sorted(y * width + x for x, y in revealed)))
        if len(_ROW_MAJOR) >= 16:
            _ROW_MAJOR.clear()  # the entry holds its set, so an id names nothing else while it is kept
        _ROW_MAJOR[id(revealed), width] = known
    return known[1]


_REVEALED = {}  # (id of a tile tuple, level) -> (the tuple, the cells of that level it shows)


def _revealed(tiles, level):
    """The ``(x, y)`` of every tile of ``level`` in ``tiles``. Most observations carry the tile tuple of the one before."""
    known = _REVEALED.get((id(tiles), level))
    if known is None or known[0] is not tiles:
        known = (tiles, frozenset((tile.position[0], tile.position[1]) for tile in tiles if tile.position[2] == level))
        if len(_REVEALED) >= 8:
            _REVEALED.clear()  # the entry holds its tuple, so an id names nothing else while it is kept
        _REVEALED[id(tiles), level] = known
    return known[1]


# VCMI's ETerrainId: a hero walks neither on water (but from a boat) nor on rock.
WATER_TERRAIN, ROCK_TERRAIN = 8, 9

_FRONTIER = {}  # (id of a tile tuple, level, water, width, height) -> (the tuple, its frontier there)


def _frontier(tiles, level, water, width, height):
    """The frontier of ``level``: each open, revealed tile, of water if ``water`` and of land otherwise, that has a
    tile of the map among its eight neighbours that ``tiles`` does not show."""
    key = (id(tiles), level, water, width, height)
    known = _FRONTIER.get(key)
    if known is None or known[0] is not tiles:
        revealed = _revealed(tiles, level)
        found = frozenset(
            (x, y) for (x, y, z), terrain, blocked in ((tile.position, tile.terrain, tile.blocked) for tile in tiles)
            if z == level and not blocked and terrain != ROCK_TERRAIN and (terrain == WATER_TERRAIN) == water
            and any((x + dx, y + dy) not in revealed for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    if (dx or dy) and 0 <= x + dx < width and 0 <= y + dy < height))
        known = (tiles, found)
        if len(_FRONTIER) >= 8:
            _FRONTIER.clear()  # the entry holds its tuple, so an id names nothing else while it is kept
        _FRONTIER[key] = known
    return known[1]


_TARGETS = {}  # (ids of the tile and object tuples, the hero's tile, the own heroes' tiles) -> (the tuples, the targets)


def _targets(observation, hero, level=None):
    """Where the targets rule lets ``hero`` (an observed ``Hero``, or None) be moved, as a frozenset of ``(x, y)``:
    the tile of every visible object of its level but those of the seat's own heroes on the map, and the frontier of
    its kind of terrain there (``_frontier``). For no hero: nothing."""
    if hero is None:
        return frozenset()
    tiles, objects = observation.tiles, observation.objects
    own = frozenset(item.position for item in observation.heroes if not item.in_garrison)
    if level is None:
        level = hero.position[2]
    key = (id(tiles), id(objects), hero.position, own, level)
    known = _TARGETS.get(key)
    if known is None or known[0] is not tiles or known[1] is not objects:
        water = any(tile.position == hero.position and tile.terrain == WATER_TERRAIN for tile in tiles)
        width, height, _ = observation.size
        found = frozenset((item.position[0], item.position[1]) for item in objects
                          if item.position[2] == level and item.position not in own)
        known = (tiles, objects, found | _frontier(tiles, level, water, width, height))
        if len(_TARGETS) >= 16:
            _TARGETS.clear()  # the entry holds its tuples, so an id names nothing else while it is kept
        _TARGETS[key] = known
    return known[2]


_SORTED_TILES = [None, None]  # the tile tuple sorted last, and its tiles by position


def _tiles_by_position(tiles):
    # Most observations carry the very tile tuple of the one before.
    if tiles is not _SORTED_TILES[0]:
        _SORTED_TILES[:] = tiles, tuple(sorted(tiles, key=lambda item: item.position))
    return _SORTED_TILES[1]


_WORLDS = {}  # id of an observation -> (the observation, its world)


def _world(observation):
    # A repeated view is the same observation object (protocol): its world is built once.
    known = _WORLDS.get(id(observation))
    if known is not None and known[0] is observation:
        return known[1]
    world = _build_world(observation)
    if len(_WORLDS) >= 2048:
        _WORLDS.clear()  # bounded memory; a miss only builds again
    _WORLDS[id(observation)] = (observation, world)  # holds the observation, so its id names nothing else
    return world


def _build_world(observation):
    # No window, army layout, artifact inventory, query reference or revision.
    # Garrison swaps and artifact-derived movement maxima do not renew budgets.
    return (observation.size, _tiles_by_position(observation.tiles),
            tuple(sorted(observation.objects, key=lambda item: item.handle)), observation.resources,
            tuple(sorted((h.handle, h.position, h.movement) for h in observation.heroes)),
            tuple(sorted(observation.towns, key=lambda item: item.handle)))


class Tracker:
    """Follows one seat's frames in order. ``Tracker(None)`` guards nothing."""

    def __init__(self, version=None):
        self.management_limit, self.window_limit, self.decision_limit = (
            (MANAGEMENT_LIMIT, None, None) if version is None else budgets(version))
        self.reorder_limit, self.useful_windows = (None, False) if version is None else rules(version)
        self.tour = tour(version)
        self.targets = targets(version)
        self.restless = restless(version)
        self.fights = fights(version)
        self.towns = towns(version)
        self.tried = set()  # heroes whose move the engine consumed today
        self.toured = {}  # town -> the heroes visiting it when its walk ended, for the towns walked today
        self.tours = Counter()  # walks started today, by town
        self.present = {}  # town -> the heroes visiting it at the seat's last decision on the map or the walk's end
        self.tour_town = None  # the town whose window is open, and the panels its walk opened
        self.tour_opened = set()
        self.tour_forced = None  # the step forced at the decision being answered
        self.tour_refused = set()  # steps the engine did not accept today: they are not forced again
        self.tour_steps = 0  # decisions whose one permitted action was a step of the walk, over the game
        self.reorders = Counter()  # swaps inside one army today, by army
        self.empty_windows = set()  # navigation that showed a window with nothing to do, since the last progress
        self.navigated = None  # the navigation key of the action consumed last
        self.version = version
        self.windows = Counter()  # optional navigation today, by hero or town
        self.decisions = 0  # answers the engine consumed today
        self.day = None
        self.identity = None
        self.last_seq = -1
        self.world = None
        self.navigation = Counter()
        self.management = Counter()
        self.failed_coordinates = set()
        self.army_layouts = set()
        self.town_reopen_blocked = False
        self.previous_command = None
        self.previous_move = None
        self.decision = None
        self.action = None
        self.consumed = False
        self.epoch = 0
        self.action_epoch = None

    def _restless_heroes(self, observation, movable):
        """Under the restless rule: the heroes on the map with movement left that have not tried a move today, but for
        the defenders its second form lets stay (``_defenders``)."""
        if not self.restless:
            return ()
        staying = _defenders(observation) if self.restless == 2 else frozenset()
        return tuple(subject for subject in movable if subject not in self.tried and subject not in staying)

    def _hopeless_tiles(self, decision, movable):
        """Under the fights or the towns rule: ``(hero, the tiles it may not be moved to)`` for each hero that may
        move at ``decision`` (``_hopeless``)."""
        if not (self.fights or self.towns):
            return ()
        heroes = {hero.handle: hero for hero in decision.observation.heroes}
        return tuple((subject, _hopeless(decision, heroes[subject], self.fights, self.towns)) for subject in movable)

    def _tour_step(self, frame):
        """The walk's next step at a decision (``_tour_key``), or None where the policy chooses."""
        offers, observation = frame.offers, frame.observation
        context = offers.context
        if _mandatory(offers):
            return None
        if context.kind == "map":
            self.tour_town, self.tour_opened = None, set()
            steps = []
            for town in offers.town_refs:
                visitors = _visitors(observation, town)
                if visitors - self.present.get(town, frozenset()):
                    self.toured.pop(town, None)  # a hero arrived: the town is walked again
                self.present[town] = visitors
                if town not in self.toured and self.tours[town] < TOUR_LIMIT:
                    steps.append(("open_town", town, "", ""))
        elif context.kind != "town":
            return None
        else:
            town = context.subject
            if self.tour_town != town:
                self.tour_town, self.tour_opened = town, set()
            if context.panel == "overview":
                # A panel the useful-windows rule saw empty since the last progress is not opened again.
                steps = [step for panel, step in _tour_panels(offers) if panel not in self.tour_opened
                         and ("open_panel", town, *panel) not in self.empty_windows]
            elif context.panel == "building":
                building = offers.panel.building
                steps = [("construct", town, "", building.ref) if building.status == "allowed"
                         else ("back", town, "", "")]
            else:
                steps = []
        # A step is only ever an action the engine offers now and has not refused today; otherwise the policy chooses.
        return next((step for step in steps if step not in self.tour_refused
                     and offers.permits(_tour_action(step, offers.schema))), None)

    def _progress(self):
        self.navigation.clear()
        self.empty_windows.clear()
        self.failed_coordinates.clear()
        self.army_layouts.clear()
        self.epoch += 1

    def observe(self, frame):
        if self.version is None:
            return None
        if type(frame) is not c.Frame:
            raise ValueError("Interaction guard requires a typed visible frame")
        identity = (frame.episode, frame.player)
        if self.identity not in (None, identity) or frame.seq <= self.last_seq:
            raise ValueError("Interaction guard requires one ordered player episode")
        self.identity, self.last_seq = identity, frame.seq
        if self.day != frame.day:
            if self.day is not None and frame.day < self.day:
                raise ValueError("Interaction guard day cannot move backwards")
            self.day = frame.day
            self.management.clear()
            self.windows.clear()
            self.reorders.clear()
            self.decisions = 0
            self.toured.clear()
            self.tours.clear()
            self.tour_refused.clear()
            self.tried.clear()
            self._progress()
        if frame.observation is not None:
            world = _world(frame.observation)
            # A free management operation may alter visible garrison placement or
            # artifact-derived stats; it must not renew the navigation budget.
            management = self.consumed and self.action is not None and self.action.kind in MANAGEMENT_KINDS
            if self.world is not None and world != self.world and not management:
                self._progress()
            self.world = world
        if frame.kind == "decision":
            if (self.useful_windows and self.consumed and self.action is not None and self.navigated is not None
                    and _opened_nothing(self.action, frame.offers)):
                # The window just opened holds nothing to do: it stays shut until something changes.
                self.empty_windows.add(self.navigated)
            self.decision, self.action, self.consumed = frame, None, False
            # A hero with no movement left on a teleport entrance may still leave by it (native-commands-v1: the
            # visit command answered with the path's next node); it is movable, but never restless.
            entrances = {o.position for o in frame.observation.objects if o.kind in TELEPORT_ENTRANCE_KINDS}
            movable = tuple(sorted(h.handle for h in frame.observation.heroes if not h.in_garrison
                                   and (h.movement > 0 or h.position in entrances)))
            moving = tuple(sorted(h.handle for h in frame.observation.heroes if h.movement > 0 and not h.in_garrison))
            blocked = self.failed_coordinates | {(h.handle, h.position[0], h.position[1]) for h in frame.observation.heroes}
            if self.previous_move is not None:
                blocked.add(self.previous_move)
            navigation = {key for key, count in self.navigation.items() if count >= NAVIGATION_LIMIT}
            navigation.update(self.empty_windows)
            if self.town_reopen_blocked:
                navigation.update(("open_town", subject) for subject in frame.offers.town_refs)
            self.army_layouts.add(_army_layout(frame.observation, frame.offers.armies or ()))
            blocked_swaps = _blocked_swaps(frame.observation, frame.offers, self.army_layouts)
            step = self.tour_forced = self._tour_step(frame) if self.tour else None
            self.tour_steps += step is not None
            return GuardSupport(
                tuple(sorted(navigation)),
                tuple(sorted(subject for subject, count in self.management.items() if count >= self.management_limit)),
                movable, tuple(sorted(blocked)), self.previous_command, blocked_swaps,
                () if self.window_limit is None else
                tuple(sorted(subject for subject, count in self.windows.items() if count >= self.window_limit)),
                self.decision_limit is not None and self.decisions >= self.decision_limit,
                () if self.reorder_limit is None else
                tuple(sorted(subject for subject, count in self.reorders.items() if count >= self.reorder_limit)),
                self.useful_windows, self.tour, step, self.targets,
                self._restless_heroes(frame.observation, moving),
                self._hopeless_tiles(frame, movable))
        if frame.kind == "submitted":
            self.action = frame.action
        elif frame.kind == "consumed":
            if self.decision is None or self.action is None or self.consumed:
                raise ValueError("Interaction guard requires one submitted action per consumption")
            self.consumed = True
            self.action_epoch = self.epoch
            obs, offers = self.decision.observation, self.decision.offers
            self.previous_command = _command_key(self.action, obs, offers)
            self.previous_move = ((self.action.subject, self.action.x, self.action.y)
                                  if self.action.kind == "move_to" else None)
            if self.action.kind == "move_to":
                self.tried.add(self.action.subject)
            key = nav_key(self.action, obs, offers)
            self.navigated = key
            if self.tour and self.action.kind == "open_panel" and offers.context.kind == "town":
                found = {step: panel for panel, step in _tour_panels(offers)}.get(_tour_key(self.action))
                if found is not None:
                    self.tour_opened.add(found)
            if self.tour and self.action.kind == "open_town":
                self.tours[self.action.subject] += 1  # bounds the walks of a town whose window does not stay open
            if key is not None:
                self.navigation[key] += 1
                self.windows[key[1]] += 1
            self.decisions += not _mandatory(offers)
            if not _mandatory(offers):
                for subject in management_subjects(self.action, obs, offers):
                    self.management[subject] += 1
                if self.action.kind in _REORDERS and offers.armies:
                    left, _ = c.army_slot(offers.armies, self.action.selection)
                    right, _ = c.army_slot(offers.armies, self.action.destination)
                    if left is not None and right is not None and left.subject == right.subject:
                        self.reorders[left.subject] += 1
        elif frame.kind == "event" and frame.event.kind in ("battle_start", "battle_complete", "hero_lost", "level_gained"):
            self._progress()
        elif frame.kind == "result" and self.action is not None and self.consumed:
            result = frame.result
            if self.tour and not result.accepted and self.tour_forced == _tour_key(self.action):
                self.tour_refused.add(self.tour_forced)
            if result.accepted:
                # Only a resolved player choice advances this cooldown. Changes
                # in the visible world may reset the separate navigation budget.
                self.town_reopen_blocked = (self.action.kind == "close" and result.status == "closed"
                                            and self.decision.offers.context.kind == "town")
                if self.tour and self.town_reopen_blocked:
                    town = self.decision.offers.context.subject
                    self.toured[town] = self.present[town] = _visitors(self.decision.observation, town)
                    self.tour_town, self.tour_opened = None, set()
            if (result.accepted and (result.status in ("built", "recruited", "hired", "upgraded")
                    or result.status == "capability_applied" and self.action.kind in
                        ("trade_resource", "buy_artifact", "choose_level_up", "build_boat"))):
                self._progress()
            if self.action.kind == "move_to" and result.status in ("no_route_known", "movement_limit", "hero_unavailable", "reached", "rejected"):
                hero = next((h for h in self.decision.observation.heroes if h.handle == self.action.subject), None)
                unchanged = (hero is not None and result.position in (None, hero.position)
                             and result.movement in (None, hero.movement))
                if unchanged and self.action_epoch == self.epoch:
                    self.failed_coordinates.add((self.action.subject, self.action.x, self.action.y))
        return None
