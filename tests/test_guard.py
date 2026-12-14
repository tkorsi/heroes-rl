"""The guard's daily budgets, set through its name. They change what a policy may sample."""
import pytest

from heroes.game import contract as c
from heroes.game import guard

SCHEMA = c.profile_for(c.EXPANDED_ENVIRONMENT)
TILES = tuple(c.Tile((x, y, 0), 1, 0, False, False) for y in range(3) for x in range(3))
MAP = c.Observation((3, 3, 1), TILES, (), (0,) * 7,
                    (c.Hero("object-0", (0, 0, 0), 900, 1500, False), c.Hero("object-1", (2, 2, 0), 900, 1500, False)),
                    (c.Town("object-2", (1, 1, 0)),), army_information=c.OWN_ARMY_INFORMATION,
                    own_armies=tuple(c.OwnArmy(subject, role, ()) for subject, role in (
                        ("object-0", "hero"), ("object-1", "hero"), ("object-2", "town_garrison"))))
OFFERS = c.Offers.from_observation(MAP, schema=SCHEMA.action_schema)


def action(kind, subject=None):
    return c.Action(kind, subject, schema=SCHEMA.action_schema)


class Seat:
    """A tracker fed the frames of a seat that is asked on the map and answers."""

    def __init__(self, name):
        self.tracker, self.frames, self.day = guard.Tracker(name), 0, 1

    def frame(self, kind, **payload):
        made = c.Frame("1", 0, self.frames, self.day, kind, schema=SCHEMA.history_schema, **payload)
        self.frames += 1
        return self.tracker.observe(made)

    def decide(self):
        return self.frame("decision", observation=MAP, offers=OFFERS, revision=self.frames)

    def answer(self, chosen):
        decision = self.frames - 1
        self.frame("submitted", action=chosen, decision_seq=decision)
        self.frame("consumed", consumer="engine", decision_seq=decision)


def test_the_standard_guard_keeps_its_name_and_other_budgets_are_part_of_the_name():
    assert guard.version() == guard.version(stack_moves=32) == guard.VERSION
    assert guard.budgets(guard.VERSION) == (32, None, None)
    name = guard.version(stack_moves=8, windows=6, decisions=40)
    assert name == guard.VERSION + "+stack-moves-8+windows-6+decisions-40"
    assert guard.budgets(name) == (8, 6, 40) and guard.budgets(guard.version(decisions=40)) == (32, None, 40)
    assert guard.Tracker(name).management_limit == 8 and guard.Tracker(None).version is None
    for bad in ("other-guard-v1", guard.VERSION + "+stack-moves-32", guard.VERSION + "+windows-0",
                guard.VERSION + "+decisions-40+windows-6", guard.VERSION + "+moves-3", guard.VERSION + "+windows-x",
                guard.VERSION + "+windows-6+windows-6"):
        with pytest.raises(ValueError, match="Unsupported interaction guard"):
            guard.Tracker(bad)
    with pytest.raises(ValueError):
        guard.version(windows=0)


def test_a_window_budget_closes_a_hero_for_the_day_and_no_other():
    seat = Seat(guard.version(windows=1))
    support = seat.decide()
    assert support.permits(action("open_hero", "object-0"), MAP, OFFERS) and not support.blocked_window_subjects
    seat.answer(action("open_hero", "object-0"))
    support = seat.decide()
    assert support.blocked_window_subjects == ("object-0",)
    assert not support.permits(action("open_hero", "object-0"), MAP, OFFERS)
    assert support.permits(action("open_hero", "object-1"), MAP, OFFERS)
    assert support.permits(action("open_town", "object-2"), MAP, OFFERS)
    assert support.permits(action("end_turn"), MAP, OFFERS)
    seat.answer(action("open_town", "object-2"))
    support = seat.decide()
    assert support.blocked_window_subjects == ("object-0", "object-2")
    assert not support.permits(action("open_hero", "object-0"), MAP, OFFERS)
    # The standard guard lets the hero be opened a second time, only not twice in a row.
    standard = Seat(guard.VERSION)
    for chosen in (action("open_hero", "object-0"), action("open_town", "object-2")):
        standard.decide()
        standard.answer(chosen)
    assert standard.decide().permits(action("open_hero", "object-0"), MAP, OFFERS)
    seat.day = 2
    assert seat.decide().permits(action("open_hero", "object-0"), MAP, OFFERS)


def test_past_the_decision_budget_a_seat_can_only_end_its_turn_until_the_next_day():
    seat = Seat(guard.version(decisions=2))
    for subject in ("object-0", "object-1"):
        support = seat.decide()
        assert not support.exhausted and support.permits(action("open_town", "object-2"), MAP, OFFERS)
        seat.answer(action("open_hero", subject))
    support = seat.decide()
    assert support.exhausted
    assert not support.permits(action("open_town", "object-2"), MAP, OFFERS)
    assert not support.permits(action("open_hero", "object-1"), MAP, OFFERS)
    assert support.permits(action("end_turn"), MAP, OFFERS)
    seat.answer(action("end_turn"))
    seat.day = 2
    support = seat.decide()
    assert not support.exhausted and support.permits(action("open_town", "object-2"), MAP, OFFERS)


# -- rules against steps that lead nowhere (journal, 2026-12-03) ------------------------------------------------------

def _rows(garrison, hero):
    def row(ref, role, subject, stacks, first, nonempty):
        slots = tuple(c.ArmySlot(f"army-slot-{first + index}", index, *(stacks.get(index) or (None, 0)))
                      for index in range(7))
        return c.ArmyView(ref, role, subject, nonempty, slots)
    return (row("army-0", "town_garrison", "town-0", garrison, 0, False),
            row("army-1", "visiting_hero", "hero-1", hero, 7, True))


def _town(panel, garrison=None, hero=None, buildings=()):
    """The seat's view with its town's window open: the overview with both armies, or the hall with ``buildings``."""
    garrison = {0: (0, 12), 1: (2, 5)} if garrison is None else garrison
    hero = {0: (1, 5)} if hero is None else hero
    tiles = tuple(c.Tile((x, y, 0), 1, 0, False, False) for y in range(4) for x in range(4))
    objects = (c.ObjectView("object-0", (1, 1, 0), 98, 0, "self"), c.ObjectView("object-1", (1, 1, 0), 34, 0, "self"))
    if panel == "overview":
        window = c.Window(c.Context("town", "town-0", "overview", None),
                          tuple(c.Stack(slot, *stack) for slot, stack in sorted(garrison.items())), faction=0,
                          town_panel=c.TownPanel("overview", controls=(c.PanelControl("hall", "panel-0"),)),
                          armies=_rows(garrison, hero), capability_controls=())
    else:
        window = c.Window(c.Context("town", "town-0", "hall", None), None,
                          town_panel=c.TownPanel("hall", buildings=buildings), armies=(), capability_controls=())
    observation = c.Observation((4, 4, 1), tiles, objects, (5000, 10, 10, 5, 5, 5, 5),
                                (c.Hero("hero-1", (1, 1, 0), 1500, 1500, False),), (c.Town("town-0", (1, 1, 0)),), window)
    return observation, c.Offers.from_observation(observation, schema=SCHEMA.action_schema)


class TownSeat(Seat):
    def decide_in(self, observation, offers, hero_threats=None):
        self.shown = (observation, offers)
        return self.frame("decision", observation=observation, offers=offers, revision=self.frames,
                          hero_threats=hero_threats)


def _swap(a, b):
    return c.Action("swap_stacks", "town-0", selection=f"army-slot-{a}", destination=f"army-slot-{b}",
                    schema=SCHEMA.action_schema)


def test_the_rules_are_part_of_the_guards_name_after_the_budgets():
    name = guard.version(stack_moves=8, reorders=2, useful_windows=True)
    assert name == guard.VERSION + "+stack-moves-8+reorders-2+useful-windows-1"
    assert guard.budgets(name) == (8, None, None) and guard.rules(name) == (2, True)
    assert guard.rules(guard.VERSION) == (None, False) and guard.rules(guard.version(windows=6)) == (None, False)
    assert guard.rules(guard.version(useful_windows=True)) == (None, True)
    tracker = guard.Tracker(name)
    assert tracker.reorder_limit == 2 and tracker.useful_windows and not guard.Tracker(guard.VERSION).useful_windows
    for bad in (guard.VERSION + "+reorders-0", guard.VERSION + "+useful-windows-2", guard.VERSION + "+useful-windows-0",
                guard.VERSION + "+useful-windows-1+reorders-2", guard.VERSION + "+reorders-2+windows-6"):
        with pytest.raises(ValueError, match="Unsupported interaction guard"):
            guard.Tracker(bad)
    with pytest.raises(ValueError):
        guard.version(reorders=0)


def test_with_useful_windows_a_building_is_opened_only_while_it_can_be_built():
    buildings = (c.BuildingChoice("building-0", "building.core.castle.dwellingLvl2.name", "allowed"),
                 c.BuildingChoice("building-1", "building.core.castle.dwellingLvl3.name", "no_resources"),
                 c.BuildingChoice("building-2", "building.core.castle.tavern.name", "already_present"))
    observation, offers = _town("hall", buildings=buildings)

    def opened(ref):
        return c.Action("open_building", "town-0", selection=ref, schema=SCHEMA.action_schema)

    standard = TownSeat(guard.VERSION).decide_in(observation, offers)
    assert all(standard.permits(opened(item.ref), observation, offers) for item in buildings)
    support = TownSeat(guard.version(useful_windows=True)).decide_in(observation, offers)
    assert support.useful_windows
    assert [support.permits(opened(item.ref), observation, offers) for item in buildings] == [True, False, False]
    assert support.permits(c.Action("back", "town-0", schema=SCHEMA.action_schema), observation, offers)


def test_swaps_inside_one_army_have_a_daily_number_and_moves_between_armies_do_not():
    observation, offers = _town("overview")
    inside, inside_again, across = _swap(0, 1), _swap(1, 2), _swap(0, 8)  # garrison slots 0-6, the hero's 7-13
    split = c.Action("split_stack", "town-0", selection="army-slot-0", destination="army-slot-3", count=1,
                     schema=SCHEMA.action_schema)
    merge_across = c.Action("merge_stacks", "town-0", selection="army-slot-0", destination="army-slot-8",
                            schema=SCHEMA.action_schema)
    seat = TownSeat(guard.version(reorders=1))
    support = seat.decide_in(observation, offers)
    assert support.blocked_reorders == () and support.permits(inside, observation, offers)
    assert support.permits(across, observation, offers)
    seat.answer(across)  # a move between the two armies is not a reorder
    support = seat.decide_in(observation, offers)
    assert support.blocked_reorders == () and support.permits(inside, observation, offers)
    seat.answer(inside)
    support = seat.decide_in(observation, offers)
    assert support.blocked_reorders == ("town-0",)
    assert not support.permits(inside_again, observation, offers)  # the garrison had its one swap today
    assert offers.permits(split) and not support.permits(split, observation, offers)  # a split inside it counts too
    assert support.permits(across, observation, offers)            # stacks still move to the hero and back
    assert support.permits(c.Action("close", schema=SCHEMA.action_schema), observation, offers)
    seat.day = 2
    assert seat.decide_in(observation, offers).permits(inside_again, observation, offers)
    # The standard guard counts no reorders.
    standard = TownSeat(guard.VERSION)
    standard.decide_in(observation, offers)
    standard.answer(inside)
    assert standard.decide_in(observation, offers).permits(inside_again, observation, offers)


def test_with_useful_windows_a_tavern_is_looked_through_only_while_a_hero_can_be_hired():
    def tavern(status):
        offers_ = (c.HeroRecruitChoice("hero-offer-0", 0, "hero.core.orrin.name"),
                   c.HeroRecruitChoice("hero-offer-1", 1, "hero.core.edric.name"))
        tiles = tuple(c.Tile((x, y, 0), 1, 0, False, False) for y in range(4) for x in range(4))
        objects = (c.ObjectView("object-0", (1, 1, 0), 98, 0, "self"),)
        panel = c.TownPanel("tavern", tavern=c.TavernPanel(offers_, "hero-offer-0", c.HeroRecruitDetails(1, 0, 0),
                                                            2500, status))
        window = c.Window(c.Context("town", "town-0", "tavern", None), None, town_panel=panel, armies=(),
                          capability_controls=())
        gold = 5 if status == "no_gold" else 5000  # the last of the seven resources
        observation = c.Observation((4, 4, 1), tiles, objects, (10, 10, 10, 5, 5, 5, gold), (),
                                    (c.Town("town-0", (1, 1, 0)),), window)
        return observation, c.Offers.from_observation(observation, schema=SCHEMA.action_schema)

    look = c.Action("select_hero", "town-0", selection="hero-offer-1", schema=SCHEMA.action_schema)
    for status, useful in (("no_gold", False), ("visitor_present", False), ("map_limit", False), ("allowed", True)):
        observation, offers = tavern(status)
        assert TownSeat(guard.VERSION).decide_in(observation, offers).permits(look, observation, offers)
        support = TownSeat(guard.version(useful_windows=True)).decide_in(observation, offers)
        assert support.permits(look, observation, offers) is useful
        assert support.permits(c.Action("back", "town-0", schema=SCHEMA.action_schema), observation, offers)


def test_a_hall_with_nothing_to_build_is_not_opened_again_until_something_changes():
    overview, overview_offers = _town("overview")
    hall, hall_offers = _town("hall", buildings=(
        c.BuildingChoice("building-1", "building.core.castle.dwellingLvl3.name", "no_resources"),))
    enter = c.Action("open_panel", "town-0", panel="hall", schema=SCHEMA.action_schema)
    for name, blocked in ((guard.version(useful_windows=True), True), (guard.VERSION, False)):
        seat = TownSeat(name)
        assert seat.decide_in(overview, overview_offers).permits(enter, overview, overview_offers)
        seat.answer(enter)
        seat.decide_in(hall, hall_offers)  # the hall is open and offers nothing that can be built
        seat.answer(c.Action("back", "town-0", schema=SCHEMA.action_schema))
        support = seat.decide_in(overview, overview_offers)
        assert support.permits(enter, overview, overview_offers) is not blocked
        seat.day = 2  # a new day: the town may have what a building needs
        assert seat.decide_in(overview, overview_offers).permits(enter, overview, overview_offers)


TOUR = guard.version(reorders=2, useful_windows=True, tour=True)


def _tour_map(hero_at=(0, 0, 0)):
    """The map with one own town, town-0 at (1, 1), and one hero, hero-1, at ``hero_at``."""
    tiles = tuple(c.Tile((x, y, 0), 1, 0, False, False) for y in range(4) for x in range(4))
    objects = (c.ObjectView("object-0", (1, 1, 0), 98, 0, "self"),)
    observation = c.Observation((4, 4, 1), tiles, objects, (5000, 10, 10, 5, 5, 5, 5),
                                (c.Hero("hero-1", hero_at, 1500, 1500, False),), (c.Town("town-0", (1, 1, 0)),),
                                army_information=c.OWN_ARMY_INFORMATION,
                                own_armies=(c.OwnArmy("hero-1", "hero", ()), c.OwnArmy("town-0", "town_garrison", ())))
    return observation, c.Offers.from_observation(observation, schema=SCHEMA.action_schema)


def _tour_overview():
    """town-0's overview with a hall, two recruitment panels and a tavern; hero-1 visits with one stack."""
    observation, _ = _town("overview")
    controls = (c.PanelControl("hall", "panel-0"), c.PanelControl("recruitment", "panel-1"),
                c.PanelControl("recruitment", "panel-2"), c.PanelControl("tavern", "panel-3"))
    window = c.Window(observation.window.context, observation.window.army, faction=0,
                      town_panel=c.TownPanel("overview", controls=controls), armies=observation.window.armies,
                      capability_controls=())
    observation = c.Observation(observation.size, observation.tiles, observation.objects, observation.resources,
                                observation.heroes, observation.towns, window)
    return observation, c.Offers.from_observation(observation, schema=SCHEMA.action_schema)


def _building(status):
    details = c.BuildingDetails("building-0", "building.core.castle.dwellingLvl2.name",
                                "building.core.castle.dwellingLvl2.description", status, (0, 0, 0, 0, 0, 0, 1000))
    observation, _ = _town("hall")
    window = c.Window(c.Context("town", "town-0", "building", "building-0"), None,
                      town_panel=c.TownPanel("building", building=details), armies=(), capability_controls=())
    observation = c.Observation(observation.size, observation.tiles, observation.objects, observation.resources,
                                observation.heroes, observation.towns, window)
    return observation, c.Offers.from_observation(observation, schema=SCHEMA.action_schema)


def _do(kind, subject=None, **values):
    return c.Action(kind, subject, schema=SCHEMA.action_schema, **values)


def test_the_tour_is_a_rule_of_the_guards_name_and_both_kinds_of_seat_play_it():
    assert TOUR == guard.VERSION + "+reorders-2+useful-windows-1+tour-1"
    assert guard.tour(TOUR) and not guard.tour(guard.VERSION) and not guard.tour(None)
    assert guard.rules(TOUR) == (2, True) and guard.budgets(TOUR) == (32, None, None)
    assert guard.version(tour=True) == guard.VERSION + "+tour-1" and guard.Tracker(TOUR).tour
    for bad in (guard.VERSION + "+tour-0", guard.VERSION + "+tour-2", guard.VERSION + "+tour-1+useful-windows-1"):
        with pytest.raises(ValueError, match="Unsupported interaction guard"):
            guard.Tracker(bad)
    from heroes.model import native
    # The native seats' tracker is given the rule with the budgets: (stack moves, windows, decisions, reorders,
    # useful windows, tour, targets, restless, fights, towns).
    assert native.guard_settings(TOUR) == (32, -1, -1, 2, True, True, False, 0, 0, 0)
    assert native.guard_settings(guard.VERSION) == (32, -1, -1, -1, False, False, False, 0, 0, 0)
    assert native.guard_settings(None) is None
    with pytest.raises(ValueError, match="Unsupported interaction guard"):
        native.seat(None, None, None, 1, guard.VERSION + "+tour-2", False)


def test_the_tour_walks_each_town_once_a_day_and_leaves_the_policy_what_the_windows_offer():
    seat = TownSeat(TOUR)
    on_map, map_offers = _tour_map()
    support = seat.decide_in(on_map, map_offers)
    enter = _do("open_town", "town-0")
    assert support.tour_step == ("open_town", "town-0", "", "")
    assert support.permits(enter, on_map, map_offers)
    assert not support.permits(_do("end_turn"), on_map, map_offers)
    assert not support.permits(_do("move_to", "hero-1", x=0, y=1), on_map, map_offers)
    seat.answer(enter)
    overview, offers = _tour_overview()
    steps = []
    for panel, selection in (("hall", None), ("recruitment", "panel-1"), ("recruitment", "panel-2"), ("tavern", None)):
        support = seat.decide_in(overview, offers)
        chosen = _do("open_panel", "town-0", panel=panel, selection=selection)
        steps.append(support.tour_step)
        assert support.permits(chosen, overview, offers)
        assert not support.permits(_do("close"), overview, offers)  # the walk goes on first
        seat.answer(chosen)
    assert steps == [("open_panel", "town-0", "hall", ""), ("open_panel", "town-0", "recruitment", "panel-1"),
                     ("open_panel", "town-0", "recruitment", "panel-2"), ("open_panel", "town-0", "tavern", "")]
    assert seat.tracker.tour_steps == 5  # the town opened, then its four panels
    # The walk is over: the policy closes the town or moves stacks between the garrison and the hero.
    support = seat.decide_in(overview, offers)
    assert support.tour_step is None and support.permits(_do("close"), overview, offers)
    assert support.permits(_swap(0, 8), overview, offers)          # garrison to the hero
    assert not support.permits(_swap(0, 1), overview, offers)      # one army reordered
    assert not support.permits(_do("open_stack", "town-0", selection="army-slot-0"), overview, offers)
    assert not support.permits(_do("open_panel", "town-0", panel="hall"), overview, offers)
    seat.answer(_do("close"))
    seat.frame("result", result=c.Result("closed", True), decision_seq=seat.frames - 3)
    # Back on the map the town has been walked today: the policy moves its hero or ends its turn.
    support = seat.decide_in(on_map, map_offers)
    assert support.tour_step is None
    assert support.permits(_do("end_turn"), on_map, map_offers)
    assert support.permits(_do("move_to", "hero-1", x=0, y=1), on_map, map_offers)
    assert not support.permits(enter, on_map, map_offers) and not support.permits(_do("open_hero", "hero-1"),
                                                                                    on_map, map_offers)
    # A hero arriving in the town has it walked again; so does the next day.
    arrived, arrived_offers = _tour_map(hero_at=(1, 1, 0))
    assert seat.decide_in(arrived, arrived_offers).tour_step == ("open_town", "town-0", "", "")
    seat.day = 2
    assert seat.decide_in(on_map, map_offers).tour_step == ("open_town", "town-0", "", "")


def test_in_the_tour_a_building_the_policy_opened_is_built_and_the_panels_offer_only_their_choices():
    for status, step in (("allowed", ("construct", "town-0", "", "building-0")), ("no_resources", ("back", "town-0", "", ""))):
        seat = TownSeat(TOUR)
        observation, offers = _building(status)
        support = seat.decide_in(observation, offers)
        assert support.tour_step == step
        assert support.permits(_do("back", "town-0"), observation, offers) is (status != "allowed")
    buildings = (c.BuildingChoice("building-0", "building.core.castle.dwellingLvl2.name", "allowed"),
                 c.BuildingChoice("building-1", "building.core.castle.dwellingLvl3.name", "no_resources"))
    hall, hall_offers = _town("hall", buildings=buildings)
    support = TownSeat(TOUR).decide_in(hall, hall_offers)
    assert support.tour_step is None
    assert support.permits(_do("open_building", "town-0", selection="building-0"), hall, hall_offers)
    assert not support.permits(_do("open_building", "town-0", selection="building-1"), hall, hall_offers)
    assert support.permits(_do("back", "town-0"), hall, hall_offers)


def test_a_town_whose_window_does_not_stay_open_is_walked_a_bounded_number_of_times_and_a_refused_step_once():
    seat = TownSeat(TOUR)
    on_map, offers = _tour_map()
    for _ in range(guard.TOUR_LIMIT):
        support = seat.decide_in(on_map, offers)
        assert support.tour_step == ("open_town", "town-0", "", "")
        seat.answer(_do("open_town", "town-0"))
        seat.frame("result", result=c.Result("opened", True), decision_seq=seat.frames - 3)
    support = seat.decide_in(on_map, offers)  # the map again: the engine closed the window each time
    assert support.tour_step is None and support.permits(_do("end_turn"), on_map, offers)
    seat.day = 2
    assert seat.decide_in(on_map, offers).tour_step == ("open_town", "town-0", "", "")
    seat.answer(_do("open_town", "town-0"))
    seat.frame("result", result=c.Result("rejected", False), decision_seq=seat.frames - 3)
    support = seat.decide_in(on_map, offers)
    assert support.tour_step is None and support.permits(_do("end_turn"), on_map, offers)
    # A refused construct is left to the policy, whose exact repeat the guard already excludes.
    seat = TownSeat(TOUR)
    building, building_offers = _building("allowed")
    assert seat.decide_in(building, building_offers).tour_step == ("construct", "town-0", "", "building-0")
    seat.answer(_do("construct", "town-0", selection="building-0"))
    seat.frame("result", result=c.Result("rejected", False), decision_seq=seat.frames - 3)
    support = seat.decide_in(building, building_offers)
    assert support.tour_step is None and support.permits(_do("back", "town-0"), building, building_offers)
    assert not support.permits(_do("construct", "town-0", selection="building-0"), building, building_offers)


def test_the_walk_skips_a_hall_the_useful_windows_rule_saw_empty():
    seat = TownSeat(TOUR)
    overview, offers = _tour_overview()
    assert seat.decide_in(overview, offers).tour_step == ("open_panel", "town-0", "hall", "")
    seat.answer(_do("open_panel", "town-0", panel="hall"))
    seat.frame("result", result=c.Result("opened", True), decision_seq=seat.frames - 3)
    empty, empty_offers = _town("hall", buildings=(
        c.BuildingChoice("building-1", "building.core.castle.dwellingLvl3.name", "no_resources"),))
    support = seat.decide_in(empty, empty_offers)
    assert support.tour_step is None and support.permits(_do("back", "town-0"), empty, empty_offers)
    seat.answer(_do("back", "town-0"))
    seat.frame("result", result=c.Result("opened", True), decision_seq=seat.frames - 3)
    assert seat.decide_in(overview, offers).tour_step == ("open_panel", "town-0", "recruitment", "panel-1")
    # The town is walked again the same day (a hero arrived): its hall, seen empty, is not opened again.
    seat.tracker.tour_town = None
    assert seat.decide_in(overview, offers).tour_step == ("open_panel", "town-0", "recruitment", "panel-1")


TARGETS = guard.version(reorders=2, useful_windows=True, tour=True, targets=True)


def _targets_map(boat=False):
    """An 8 by 8 map of which the 5 by 5 corner x, y < 5 is revealed: grass, but for a blocked tile at (2, 4), water
    at (4, 0) and rock at (4, 1). hero-1 stands at (0, 0), or in a boat at (4, 0); hero-2 at (2, 2). Visible objects:
    both heroes, the own town at (1, 1), a resource pile at (3, 2) and a neutral stack at (0, 3)."""
    terrain = {(4, 0): guard.WATER_TERRAIN, (4, 1): guard.ROCK_TERRAIN}
    tiles = tuple(c.Tile((x, y, 0), terrain.get((x, y), 2), 0, (x, y) == (2, 4), False)
                  for y in range(5) for x in range(5))
    first = (4, 0, 0) if boat else (0, 0, 0)
    objects = (c.ObjectView("object-0", first, 34, 0, "self"), c.ObjectView("object-1", (2, 2, 0), 34, 1, "self"),
               c.ObjectView("object-2", (1, 1, 0), 98, 0, "self"), c.ObjectView("object-3", (3, 2, 0), 79, 0, "neutral"),
               c.ObjectView("object-4", (0, 3, 0), 54, 7, "neutral"))
    observation = c.Observation((8, 8, 1), tiles, objects, (5000, 10, 10, 5, 5, 5, 5),
                                (c.Hero("hero-1", first, 1500, 1500, False), c.Hero("hero-2", (2, 2, 0), 1500, 1500, False)),
                                (c.Town("town-0", (1, 1, 0)),), army_information=c.OWN_ARMY_INFORMATION,
                                own_armies=(c.OwnArmy("hero-1", "hero", ()), c.OwnArmy("hero-2", "hero", ()),
                                            c.OwnArmy("town-0", "town_garrison", ())))
    return observation, c.Offers.from_observation(observation, schema=SCHEMA.action_schema)


def test_the_targets_rule_is_part_of_the_guards_name_and_both_kinds_of_seat_play_it():
    assert TARGETS == guard.VERSION + "+reorders-2+useful-windows-1+tour-1+targets-1"
    assert guard.targets(TARGETS) and guard.tour(TARGETS) and guard.rules(TARGETS) == (2, True)
    assert guard.version(targets=True) == guard.VERSION + "+targets-1"
    assert guard.targets(guard.version(targets=True)) and not guard.tour(guard.version(targets=True))
    assert not guard.targets(TOUR) and not guard.targets(guard.VERSION) and not guard.targets(None)
    assert not hasattr(guard, "python_only")  # no rule is the Python seats' alone any more
    assert guard.Tracker(TARGETS).targets and not guard.Tracker(TOUR).targets
    for bad in (guard.VERSION + "+targets-0", guard.VERSION + "+targets-2", guard.VERSION + "+targets-1+tour-1"):
        with pytest.raises(ValueError, match="Unsupported interaction guard"):
            guard.Tracker(bad)
    from heroes.model import native
    assert native.guard_settings(TARGETS) == (32, -1, -1, 2, True, True, True, 0, 0, 0)
    assert native.guard_settings(guard.version(targets=True)) == (32, -1, -1, -1, False, False, True, 0, 0, 0)


def test_with_the_targets_rule_a_hero_goes_only_to_visible_objects_and_the_frontier():
    observation, offers = _targets_map()
    hero = observation.heroes[0]
    # The frontier: open land tiles next to a tile of the map not revealed (x or y of 5). The map's own edge at
    # x or y of 0 is no frontier, nor are the blocked tile, the water and the rock.
    frontier = {(0, 4), (1, 4), (3, 4), (4, 4), (4, 2), (4, 3)}
    objects = {(1, 1), (3, 2), (0, 3)}  # the town, the pile and the stack; not the seat's own heroes
    assert guard._targets(observation, hero) == frontier | objects
    assert guard._targets(observation, None) == frozenset()
    support = TownSeat(guard.version(targets=True)).decide_in(observation, offers)
    assert support.targets
    allowed = {(x, y) for x in range(5) for y in range(5)
               if support.permits(_do("move_to", "hero-1", x=x, y=y), observation, offers)}
    assert allowed == frontier | objects
    width = observation.size[0]
    assert sorted(support.movement_coordinates("hero-1", observation, offers)) == sorted(
        y * width + x for x, y in frontier | objects)
    # hero-2 may go to hero-1's tile no more than hero-1 to hero-2's; it is not sent to its own tile either.
    allowed = {(x, y) for x in range(5) for y in range(5)
               if support.permits(_do("move_to", "hero-2", x=x, y=y), observation, offers)}
    assert allowed == frontier | objects
    # Without the rule every revealed tile but the hero's own is a target.
    support = TownSeat(guard.VERSION).decide_in(observation, offers)
    assert not support.targets
    assert {(x, y) for x in range(5) for y in range(5)
            if support.permits(_do("move_to", "hero-1", x=x, y=y), observation, offers)} == {
        (x, y) for x in range(5) for y in range(5)} - {(0, 0)}


def test_with_the_targets_rule_a_hero_in_a_boat_goes_to_the_frontier_of_the_water():
    observation, offers = _targets_map(boat=True)
    boat, walker = observation.heroes
    objects = {(1, 1), (3, 2), (0, 3)}
    assert guard._targets(observation, boat) == objects | {(4, 0)}  # the one water tile, the boat's own
    assert guard._targets(observation, walker) == objects | {(0, 4), (1, 4), (3, 4), (4, 4), (4, 2), (4, 3)}
    # The frontier is cached per tile tuple, level and terrain; a later map revealed further has its own.
    tiles = tuple(c.Tile((x, y, 0), 2, 0, False, False) for y in range(8) for x in range(8))
    revealed = c.Observation((8, 8, 1), tiles, (), observation.resources, (c.Hero("hero-1", (0, 0, 0), 1500, 1500, False),),
                             (), army_information=c.OWN_ARMY_INFORMATION, own_armies=(c.OwnArmy("hero-1", "hero", ()),))
    assert guard._targets(revealed, revealed.heroes[0]) == frozenset()  # all revealed, nothing visible: nowhere


RESTLESS = guard.version(reorders=2, useful_windows=True, tour=True, targets=True, restless=True)


def test_the_restless_rule_is_part_of_the_guards_name_and_both_kinds_of_seat_play_it():
    assert RESTLESS == guard.VERSION + "+reorders-2+useful-windows-1+tour-1+targets-1+restless-1"
    assert guard.restless(RESTLESS) and guard.targets(RESTLESS) and guard.tour(RESTLESS)
    assert guard.version(restless=True) == guard.VERSION + "+restless-1"
    assert guard.restless(guard.version(restless=True)) and not guard.targets(guard.version(restless=True))
    assert not guard.restless(TARGETS) and not guard.restless(guard.VERSION) and not guard.restless(None)
    assert guard.Tracker(RESTLESS).restless and not guard.Tracker(TARGETS).restless
    for bad in (guard.VERSION + "+restless-0", guard.VERSION + "+restless-3", guard.VERSION + "+restless-1+targets-1"):
        with pytest.raises(ValueError, match="Unsupported interaction guard"):
            guard.Tracker(bad)
    from heroes.model import native
    assert native.guard_settings(RESTLESS) == (32, -1, -1, 2, True, True, True, 1, 0, 0)
    assert native.guard_settings(guard.version(restless=True)) == (32, -1, -1, -1, False, False, False, 1, 0, 0)


def test_with_the_restless_rule_a_seat_ends_its_turn_only_once_each_hero_tried_a_move_that_day():
    observation, offers = _targets_map()
    end = _do("end_turn")
    seat = TownSeat(guard.version(targets=True, restless=True))
    support = seat.decide_in(observation, offers)
    assert support.restless_heroes == ("hero-1", "hero-2")
    assert not support.permits(end, observation, offers)
    assert support.permits(_do("move_to", "hero-1", x=3, y=2), observation, offers)
    seat.answer(_do("move_to", "hero-1", x=3, y=2))
    support = seat.decide_in(observation, offers)
    assert support.restless_heroes == ("hero-2",) and not support.permits(end, observation, offers)
    # A move counts once the engine consumed it, whatever its result: hero-2's is refused and the seat may stop.
    seat.answer(_do("move_to", "hero-2", x=0, y=3))
    seat.frame("result", result=c.Result("rejected", False), decision_seq=seat.frames - 3)
    support = seat.decide_in(observation, offers)
    assert support.restless_heroes == () and support.permits(end, observation, offers)
    # Each new day every hero must try again.
    seat.day = 2
    support = seat.decide_in(observation, offers)
    assert support.restless_heroes == ("hero-1", "hero-2") and not support.permits(end, observation, offers)
    # Without the rule the seat may end its turn at once.
    support = TownSeat(guard.version(targets=True)).decide_in(observation, offers)
    assert support.restless_heroes == () and support.permits(end, observation, offers)


def test_the_restless_rule_never_holds_a_seat_that_has_nowhere_to_send_a_hero_or_no_decision_left():
    end = _do("end_turn")
    # Everything revealed and nothing visible: under the targets rule hero-1 has no target, so it does not hold the
    # seat. hero-2 has no movement left and hero-3 stands in a garrison: neither is restless.
    tiles = tuple(c.Tile((x, y, 0), 2, 0, False, False) for y in range(8) for x in range(8))
    heroes = (c.Hero("hero-1", (0, 0, 0), 1500, 1500, False), c.Hero("hero-2", (3, 3, 0), 0, 1500, False),
              c.Hero("hero-3", (5, 5, 0), 1500, 1500, True))
    nowhere = c.Observation((8, 8, 1), tiles, (), (5000, 10, 10, 5, 5, 5, 5), heroes, (),
                            army_information=c.OWN_ARMY_INFORMATION,
                            own_armies=tuple(c.OwnArmy(hero.handle, "hero", ()) for hero in heroes))
    nowhere_offers = c.Offers.from_observation(nowhere, schema=SCHEMA.action_schema)
    support = TownSeat(guard.version(targets=True, restless=True)).decide_in(nowhere, nowhere_offers)
    assert support.restless_heroes == ("hero-1",) and support.permits(end, nowhere, nowhere_offers)
    # Past the seat's daily decision budget it may end its turn although a hero has not tried a move.
    observation, offers = _targets_map()
    seat = TownSeat(guard.version(decisions=1, targets=True, restless=True))
    seat.decide_in(observation, offers)
    seat.answer(_do("move_to", "hero-1", x=3, y=2))
    support = seat.decide_in(observation, offers)
    assert support.exhausted and support.restless_heroes == ("hero-2",) and support.permits(end, observation, offers)


def _defended_map(enemy=True):
    """A 5 by 5 map, all revealed: hero-1 in the own town at (1, 1), hero-2 at (3, 3), a resource pile at (4, 0) and,
    with ``enemy``, an enemy hero in view at (4, 4)."""
    tiles = tuple(c.Tile((x, y, 0), 2, 0, False, False) for y in range(5) for x in range(5))
    objects = (c.ObjectView("object-2", (1, 1, 0), 98, 0, "self"), c.ObjectView("object-3", (4, 0, 0), 79, 0, "neutral"))
    if enemy:
        objects += (c.ObjectView("object-4", (4, 4, 0), 34, 2, "opponent"),)
    heroes = (c.Hero("hero-1", (1, 1, 0), 1500, 1500, False), c.Hero("hero-2", (3, 3, 0), 1500, 1500, False))
    observation = c.Observation((5, 5, 1), tiles, objects, (5000, 10, 10, 5, 5, 5, 5), heroes,
                                (c.Town("town-0", (1, 1, 0)),), army_information=c.OWN_ARMY_INFORMATION,
                                own_armies=(c.OwnArmy("hero-1", "hero", ()), c.OwnArmy("hero-2", "hero", ()),
                                            c.OwnArmy("town-0", "town_garrison", ())))
    return observation, c.Offers.from_observation(observation, schema=SCHEMA.action_schema)


def test_the_restless_rule_has_a_second_form_named_by_its_number():
    name = guard.version(restless=2)
    assert name == guard.VERSION + "+restless-2" and guard.restless(name) == 2
    from heroes.model import native
    assert native.guard_settings(name) == (32, -1, -1, -1, False, False, False, 2, 0, 0)  # the form, for the native seats too
    assert guard.version(restless=True) == guard.version(restless=1) == guard.VERSION + "+restless-1"
    assert guard.restless(RESTLESS) == 1 and guard.restless(guard.VERSION) == 0 and guard.restless(None) == 0
    assert guard.Tracker(name).restless == 2
    with pytest.raises(ValueError, match="Unsupported interaction guard"):
        guard.Tracker(guard.VERSION + "+restless-3")
    for bad in (3, 1.0, "2"):
        with pytest.raises(ValueError, match="forms 1 and 2"):
            guard.version(restless=bad)
    import argparse
    from heroes.__main__ import _config
    for form in (1, 2):
        assert _config(argparse.Namespace(restless=form)).guard == guard.version(restless=form)


def test_in_the_second_form_a_hero_may_hold_its_town_while_an_enemy_hero_is_in_view():
    end = _do("end_turn")
    threatened, threatened_offers = _defended_map(enemy=True)
    quiet, quiet_offers = _defended_map(enemy=False)
    seat = TownSeat(guard.version(restless=2))
    # hero-1 stands in its town with an enemy hero in view and need not move; hero-2, in the field, must.
    support = seat.decide_in(threatened, threatened_offers)
    assert support.restless_heroes == ("hero-2",) and not support.permits(end, threatened, threatened_offers)
    assert support.permits(_do("move_to", "hero-1", x=4, y=0), threatened, threatened_offers)  # it still may go
    seat.answer(_do("move_to", "hero-2", x=4, y=0))
    support = seat.decide_in(threatened, threatened_offers)
    assert support.restless_heroes == () and support.permits(end, threatened, threatened_offers)
    # With no enemy hero in view the defender must try a move as well.
    support = seat.decide_in(quiet, quiet_offers)
    assert support.restless_heroes == ("hero-1",) and not support.permits(end, quiet, quiet_offers)
    # In the first form an enemy hero in view changes nothing.
    support = TownSeat(guard.version(restless=1)).decide_in(threatened, threatened_offers)
    assert support.restless_heroes == ("hero-1", "hero-2") and not support.permits(end, threatened, threatened_offers)


FIGHTS = guard.version(reorders=2, useful_windows=True, tour=True, targets=True, restless=2, fights=8)


# The levels of _fights_map's stack against its heroes, as a decision carries them.
LEVELS = (("object-2", "hero-1", 9), ("object-2", "hero-2", 5))


def _fights_map(far_pile=True):
    """A 9 by 9 map, all revealed: hero-1 at (0, 0), hero-2 at (8, 8), a neutral stack at (4, 4) (its levels against
    them are ``LEVELS``), a resource pile at (5, 5) beside it and, with ``far_pile``, another at (8, 0)."""
    tiles = tuple(c.Tile((x, y, 0), 2, 0, False, False) for y in range(9) for x in range(9))
    objects = (c.ObjectView("object-0", (0, 0, 0), 34, 0, "self"), c.ObjectView("object-1", (8, 8, 0), 34, 1, "self"),
               c.ObjectView("object-2", (4, 4, 0), 54, 7, "neutral"), c.ObjectView("object-3", (5, 5, 0), 79, 0, "neutral"))
    if far_pile:
        objects += (c.ObjectView("object-4", (8, 0, 0), 79, 1, "neutral"),)
    heroes = (c.Hero("hero-1", (0, 0, 0), 1500, 1500, False), c.Hero("hero-2", (8, 8, 0), 1500, 1500, False))
    observation = c.Observation((9, 9, 1), tiles, objects, (5000, 10, 10, 5, 5, 5, 5), heroes, (),
                                army_information=c.OWN_ARMY_INFORMATION,
                                own_armies=tuple(c.OwnArmy(hero.handle, "hero", ()) for hero in heroes))
    return observation, c.Offers.from_observation(observation, schema=SCHEMA.action_schema)


def _decision(observation, offers, levels=LEVELS):
    return c.Frame("1", 0, 0, 1, "decision", observation=observation, offers=offers, revision=0, hero_threats=levels,
                   schema=SCHEMA.history_schema)


def _allowed(support, observation, offers, hero):
    width, height, _ = observation.size
    return {(x, y) for x in range(width) for y in range(height)
            if support.permits(_do("move_to", hero, x=x, y=y), observation, offers)}


def test_the_fights_rule_is_part_of_the_guards_name_with_its_level_and_both_kinds_of_seat_play_it():
    assert FIGHTS == guard.VERSION + "+reorders-2+useful-windows-1+tour-1+targets-1+restless-2+fights-8"
    assert guard.fights(FIGHTS) == 8 and guard.restless(FIGHTS) == 2 and guard.targets(FIGHTS)
    name = guard.version(fights=12)
    assert name == guard.VERSION + "+fights-12" and guard.fights(name) == 12
    assert not guard.targets(name) and not guard.restless(name)
    assert guard.fights(RESTLESS) == 0 and guard.fights(guard.VERSION) == 0 and guard.fights(None) == 0
    assert guard.Tracker(FIGHTS).fights == 8 and guard.Tracker(RESTLESS).fights == 0
    for bad in (guard.VERSION + "+fights-1", guard.VERSION + "+fights-13", guard.VERSION + "+fights-x",
                guard.VERSION + "+fights-8+restless-2"):
        with pytest.raises(ValueError, match="Unsupported interaction guard"):
            guard.Tracker(bad)
    for bad in (1, 13, True, 8.0, "8"):
        with pytest.raises(ValueError, match="threat level from 2 to 12"):
            guard.version(fights=bad)
    from heroes.model import native
    assert native.guard_settings(FIGHTS) == (32, -1, -1, 2, True, True, True, 2, 8, 0)
    assert native.guard_settings(guard.version(fights=8)) == (32, -1, -1, -1, False, False, False, 0, 8, 0)
    import argparse
    from heroes.__main__ import _config
    configured = _config(argparse.Namespace(fights=8))
    assert configured.guard == guard.version(fights=8) and configured.engine().hero_threats
    assert not _config(argparse.Namespace(restless=2)).engine().hero_threats  # the engine sends them for the rule only


def test_with_the_fights_rule_a_hero_is_not_moved_onto_or_beside_a_stack_too_strong_for_it():
    observation, offers = _fights_map()
    hero_1, hero_2 = observation.heroes
    beside = {(x, y) for x in (3, 4, 5) for y in (3, 4, 5)}
    decision = _decision(observation, offers)
    assert guard._hopeless(decision, hero_1, 8) == frozenset(beside)
    assert guard._hopeless(decision, hero_1, 9) == frozenset(beside)  # level 9 is 9 or more
    assert guard._hopeless(decision, hero_1, 10) == frozenset()
    assert guard._hopeless(decision, hero_2, 8) == frozenset() and guard._hopeless(decision, hero_2, 5)
    # A level for a stack out of view, or on another level of the map, refuses nothing.
    assert guard._hopeless(_decision(observation, offers, (("object-9", "hero-1", 12),)), hero_1, 8) == frozenset()
    underground = c.Hero("hero-1", (0, 0, 1), 1500, 1500, False)
    assert guard._hopeless(decision, underground, 8) == frozenset()
    # Under the targets rule the stack and the pile beside it are hero-1's targets no more; hero-2 may go to either.
    support = TownSeat(guard.version(targets=True, fights=8)).decide_in(observation, offers, LEVELS)
    assert dict(support.hopeless) == {"hero-1": frozenset(beside), "hero-2": frozenset()}
    assert _allowed(support, observation, offers, "hero-1") == {(8, 0)}
    assert _allowed(support, observation, offers, "hero-2") == {(4, 4), (5, 5), (8, 0)}
    width = observation.size[0]
    assert list(support.movement_coordinates("hero-1", observation, offers)) == [8]
    # Without the targets rule every other revealed tile stays a target.
    support = TownSeat(guard.version(fights=8)).decide_in(observation, offers, LEVELS)
    revealed = {(x, y) for x in range(9) for y in range(9)}
    assert _allowed(support, observation, offers, "hero-1") == revealed - beside - {(0, 0)}
    assert _allowed(support, observation, offers, "hero-2") == revealed - {(8, 8)}
    assert len(list(support.movement_coordinates("hero-1", observation, offers))) == width * 9 - 9 - 1
    # Without the rule, or at a decision sent without levels, nothing is refused.
    support = TownSeat(guard.version(targets=True)).decide_in(observation, offers, LEVELS)
    assert support.hopeless == () and _allowed(support, observation, offers, "hero-1") == {(4, 4), (5, 5), (8, 0)}
    support = TownSeat(guard.version(targets=True, fights=8)).decide_in(observation, offers)
    assert _allowed(support, observation, offers, "hero-1") == {(4, 4), (5, 5), (8, 0)}


TOWNS = guard.version(reorders=2, useful_windows=True, tour=True, targets=True, restless=2, fights=8, towns=8)
# _fights_map's levels, and those of a neutral town at (6, 2) and of the opponent's town at (2, 6).
SIEGES = LEVELS + (("object-5", "hero-1", 12), ("object-5", "hero-2", 7), ("object-6", "hero-1", 12))


def _towns_map():
    """_fights_map's with a neutral town's gate at (6, 2) and the opponent's town's at (2, 6)."""
    import dataclasses
    observation, _ = _fights_map()
    observation = dataclasses.replace(observation, objects=observation.objects + (
        c.ObjectView("object-5", (6, 2, 0), 98, 0, "neutral"), c.ObjectView("object-6", (2, 6, 0), 98, 1, "opponent")))
    return observation, c.Offers.from_observation(observation, schema=SCHEMA.action_schema)


def test_the_towns_rule_is_part_of_the_guards_name_with_its_level_and_both_kinds_of_seat_play_it():
    assert TOWNS == FIGHTS + "+towns-8"
    assert guard.towns(TOWNS) == 8 and guard.fights(TOWNS) == 8 and guard.restless(TOWNS) == 2
    assert guard.towns(FIGHTS) == 0 and guard.towns(guard.VERSION) == 0 and guard.towns(None) == 0
    name = guard.version(towns=9)
    assert name == guard.VERSION + "+towns-9" and guard.towns(name) == 9
    assert guard.fights(name) == 0
    assert guard.Tracker(TOWNS).towns == 8 and guard.Tracker(FIGHTS).towns == 0
    for bad in (guard.VERSION + "+towns-1", guard.VERSION + "+towns-13", guard.VERSION + "+towns-8+fights-8"):
        with pytest.raises(ValueError, match="Unsupported interaction guard"):
            guard.Tracker(bad)
    for bad in (1, 13, True, 8.0, "8"):
        with pytest.raises(ValueError, match="towns rule takes a threat level from 2 to 12"):
            guard.version(towns=bad)
    from heroes.model import native
    assert native.guard_settings(name) == (32, -1, -1, -1, False, False, False, 0, 0, 9)
    assert native.guard_settings(TOWNS) == (32, -1, -1, 2, True, True, True, 2, 8, 8)
    import argparse
    from heroes.__main__ import _config
    configured = _config(argparse.Namespace(towns=8))
    assert configured.guard == guard.version(towns=8)
    assert configured.engine().town_threats and not configured.engine().hero_threats  # each level for its own rule
    both = _config(argparse.Namespace(fights=8, towns=8)).engine()
    assert both.hero_threats and both.town_threats
    assert not _config(argparse.Namespace(fights=8)).engine().town_threats


def test_with_the_towns_rule_a_hero_is_not_moved_onto_a_neutral_town_too_strong_for_it():
    observation, offers = _towns_map()
    hero_1, hero_2 = observation.heroes
    beside = frozenset((x, y) for x in (3, 4, 5) for y in (3, 4, 5))
    decision = _decision(observation, offers, SIEGES)
    # The gate alone, and only the neutral town's: the opponent's town is no neutral town, whatever its level.
    assert guard._hopeless(decision, hero_1, 0, 8) == frozenset({(6, 2)})
    assert guard._hopeless(decision, hero_1, 8, 8) == beside | {(6, 2)}
    assert guard._hopeless(decision, hero_1, 8) == beside  # the fights rule alone leaves the towns alone
    assert guard._hopeless(decision, hero_2, 0, 8) == frozenset()
    assert guard._hopeless(decision, hero_2, 0, 7) == frozenset({(6, 2)})  # level 7 is 7 or more
    underground = c.Hero("hero-1", (0, 0, 1), 1500, 1500, False)
    assert guard._hopeless(decision, underground, 0, 8) == frozenset()
    # A level for a town out of view refuses nothing.
    assert guard._hopeless(_decision(observation, offers, (("object-9", "hero-1", 12),)), hero_1, 0, 8) == frozenset()
    support = TownSeat(guard.version(towns=8)).decide_in(observation, offers, SIEGES)
    assert dict(support.hopeless) == {"hero-1": frozenset({(6, 2)}), "hero-2": frozenset()}
    plain = TownSeat(guard.VERSION).decide_in(observation, offers)
    assert (_allowed(plain, observation, offers, "hero-1") - _allowed(support, observation, offers, "hero-1")
            == {(6, 2)})
    assert _allowed(plain, observation, offers, "hero-2") == _allowed(support, observation, offers, "hero-2")
    # At a decision sent without levels nothing is refused.
    support = TownSeat(guard.version(towns=8)).decide_in(observation, offers)
    assert dict(support.hopeless) == {"hero-1": frozenset(), "hero-2": frozenset()}


def test_under_the_fights_rule_a_hero_with_only_hopeless_targets_does_not_hold_a_restless_seat():
    end = _do("end_turn")
    observation, offers = _fights_map(far_pile=False)
    seat = TownSeat(guard.version(targets=True, restless=1, fights=8))
    support = seat.decide_in(observation, offers, LEVELS)
    # hero-1 has no target left; hero-2 must still try a move before the seat may end its turn.
    assert _allowed(support, observation, offers, "hero-1") == set()
    assert support.restless_heroes == ("hero-1", "hero-2") and not support.permits(end, observation, offers)
    seat.answer(_do("move_to", "hero-2", x=5, y=5))
    support = seat.decide_in(observation, offers, LEVELS)
    assert support.restless_heroes == ("hero-1",) and support.permits(end, observation, offers)
    # Without the fights rule hero-1 would have to try the stack or the pile.
    support = TownSeat(guard.version(targets=True, restless=1)).decide_in(observation, offers)
    seat_without = support
    assert _allowed(seat_without, observation, offers, "hero-1") == {(4, 4), (5, 5)}
