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
    def decide_in(self, observation, offers):
        self.shown = (observation, offers)
        return self.frame("decision", observation=observation, offers=offers, revision=self.frames)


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


def test_the_tour_is_a_rule_of_the_guards_name_and_only_python_seats_play_it():
    assert TOUR == guard.VERSION + "+reorders-2+useful-windows-1+tour-1"
    assert guard.tour(TOUR) and not guard.tour(guard.VERSION) and not guard.tour(None)
    assert guard.rules(TOUR) == (2, True) and guard.budgets(TOUR) == (32, None, None)
    assert guard.version(tour=True) == guard.VERSION + "+tour-1" and guard.Tracker(TOUR).tour
    for bad in (guard.VERSION + "+tour-0", guard.VERSION + "+tour-2", guard.VERSION + "+tour-1+useful-windows-1"):
        with pytest.raises(ValueError, match="Unsupported interaction guard"):
            guard.Tracker(bad)
    from heroes.model import native
    with pytest.raises(ValueError, match="tour rule"):
        native.seat(None, None, None, 1, TOUR, False)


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
