"""Rules of the game contract that are computed in more than one way."""
import random

import pytest

from heroes.game import contract as c


def _army(rng, index, role):
    nonempty = role not in ("town_garrison", "joining_neutral", *c.OBJECT_GARRISON_ROLES)
    filled = [rng.random() < 0.5 for _ in range(7)]
    if nonempty and not any(filled):
        filled[rng.randrange(7)] = True
    slots = tuple(c.ArmySlot(f"slot-{index}-{slot}", slot, rng.randrange(1, 4) if full else None,
                             rng.choice((1, 2, 30, 2**31 - 1)) if full else 0)
                  for slot, full in enumerate(filled))
    return c.ArmyView(f"army-{index}", role, f"subject-{index}", nonempty, slots)


def test_listing_stack_operations_agrees_with_asking_about_every_pair():
    rng = random.Random(1)
    roles = ("hero", "visiting_hero", "garrison_hero", "town_garrison", "joining_neutral", *c.OBJECT_GARRISON_ROLES)
    listed = 0
    for _ in range(150):
        armies = tuple(_army(rng, index, role) for index, role in enumerate(rng.sample(roles, rng.choice((1, 2)))))
        for kind in ("split_stack", "merge_stacks", "swap_stacks"):
            expected = tuple((source.ref, destination.ref, maximum)
                             for first in armies for source in first.slots
                             for second in armies for destination in second.slots
                             if (maximum := c.army_operation_maximum(armies, kind, source.ref, destination.ref)) > 0)
            assert c.army_operation_choices(armies, kind) == expected
            assert c.has_army_operation(armies, kind) == bool(expected)
            listed += len(expected)
    assert listed > 1000  # the layouts do offer operations of every kind


# A level-up that interrupts a visit (journal, 2026-12-13, "restless1-1: ... the rare protocol error repeats with its
# seed"): a hero is sent onto a guarded mine, or answers the mine's question, wins its battle and levels up. VCMI
# finishes the visit only once the level-up is answered, so the mine's garrison window follows the level-up's answer.
EXPANDED = c.EXPANDED_PROFILE
ACTIONS = EXPANDED.action_schema
TILES = tuple(c.Tile((x, y, 0), 1, 0, False, (x, y) == (2, 1)) for y in range(3) for x in range(3))
LEVEL_UP = c.CapabilityPanel("capability-0", "level_up", c.Context(), True, 5, 1, (), tuple(
    c.CapabilityChoice(f"capability-0-choices-{index}", "choose_level_up", "hero-0", None, None, None, None, None,
                       skill, 1, None, None, None, None, None, None, None, None) for index, skill in enumerate((3, 7))))
GUARDED_MINE = c.DialogPanel("dialog-0", "guarded_mine", (c.NoticeToken("append_text", text_id="core.advevent.84"),),
                             (), False, True, (c.DialogChoice("dialog-0-accept", "accept"),
                                               c.DialogChoice("dialog-0-decline", "decline")))


def _seen(mine_owner, window=None):
    heroes = (c.Hero("hero-0", (1, 1, 0), 900, 1500, False), c.Hero("hero-1", (0, 1, 0), 900, 1500, False))
    return c.Observation((3, 3, 1), TILES, (c.ObjectView("mine-0", (2, 1, 0), 53, 2, mine_owner),), (0,) * 7, heroes,
                         (), window=window)


def _decide(history, seen, action):
    history.emit("view", observation=seen)
    decision = history.emit("decision", observation=seen, offers=c.Offers.from_observation(seen, schema=ACTIONS),
                            revision=history.revision + 1)
    history.emit("submitted", decision_seq=decision.seq, action=action)
    history.emit("consumed", decision_seq=decision.seq, consumer="engine")
    return decision


def _level_up_answered(parent):
    """A seat whose hero's visit of a guarded mine (``parent``: the move onto it, or the answer to its question) was
    interrupted by a level-up, answered and issued: the engine now goes on with the visit."""
    history = c.PlayerHistory("1", 0, schema=EXPANDED.history_schema)
    move = _decide(history, _seen("neutral"), c.Action("move_to", "hero-0", 2, 1, schema=ACTIONS))
    history.emit("issued", decision_seq=move.seq, command_index=0)
    if parent == "choose_dialog":
        history.emit("event", event=c.VisibleEvent("dialog_requested", subject="hero-0", dialog=GUARDED_MINE))
        history.emit("acknowledged", decision_seq=move.seq, command_index=0, accepted=True)
        history.emit("result", decision_seq=move.seq,
                     result=c.Result("interaction", True, position=(1, 1, 0), movement=800, destination_reached=False))
        dialog = c.Context("dialog", "hero-0", None, "dialog-0")
        history.emit("context_opened", context=dialog, revision=history.revision + 1, reason="adventure_dialog")
        answer = _decide(history, _seen("neutral", c.Window(dialog, None, armies=(), capability_controls=(),
                                                            dialog_panel=GUARDED_MINE)),
                         c.Action("choose_dialog", "hero-0", selection="dialog-0-accept", schema=ACTIONS))
        history.emit("context", decision_seq=answer.seq, context=c.Context(), revision=history.revision + 1)
        history.emit("issued", decision_seq=answer.seq, command_index=0)
        history.emit("event", event=c.VisibleEvent("battle_start", side="attacker"))
        history.emit("acknowledged", decision_seq=answer.seq, command_index=0, accepted=True)
        history.emit("event", event=c.VisibleEvent("capability_requested", subject="hero-0", capability=LEVEL_UP))
        history.emit("result", decision_seq=answer.seq, result=c.Result("dialog_answered", True))
    else:
        history.emit("event", event=c.VisibleEvent("battle_start", side="attacker"))
        history.emit("acknowledged", decision_seq=move.seq, command_index=0, accepted=True)
        history.emit("event", event=c.VisibleEvent("capability_requested", subject="hero-0", capability=LEVEL_UP))
        history.emit("result", decision_seq=move.seq,
                     result=c.Result("interaction", True, position=(1, 1, 0), movement=800, destination_reached=False))
    level_up = c.Context("capability", "hero-0", "level_up", "capability-0")
    history.emit("context_opened", context=level_up, revision=history.revision + 1, reason="capability_dialog")
    shown = _seen("neutral", c.Window(level_up, None, armies=(), capability_controls=(), capability_panel=LEVEL_UP))
    decision = _decide(history, shown, c.Action("choose_level_up", "hero-0", selection="capability-0-choices-0",
                                                schema=ACTIONS))
    history.emit("context", decision_seq=decision.seq, context=c.Context(), revision=history.revision + 1)
    history.emit("issued", decision_seq=decision.seq, command_index=0)
    history.emit("event", event=c.VisibleEvent("battle_complete", won=True))
    history.emit("view", observation=_seen("self"))
    history.emit("event", event=c.VisibleEvent("visit", subject="mine-0", object_kind=53, object_subtype=2,
                                               owner="self"))
    return history, decision


@pytest.mark.parametrize("parent", ["move_to", "choose_dialog"])
def test_the_garrison_window_of_a_visit_a_level_up_interrupted_follows_the_level_ups_answer(parent):
    history, decision = _level_up_answered(parent)
    history.emit("event", event=c.VisibleEvent("garrison_requested", subject="hero-0", object_kind=53, owner="self",
                                               partner="mine-0"))
    history.emit("acknowledged", decision_seq=decision.seq, command_index=0, accepted=True)
    history.emit("result", decision_seq=decision.seq, result=c.Result("capability_applied", True))
    garrison = c.Context("exchange", "hero-0", None, "mine-0")
    history.emit("context_opened", context=garrison, revision=history.revision + 1, reason="object_garrison")
    assert history.context == garrison


@pytest.mark.parametrize("event", [
    # another hero's garrison window
    c.VisibleEvent("garrison_requested", subject="hero-1", object_kind=53, owner="self", partner="mine-0"),
    # a meeting of the seat's heroes, which no level-up interrupts
    c.VisibleEvent("army_exchange_requested", subject="hero-0", partner="hero-1"),
])
def test_after_a_level_up_only_the_interrupted_visits_garrison_window_may_open(event):
    history, _ = _level_up_answered("move_to")
    with pytest.raises(ValueError, match="Exchange encounter must bind the current native action"):
        history.emit("event", event=event)


def _yes_no(ref):
    return (c.DialogChoice(f"{ref}-accept", "accept"), c.DialogChoice(f"{ref}-decline", "decline"))


def test_native_command_dialog_families_take_only_their_displayed_text():
    """native-commands-v1 families: a dwelling's prompt binds its displayed name and creatures; the others show
    their template alone; the Colosseum shows its two +2 bonuses as a component choice."""
    name = c.NoticeToken("replace_text", text_id="mapObject.hota.cove.creatureGeneratorCommon.waterfall.name")
    creatures = c.NoticeToken("replace_text", text_id="creatures.hota.cove.nymph.name.plural")
    prompt = c.NoticeToken("append_text", text_id="core.advevent.35")
    c.DialogPanel("dialog-1", "dwelling_recruit", (prompt, name, creatures), (), False, True, _yes_no("dialog-1"))
    for family, index in (("pandora_box", 14), ("war_machine_factory", 157)):
        c.DialogPanel("dialog-2", family, (c.NoticeToken("append_text", text_id=f"core.advevent.{index}"),), (),
                      False, True, _yes_no("dialog-2"))
    colosseum = c.NoticeToken("append_text",
                              text_id="mapObject.hota.mapobjects.colosseumOfTheMagi.colosseumOfTheMagi.onSelect")
    bonuses = (c.DialogComponent("primary_skill", amount=2, skill="spellpower"),
               c.DialogComponent("primary_skill", amount=2, skill="knowledge"))
    c.DialogPanel("dialog-3", "colosseum", (colosseum,), bonuses, True, True,
                  (c.DialogChoice("dialog-3-0", "select_component", 0), c.DialogChoice("dialog-3-1", "select_component", 1),
                   c.DialogChoice("dialog-3-cancel", "cancel")))
    with pytest.raises(ValueError):  # singular creature names are not what the prompt shows
        c.DialogPanel("dialog-4", "dwelling_recruit",
                      (prompt, name, c.NoticeToken("replace_text", text_id="creatures.hota.cove.nymph.name.singular")),
                      (), False, True, _yes_no("dialog-4"))
    with pytest.raises(ValueError):  # a prompt with any other template
        c.DialogPanel("dialog-5", "dwelling_recruit", (c.NoticeToken("append_text", text_id="core.advevent.14"),
                                                       name, creatures), (), False, True, _yes_no("dialog-5"))
    with pytest.raises(ValueError):  # the Colosseum's bonuses are spellpower and knowledge +2
        c.DialogPanel("dialog-6", "colosseum", (colosseum,), tuple(reversed(bonuses)), True, True,
                      (c.DialogChoice("dialog-6-0", "select_component", 0),
                       c.DialogChoice("dialog-6-1", "select_component", 1), c.DialogChoice("dialog-6-cancel", "cancel")))
    with pytest.raises(ValueError):  # Pandora's box shows no reward
        c.DialogPanel("dialog-7", "pandora_box", (c.NoticeToken("append_text", text_id="core.advevent.14"),),
                      (c.DialogComponent("experience", amount=500),), False, True, _yes_no("dialog-7"))


def test_guarded_dwelling_and_arena_choice_show_only_their_displayed_parts():
    name = c.NoticeToken("replace_text", text_id="mapObject.core.creatureGeneratorCommon.unicornGlade.name")
    guarded = (c.NoticeToken("append_text", text_id="core.genrltxt.421"), name,
               c.NoticeToken("replace_text", text_id="core.arraytxt.179"),
               c.NoticeToken("replace_text", text_id="creatures.core.unicorn.name.plural"))
    c.DialogPanel("dialog-1", "dwelling_guarded", guarded, (), False, True, _yes_no("dialog-1"))
    with pytest.raises(ValueError):  # 180 is no quantity word (173 + 3 x band)
        c.DialogPanel("dialog-2", "dwelling_guarded", guarded[:2] + (
            c.NoticeToken("replace_text", text_id="core.arraytxt.180"),) + guarded[3:], (), False, True, _yes_no("dialog-2"))
    arena = c.NoticeToken("append_text", text_id="mapObject.core.arena.arena.onSelect")
    bonuses = (c.DialogComponent("primary_skill", amount=2, skill="attack"),
               c.DialogComponent("primary_skill", amount=2, skill="defence"))
    choices = (c.DialogChoice("dialog-3-0", "select_component", 0), c.DialogChoice("dialog-3-1", "select_component", 1),
               c.DialogChoice("dialog-3-cancel", "cancel"))
    c.DialogPanel("dialog-3", "arena_choice", (arena,), bonuses, True, True, choices)
    with pytest.raises(ValueError):  # the rewardable arena offers a cancel
        c.DialogPanel("dialog-4", "arena_choice", (arena,), bonuses, True, False, choices[:2])


def test_a_creature_bank_shows_its_prompt_name_and_counted_guards_only():
    """native-commands-v1: a bank's prompt with its displayed name and the guards its window prints with counts; the
    creature definition travels only on creature components, and old payloads without it still decode."""
    prompt = c.NoticeToken("append_text", text_id="core.advevent.32")
    name = c.NoticeToken("replace_text", text_id="mapObject.core.creatureBank.dragonflyHive.name")
    guards = (c.DialogComponent("creature", amount=30, content_id="core:dragonFly"),)
    c.DialogPanel("dialog-1", "creature_bank", (prompt, name), guards, False, True, _yes_no("dialog-1"))
    hota = c.NoticeToken("append_text", text_id="mapObject.hota.mapobjects.creatureBank.churchyard.onGuarded")
    crypt = c.NoticeToken("replace_text", text_id="object.core.crypt.name")
    c.DialogPanel("dialog-2", "creature_bank", (hota, crypt), (), False, True, _yes_no("dialog-2"))
    with pytest.raises(ValueError):  # a reward that is not a guard
        c.DialogPanel("dialog-3", "creature_bank", (prompt, name), (c.DialogComponent("experience", amount=500),),
                      False, True, _yes_no("dialog-3"))
    with pytest.raises(ValueError):  # any other prompt
        c.DialogPanel("dialog-4", "creature_bank", (c.NoticeToken("append_text", text_id="core.advevent.14"), name),
                      guards, False, True, _yes_no("dialog-4"))
    with pytest.raises(ValueError):  # a creature needs its static definition
        c.DialogComponent("creature", amount=3)
    with pytest.raises(ValueError):  # only creatures carry one
        c.DialogComponent("experience", amount=3, content_id="core:imp")
    old = {"kind": "experience", "resource": None, "amount": 500, "skill": None}
    assert c._dialog_component_record(old) == old
    with pytest.raises(ValueError):
        c._dialog_component_record({"kind": "experience", "amount": 500})


def test_the_tree_of_knowledge_shows_one_level_and_its_exact_price():
    name = c.NoticeToken("replace_text", text_id="object.core.treeOfKnowledge.name")
    level = c.DialogComponent("level", amount=1)
    for index, price in ((148, ()), (149, (c.DialogComponent("resource_cost", "gold", 2000),)),
                         (151, (c.DialogComponent("resource_cost", "gems", 10),))):
        prompt = c.NoticeToken("append_text", text_id=f"core.advevent.{index}")
        c.DialogPanel("dialog-1", "tree_of_knowledge", (prompt, name), (level,) + price, False, True, _yes_no("dialog-1"))
    with pytest.raises(ValueError):  # the gold price belongs to template 149
        c.DialogPanel("dialog-2", "tree_of_knowledge", (c.NoticeToken("append_text", text_id="core.advevent.151"), name),
                      (level, c.DialogComponent("resource_cost", "gold", 2000)), False, True, _yes_no("dialog-2"))
    with pytest.raises(ValueError):
        c.DialogComponent("level", amount=2)


def _two_level_map(level_switch):
    tiles = tuple(c.Tile((x, y, z), 0, 0, False, False) for z in range(2) for y in range(2) for x in range(2))
    hero = c.Hero("hero-1", (0, 0, 0), 1000, in_garrison=False)
    return c.Observation((2, 2, 2), tiles, (), (0,) * 7, (hero,), (), level_switch=level_switch)


def test_the_level_switch_shows_each_heros_other_level_and_is_written_only_where_shown():
    schema = EXPANDED.action_schema
    plain = c.Offers.from_observation(_two_level_map(None), schema=schema)
    assert plain.level_switch is None and not plain.permits(c.Action("switch_level", schema=schema))
    own = c.Offers.from_observation(_two_level_map(False), schema=schema)
    assert own.level_switch is True and own.context == c.Context()
    assert own.permits(c.Action("switch_level", schema=schema))
    other = c.Offers.from_observation(_two_level_map(True), schema=schema)
    assert other.context == c.Context(other_level=True) and other.permits(c.Action("move_to", "hero-1", 1, 1, schema=schema))
    assert "other_level" not in c._wire(c.Context()) and c._wire(c.Context(other_level=True))["other_level"] is True
    assert "level_switch" not in c._wire(_two_level_map(None))
    with pytest.raises(ValueError):
        c.Context(other_level=False)
    with pytest.raises(ValueError):
        c.Context("hero", "hero-1", other_level=True)
    with pytest.raises(ValueError):  # one level: no switch
        c.Observation((2, 2, 1), (), (), (0,) * 7, (), (), level_switch=False)
    with pytest.raises(ValueError):  # the switch takes no subject
        c.Action("switch_level", "hero-1", schema=schema)


def test_a_town_shipyard_offers_one_priced_boat():
    choice = c.CapabilityChoice("capability-1", "build_boat", "town-1", *([None] * 14), (10, 0, 0, 0, 0, 0, 1000))
    panel = c.CapabilityPanel("capability-0", "shipyard", c.Context("town", "town-1", "overview"), False, None, None, (),
                              (choice,))
    assert panel.choices == (choice,)
    with pytest.raises(ValueError):  # a boat shows its price
        c.CapabilityChoice("capability-1", "build_boat", "town-1", *([None] * 15))
    with pytest.raises(ValueError):  # a shipyard sells nothing else
        c.CapabilityPanel("capability-0", "shipyard", c.Context("town", "town-1", "overview"), False, None, None, (),
                          (c.CapabilityChoice("capability-1", "buy_artifact", "town-1", None, 4, *([None] * 12),
                                              (0, 0, 0, 0, 0, 0, 500)),))


def test_a_heros_remote_shipyards_name_the_shipyard_of_each_boat():
    price = (10, 0, 0, 0, 0, 0, 1000)
    remote = c.CapabilityChoice("capability-1", "build_boat", "hero-1", "object-7", *([None] * 13), price)
    panel = c.CapabilityPanel("capability-0", "shipyards", c.Context("hero", "hero-1"), False, None, None, (),
                              (remote,))
    assert panel.choices[0].destination == "object-7"
    town = c.CapabilityChoice("capability-1", "build_boat", "hero-1", *([None] * 14), price)
    with pytest.raises(ValueError):  # each remote boat names its shipyard
        c.CapabilityPanel("capability-0", "shipyards", c.Context("hero", "hero-1"), False, None, None, (), (town,))
    with pytest.raises(ValueError):  # a shipyard's own window builds there and names none
        c.CapabilityPanel("capability-0", "shipyard", c.Context("town", "town-1", "overview"), False, None, None, (), (remote,))


def test_a_map_shipyards_window_is_delivered_by_its_visit_and_may_be_closed():
    assert c.Context("capability", "hero-1", "shipyard", "capability-0").selection == "capability-0"
    choice = c.CapabilityChoice("capability-1", "build_boat", "hero-1", *([None] * 14), (10, 0, 0, 0, 0, 0, 1000))
    panel = c.CapabilityPanel("capability-0", "shipyard", c.Context(), False, None, None, (), (choice,))
    event = c.VisibleEvent("capability_requested", subject="hero-1", capability=panel)
    assert event.capability.kind == "shipyard"
    with pytest.raises(ValueError):  # other windows remain mandatory queries or spell windows only
        c.VisibleEvent("capability_requested", subject="hero-1",
                capability=c.CapabilityPanel("capability-0", "purchases", c.Context(), False, None, None, (), ()))
