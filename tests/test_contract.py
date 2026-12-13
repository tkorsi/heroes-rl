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
