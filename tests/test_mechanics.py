"""The per-game report of what each seat met and did on the map (heroes/mechanics.py)."""
import pytest

from heroes import mechanics
from heroes.game import contract as c


def _visit(kind, owner, subject="object"):
    return c.VisibleEvent("visit", subject=subject, object_kind=kind, object_subtype=0, owner=owner)


def test_battles_are_credited_to_the_visit_before_them_and_unopposed_or_won_sieges_are_captures():
    start, won, lost = c.VisibleEvent("battle_start", side="attacker"), c.VisibleEvent("battle_complete", won=True), \
        c.VisibleEvent("battle_complete", won=False)
    log = [(3, _visit(54, "neutral"), None), (3, start, None), (3, won, None),  # a guard beaten
           (5, _visit(79, "neutral"), None),  # a pickup
           (6, c.VisibleEvent("battle_start", side="defender"), None), (6, lost, None),  # attacked, lost
           (9, _visit(98, "opponent"), None), (9, start, None), (9, lost, None),  # a siege lost: no capture
           (12, _visit(98, "opponent"), None), (12, start, None), (12, won, None),  # a siege won
           (20, _visit(98, "opponent"), None),  # walked in unopposed, the last event of the game
           ]
    report = mechanics.tally(log, enemy_town_seen=8, captures_seen=(12, 15), won_day=21)
    assert report["visits"] == {"monster:neutral": 1, "resource:neutral": 1, "town:opponent": 3}
    assert report["first_visit_day"] == {"monster:neutral": 3, "resource:neutral": 5, "town:opponent": 9}
    assert report["battles"] == {"defended:lost": 1, "monster:neutral:won": 1, "town:opponent:lost": 1,
                                 "town:opponent:won": 1}
    assert report["enemy_town_captures"] == [12, 15, 20]
    assert report["won_day"] == 21 and report["enemy_town_taken_day"] == 12
    assert mechanics.tally([], won_day=9)["enemy_town_taken_day"] == 9  # taken with the hero at its gate
    assert report["enemy_town_seen_day"] == 8 and report["neutral_battles_won_days"] == [3]
    assert report["neutral_battles"] == [[3, 0, "won"]]


def test_built_and_recruited_name_what_the_panel_of_the_answered_decision_showed():
    hall = c.TownPanel("hall", buildings=(c.BuildingChoice("building-0", "building.core.castle.dwellingLvl2.name",
                                                           "allowed"),))
    log = [(2, c.Action("construct", subject="town-0", selection="building-0",
                        schema=c.EXPANDED_ACTION_SCHEMA), hall),
           (2, c.Action("construct", subject="town-0", selection="building-9",
                        schema=c.EXPANDED_ACTION_SCHEMA), hall)]
    report = mechanics.tally(log)
    assert report["built"] == {"building.core.castle.dwellingLvl2.name": 1, "unknown": 1}
    assert report["recruited"] == {} and report["enemy_town_captures"] == []


@pytest.mark.parametrize("native", [False, True])
def test_both_environments_report_the_map_events_of_a_game(fake_engine, tmp_path, native):
    from heroes import actor, checkpoint
    from heroes.engine.env import Env, Limits, NativeEnv
    from heroes.game import guard
    engine = fake_engine(events=True, days=3)
    if native and not NativeEnv.usable(engine):
        pytest.skip("native seats are not available here")
    model = checkpoint.fresh(learning_rate=3e-4).model.eval()
    env = (NativeEnv if native else Env)(engine, Limits())
    try:
        game = actor.play(env, model.freeze() if native else model, actor.Job(1, 7, None, (1, 2)), tmp_path / "game",
                          guard=guard.VERSION, record="arrays" if native else False)
    finally:
        env.close()
    assert game.status == "completed", game.detail
    red, blue = game.mechanics
    assert red["visits"] == {"monster:neutral": 1, "town:opponent": 1}
    assert red["battles"] == {"monster:neutral:won": 1}
    assert red["enemy_town_captures"] == [2] and red["neutral_battles_won_days"] == [1]
    assert red["enemy_town_seen_day"] == 2 and red["won_day"] == 3 and red["enemy_town_taken_day"] == 2
    assert blue["won_day"] is None and blue["enemy_town_taken_day"] is None
    assert blue["battles"] == {"defended:lost": 1} and blue["visits"] == {}
    assert blue["enemy_town_seen_day"] is None and blue["enemy_town_captures"] == []
