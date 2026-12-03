"""A policy can be played at another sampling temperature; training always samples at one."""
import math

import pytest
import torch

from heroes import actor, checkpoint
from heroes.game import guard
from heroes.model import policy

import test_policy_reuse as reuse


def test_a_tempered_draw_follows_the_probabilities_raised_to_the_inverse_temperature():
    probabilities = torch.tensor([0.5, 0.3, 0.2, 0.0])
    log_probs = probabilities.log()
    generator = torch.Generator().manual_seed(11)
    for temperature in (0.5, 1.0, 2.0):
        expected = probabilities ** (1 / temperature)
        expected = expected / expected.sum()
        draws = torch.tensor([policy.tempered(log_probs, temperature, generator) for _ in range(20000)])
        found = torch.bincount(draws, minlength=4) / len(draws)
        assert found[3] == 0  # what the policy rules out stays ruled out
        assert torch.allclose(found, expected, atol=0.015), (temperature, found, expected)


def test_at_zero_and_near_zero_the_most_probable_entry_is_taken():
    log_probs = torch.log_softmax(torch.tensor([0.1, 2.5, -40.0, 2.4]), 0)
    generator = torch.Generator().manual_seed(3)
    before = generator.get_state()
    assert {policy.tempered(log_probs, 0, generator) for _ in range(50)} == {1}
    assert torch.equal(generator.get_state(), before)  # nothing is drawn where nothing is left to chance
    assert {policy.tempered(log_probs, 1e-6, generator) for _ in range(50)} == {1}


def test_a_temperature_is_a_finite_number_from_zero_and_the_probabilities_are_defined():
    log_probs = torch.log_softmax(torch.zeros(3), 0)
    for temperature in (-0.5, math.inf, math.nan):
        with pytest.raises(ValueError, match="finite number"):
            policy.tempered(log_probs, temperature)
    with pytest.raises(ValueError, match="undefined"):
        policy.tempered(torch.tensor([math.nan, 0.0]), 0.5)


def decisions(model, temperature, seed):
    """The actions of a pass over the hand-built frames, every choice drawn at ``temperature`` (None: left alone)."""
    state, actions = model.initial_state(), []
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for frame in policy.encode_history(reuse.frames(), guard=guard.VERSION):
            output = model.forward_step(frame, state)
            state = output.state
            if output.decision is not None:
                distribution = output.decision.distribution
                if temperature is not None:
                    distribution.temperature = temperature
                action, evaluated = distribution.sample_evaluated(generator=generator)
                actions.append((action, float(evaluated.log_prob), len(evaluated.conditionals)))
    return actions


def test_temperature_one_is_the_sampling_training_uses_and_zero_takes_every_most_probable_choice(monkeypatch):
    torch.manual_seed(0)
    model = policy.ContextualActorCritic().eval()
    usual = decisions(model, None, 5)
    assert decisions(model, 1.0, 5) == usual  # the same draws from the same generator
    seen = []
    original = policy.tempered

    def spy(log_probs, temperature, generator=None):
        chosen = original(log_probs, temperature, generator)
        seen.append((log_probs.clone(), temperature, chosen))
        return chosen
    monkeypatch.setattr(policy, "tempered", spy)
    assert decisions(model, 1.0, 5) == usual and not seen  # at one the usual sampling is not even left
    cold = decisions(model, 0.0, 5)
    assert len(seen) == sum(parts for _, _, parts in cold)  # every choice of every action went through it
    assert all(temperature == 0.0 and chosen == int(torch.argmax(log_probs)) for log_probs, temperature, chosen in seen)
    assert decisions(model, 0.0, 6) == cold  # no seed enters
    assert cold != usual
    # The probability an action is recorded with is the policy's own, whatever it was drawn at.
    state, position = model.initial_state(), 0
    with torch.no_grad():
        for frame in policy.encode_history(reuse.frames(), guard=guard.VERSION):
            output = model.forward_step(frame, state)
            state = output.state
            if output.decision is not None:
                action, log_prob, _ = cold[position]
                assert float(output.decision.distribution.log_prob(action)) == log_prob
                position += 1
    assert position == len(cold)


def test_a_seat_that_records_for_training_plays_at_temperature_one(tmp_path):
    model = checkpoint.load_model(checkpoint.save(tmp_path / "policy", checkpoint.fresh(learning_rate=3e-4, seed=1))).freeze()
    with pytest.raises(ValueError, match="temperature one"):
        actor.Seat(model, 1, guard=guard.VERSION, record=True, temperature=0.5)
    with pytest.raises(ValueError, match="finite number"):
        actor.Seat(model, 1, guard=guard.VERSION, temperature=-1)
    assert actor.Seat(model, 1, guard=guard.VERSION, temperature=0).temperature == 0.0
    assert actor.Seat(model, 1, guard=guard.VERSION, record=True).temperature == 1.0
