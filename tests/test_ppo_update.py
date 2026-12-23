"""The PPO update: its per-minibatch loss, and one full update over a rollout."""

import warnings

import pytest
import torch as th
from sb3_contrib.ppo_mask import MaskablePPO

from model.model_utils import normalize_advantages, ppo_loss, train, uniform_kl
from sts2.env import Sts2Env

from tests.rollouts import fill, make_buffer


def make_model():
    return MaskablePPO("MultiInputPolicy", Sts2Env(), device="cpu", seed=0)


@pytest.fixture(scope="module")
def model():
    return make_model()


@pytest.fixture
def batch(model):
    return next(fill(make_buffer(model.observation_space, size=16)).get(16))


def batch_loss(model, batch, **changes):
    return ppo_loss(model.policy, normalize_advantages(dict(batch, **changes)), clip_range=0.2, ent_coef=0.01, vf_coef=0.5)


def test_policy_loss_ignores_the_scale_and_offset_of_advantages(model, batch):
    advantages = batch["advantages"]

    raw = batch_loss(model, batch)
    rescaled = batch_loss(model, batch, advantages=advantages * 25.0 + 3.0)

    assert th.allclose(raw.policy, rescaled.policy, atol=1e-5)


def test_value_loss_is_the_mean_squared_error_per_step(model, batch):
    with th.no_grad():
        predicted = model.policy.predict_values(batch["observations"]).flatten()
    expected = th.mean((batch["returns"] - predicted) ** 2)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value_loss = batch_loss(model, batch).value

    assert th.allclose(value_loss, expected, atol=1e-5)


def test_an_update_changes_the_policy_weights():
    model = make_model()
    before = [parameter.detach().clone() for parameter in model.policy.parameters()]

    stats = train(model, fill(make_buffer(model.observation_space, size=64)))

    after = list(model.policy.parameters())
    assert any(not th.equal(old, new) for old, new in zip(before, after))
    assert stats.steps == 64


def test_a_failing_update_raises_instead_of_being_logged_and_skipped(monkeypatch):
    model = make_model()
    buffer = fill(make_buffer(model.observation_space, size=64))
    monkeypatch.setattr(model.policy, "evaluate_actions", lambda *args, **kwargs: 1 / 0)

    with pytest.raises(ZeroDivisionError):
        train(model, buffer)


def test_explained_variance_is_1_when_the_values_already_match_the_returns():
    model = make_model()
    buffer = fill(make_buffer(model.observation_space, size=64))
    buffer.values = buffer.returns.copy()

    stats = train(model, buffer)

    assert stats.explained_variance == pytest.approx(1.0)
    assert stats.returns_mean == pytest.approx(float(buffer.returns.mean()))
    assert stats.returns_std == pytest.approx(float(buffer.returns.std()))


def test_explained_variance_is_0_when_the_values_are_just_the_mean():
    model = make_model()
    buffer = fill(make_buffer(model.observation_space, size=64))
    buffer.values[:] = buffer.returns.mean()

    assert train(model, buffer).explained_variance == pytest.approx(0.0, abs=1e-5)


def test_the_campfire_term_revives_a_dropped_option_and_leaves_other_screens_alone():
    logits = th.tensor([[9.0, 0.0, 5.0], [9.0, 0.0, 5.0]], requires_grad=True)
    legal = th.tensor([[True, True, False], [True, True, False]])
    log_probs = th.log_softmax(logits.masked_fill(~legal, -1e8), dim=1)

    uniform_kl(log_probs, legal, th.tensor([True, False])).backward()

    assert th.allclose(logits.grad[0], th.tensor([0.25, -0.25, 0.0]), atol=1e-3)  # (p - 1/2) / 2 steps
    assert th.equal(logits.grad[1], th.zeros(3))
