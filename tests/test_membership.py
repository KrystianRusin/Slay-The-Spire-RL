"""Membership through the real coordinator: a round waits for every live
actor, goes on without one that stops heartbeating, and an actor that starts
late plays the next round."""
import time

import pytest

pytest.importorskip("rpc.learner_pb2", reason="generate it from rpc/learner.proto first")

from model.policy import TrainingConfig  # noqa: E402
from tests.rollouts import fill, make_buffer  # noqa: E402
from tests.stack import LEASE_SECONDS, stack, wait_for_version  # noqa: E402,F401
from tests.test_learner_restart import in_background  # noqa: E402

CONFIG = TrainingConfig(n_steps=16, embed_dim=8, attention_width=32, attention_layers=1, attention_heads=2)


@pytest.fixture
def rollout(observation_space):
    return fill(make_buffer(observation_space, size=16))


def test_a_round_goes_on_without_an_actor_that_stops_heartbeating(stack, rollout):
    stack.start_coordinator()
    learner = stack.start_learner(CONFIG)
    a, b, c = stack.client("actor-a"), stack.client("actor-b"), stack.client("actor-c")
    for client in (a, b, c):
        client.get_weights()
    a.put(rollout)
    b.put(rollout)

    c.close()  # as if it crashed mid-rollout
    started = time.monotonic()
    wait_for_version(learner, 1)

    assert learner.last_stats.steps == 32  # a's and b's
    assert time.monotonic() - started < 3 * LEASE_SECONDS
    assert stack.coordinator.logged("actor actor-c let its lease run out") == 1


def test_a_round_waits_for_an_actor_that_keeps_heartbeating(stack, rollout):
    stack.start_coordinator()
    learner = stack.start_learner(CONFIG)
    a, slow = stack.client("actor-a"), stack.client("actor-slow")
    a.get_weights()
    slow.get_weights()
    a.put(rollout)

    time.sleep(2 * LEASE_SECONDS)  # a long rollout: its heartbeats keep it in the round
    assert learner.version == 0
    slow.put(rollout)
    wait_for_version(learner, 1)

    assert learner.last_stats.steps == 32


def test_an_actor_that_starts_late_plays_the_next_round(stack, rollout):
    stack.start_coordinator()
    learner = stack.start_learner(CONFIG)
    a = stack.client("actor-a")
    a.get_weights()
    time.sleep(2 * LEASE_SECONDS)  # past the join window for v0's round

    late = stack.client("actor-late")
    joining = in_background(late.get_weights)  # waits for v1
    time.sleep(0.3)
    assert joining["thread"].is_alive(), "the late actor should wait for the next round"
    a.put(rollout)
    wait_for_version(learner, 1)
    joining["thread"].join(timeout=10)

    assert "error" not in joining, joining.get("error")
    assert late.version == 1
    assert learner.last_stats.steps == 16  # v0's round was a's alone


def test_an_actor_dropped_from_a_round_plays_the_next_one(stack, rollout):
    stack.start_coordinator()
    learner = stack.start_learner(CONFIG)
    a, b, c = stack.client("actor-a"), stack.client("actor-b"), stack.client("actor-c")
    for client in (a, b, c):
        client.get_weights()
    a.put(rollout)
    b._stop.set()  # its heartbeats stop (a stall); c is still playing
    time.sleep(2 * LEASE_SECONDS)

    ack = b.put(rollout)
    assert not ack.accepted and ack.wait_for_next and "lease ran out" in ack.reason
    assert b.register() == 1
    waiting = in_background(b.next_weights)  # for v1, instead of playing v0 again
    c.put(rollout)
    wait_for_version(learner, 1)
    waiting["thread"].join(timeout=10)

    assert "error" not in waiting, waiting.get("error")
    assert b.version == 1
    assert learner.last_stats.steps == 32  # a's and c's
