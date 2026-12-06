"""Training rides out the learner or the coordinator going down and coming back."""
import threading
import time

import pytest

pytest.importorskip("rpc.learner_pb2", reason="generate it from rpc/learner.proto first")

from model.policy import TrainingConfig  # noqa: E402
from rpc import client as client_module  # noqa: E402
from rpc import rounds as rounds_module  # noqa: E402
from rpc.client import LearnerRestartedWithNewConfig  # noqa: E402
from rpc.codec import state_dict_digest  # noqa: E402
from tests.rollouts import fill, make_buffer  # noqa: E402
from tests.stack import (HEARTBEAT_SECONDS, eventually, stack, wait_for_version,  # noqa: E402,F401
                         wait_until_published)

CONFIG = TrainingConfig(n_steps=16, embed_dim=8, row_width_scale=1, policy_layers=(32,), value_layers=(16,))


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    for module in (client_module, rounds_module):
        monkeypatch.setattr(module, "RETRY_FIRST_SECONDS", 0.05)
        monkeypatch.setattr(module, "RETRY_MAX_SECONDS", 0.2)
    monkeypatch.setattr(client_module, "CALL_TIMEOUT", 2)


@pytest.fixture
def rollout(observation_space):
    return fill(make_buffer(observation_space, size=16))


def in_background(function):
    """Run function in a thread; returns a dict that gets its 'result' or 'error'."""
    outcome = {}

    def run():
        try:
            outcome["result"] = function()
        except Exception as e:  # noqa: BLE001 - handed to the test
            outcome["error"] = e

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    outcome["thread"] = thread
    return outcome


# The learner restarting.

def test_a_learner_that_dies_mid_round_gets_the_whole_round_again(stack, rollout, tmp_path):
    stack.start_coordinator(round_size=2)
    first = stack.start_learner(CONFIG, checkpoint_dir=str(tmp_path))
    a, b = stack.client("actor-a"), stack.client("actor-b")
    a.get_weights()
    b.get_weights()
    assert a.put(rollout).accepted
    waiting = in_background(a.next_weights)  # for v1
    time.sleep(0.3)

    stack.stop_learner(first)
    second = stack.start_learner(CONFIG, checkpoint_dir=str(tmp_path))  # resumes the run from its v0 checkpoint
    assert b.put(rollout).accepted
    wait_for_version(second, 1)
    waiting["thread"].join(timeout=10)

    assert second.run_id == first.run_id
    assert second.last_stats.steps == 32  # a's rollout, held by the coordinator, and b's
    assert "error" not in waiting, waiting.get("error")
    assert a.version == 1  # waited for v1 through the restart, instead of playing v0 again


def test_a_learner_that_dies_after_its_checkpoint_doesnt_train_the_round_twice(stack, rollout, tmp_path,
                                                                                monkeypatch):
    stack.start_coordinator(round_size=1)
    first = stack.start_learner(CONFIG, checkpoint_dir=str(tmp_path))
    monkeypatch.setattr(first.rounds, "ack", lambda *args: None)  # it dies before acking v0's round
    client = stack.client("actor-a")
    client.get_weights()
    client.put(rollout)
    wait_for_version(first, 1)
    # Stopped only once it has asked for v1's round, so the second ask below is the restarted learner's.
    eventually(lambda: stack.coordinator.logged("waiting for the round for v1") >= 1,
               "the first learner never asked for v1's round")
    stack.stop_learner(first)

    second = stack.start_learner(CONFIG, checkpoint_dir=str(tmp_path))
    eventually(lambda: stack.coordinator.logged("waiting for the round for v1") >= 2,
               "the restarted learner never asked for v1's round")

    assert second.version == 1 and second.last_stats is None  # v0's round wasn't trained again
    assert client.get_weights()[0] == 1


def test_a_fresh_start_releases_actors_waiting_on_the_old_run(stack, rollout):
    stack.start_coordinator(round_size=2)  # one rollout is in, the round never completes
    first = stack.start_learner(CONFIG)  # no checkpoints: a restart is a new run
    client = stack.client("actor-a")
    client.get_weights()
    assert client.put(rollout).accepted
    waiting = in_background(client.next_weights)  # for v1 of a run that's about to end
    time.sleep(0.3)

    stack.stop_learner(first)
    second = stack.start_learner(CONFIG)
    waiting["thread"].join(timeout=10)

    assert not waiting["thread"].is_alive(), "still waiting for a version that died with the old run"
    assert "error" not in waiting, waiting.get("error")
    assert client.run_id == second.run_id != first.run_id
    assert client.version == 0
    assert state_dict_digest(waiting["result"]) == state_dict_digest(second.policy.state_dict())
    # The new run's v0 round is a different round from the old run's v0, so
    # the actor's earlier rollout doesn't count as already submitted.
    ack = client.put(rollout)
    assert ack.accepted and not ack.reason


def test_a_learner_back_with_a_different_network_stops_the_actor(stack):
    first = stack.start_learner(CONFIG)
    client = stack.client("actor-a")
    client.get_weights()
    stack.stop_learner(first)
    second = stack.start_learner(TrainingConfig(n_steps=16, embed_dim=8, row_width_scale=1, policy_layers=(64,), value_layers=(16,)))
    wait_until_published(second)

    with pytest.raises(LearnerRestartedWithNewConfig, match="policy_layers"):
        client.get_weights()


# The coordinator restarting. It holds the weights only in memory, so it comes
# back with none, and the learner's heartbeat has to notice and publish again.

def test_a_restarted_coordinator_gets_the_weights_back_within_a_few_heartbeats(stack):
    learner = stack.start_learner(CONFIG)
    wait_until_published(learner)
    stack.coordinator.kill()

    started = time.monotonic()
    stack.start_coordinator()
    client = stack.client("actor-a")
    version, _, state_dict = client.get_weights()

    assert time.monotonic() - started < 50 * HEARTBEAT_SECONDS
    assert (version, client.run_id) == (0, learner.run_id)
    assert state_dict_digest(state_dict) == state_dict_digest(learner.policy.state_dict())
    eventually(lambda: learner.publisher.publishes == 2, "expected exactly one re-publish")


def test_a_learner_started_before_the_coordinator_publishes_once_it_is_up(stack):
    stack.start_coordinator()
    stack.coordinator.kill()  # now the stack knows a port, but nothing is listening on it
    learner = stack.start_learner(CONFIG)
    time.sleep(10 * HEARTBEAT_SECONDS)  # several checks fail meanwhile
    assert learner.publisher.publishes == 0

    stack.start_coordinator()

    wait_until_published(learner)
    assert stack.client("actor-a").get_weights()[0] == 0


def test_a_learner_whose_stream_breaks_asks_for_the_round_again(stack, rollout):
    learner = stack.start_learner(CONFIG)
    eventually(lambda: stack.coordinator.logged("waiting for the round for v0") == 1, "no stream opened")
    stack.coordinator.kill()
    stack.start_coordinator()
    client = stack.client("actor-a")
    client.get_weights()  # once the learner has re-published

    client.put(rollout)

    wait_for_version(learner, 1)


@pytest.mark.xfail(strict=True, reason="the coordinator keeps rounds only in memory, so a restart loses them")
def test_an_actor_waiting_through_a_coordinator_restart_gets_the_next_version(stack, rollout):
    stack.start_coordinator(round_size=2)
    learner = stack.start_learner(CONFIG)
    first, second = stack.client("actor-a"), stack.client("actor-b")
    first.get_weights()
    second.get_weights()
    assert first.put(rollout).accepted
    waiting = in_background(first.next_weights)
    time.sleep(0.3)

    stack.coordinator.kill()  # the waiting call fails; the client retries until it's back
    time.sleep(0.5)
    stack.start_coordinator()
    assert second.put(rollout).accepted  # completes the round: the learner trains and publishes v1
    waiting["thread"].join(timeout=10)

    assert "error" not in waiting, waiting.get("error")
    assert first.version == 1


def test_the_heartbeat_doesnt_resend_weights_the_coordinator_already_has(stack):
    learner = stack.start_learner(CONFIG)
    wait_until_published(learner)

    time.sleep(10 * HEARTBEAT_SECONDS)  # ten checks, all finding v0 there

    assert learner.publisher.publishes == 1
    assert stack.coordinator.logged("published weights") == 1
