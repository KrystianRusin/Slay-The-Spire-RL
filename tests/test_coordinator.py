"""The Go coordinator, driven from Python through the generated stubs.

Starts the real binary (see tests/stack.py), so this checks the Go service and
the Python side agree on the contract. The Go logic has its own tests in
coordinator/.
"""
import os
import signal
import threading
import time

import grpc
import pytest

pytest.importorskip("rpc.learner_pb2", reason="generate it from rpc/learner.proto first")

from model.policy import TrainingConfig, make_model  # noqa: E402
from rpc import learner_pb2 as pb  # noqa: E402
from rpc import learner_pb2_grpc  # noqa: E402
from rpc.codec import (GRPC_OPTIONS, config_from_proto, config_to_proto,  # noqa: E402
                       decode_state_dict, encode_state_dict, rollout_to_proto, state_dict_digest)
from tests.rollouts import fill, make_buffer  # noqa: E402
from tests.stack import COORDINATOR_BIN, LEASE_SECONDS, LONG_POLL_SECONDS, Coordinator  # noqa: E402

CONFIG = TrainingConfig(n_steps=16, embed_dim=8, attention_width=32, attention_layers=1, attention_heads=2)

if not os.path.exists(COORDINATOR_BIN):
    pytest.skip(f"no coordinator binary at {COORDINATOR_BIN}", allow_module_level=True)


@pytest.fixture
def start():
    """Starts coordinators on free ports: start(*members) -> (Coordinator, actor stub, learner stub).
    The members are registered, so rounds wait for them (actor-a and actor-b by default)."""
    started = []

    def start(*members):
        running = Coordinator()
        channel = grpc.insecure_channel(running.address, options=GRPC_OPTIONS)
        started.append((running, channel))
        actors = learner_pb2_grpc.ActorAPIStub(channel)
        for actor in members or ("actor-a", "actor-b"):
            actors.Register(pb.RegisterRequest(actor_id=actor), wait_for_ready=True)
        return running, actors, learner_pb2_grpc.LearnerAPIStub(channel)

    yield start
    for running, channel in started:
        channel.close()
        running.kill()


@pytest.fixture
def coordinator(start):
    return start()


@pytest.fixture
def rollout(observation_space):
    return fill(make_buffer(observation_space, size=16))


def weights(version, run_id, model=None):
    model = model or make_model(CONFIG)
    return pb.Weights(version=version, run_id=run_id, config=config_to_proto(CONFIG),
                      state_dict=encode_state_dict(model.policy.state_dict()))


def fetch(actors, min_version=0, run_id="", timeout=10):
    return actors.GetWeights(pb.GetWeightsRequest(actor_id="actor-a", min_version=min_version, run_id=run_id),
                             timeout=timeout)


def stream(learner, run_id="run-a", version=0, world_size=1, timeout=10):
    """Everything the coordinator streams for a round: actor ids, then "end"."""
    request = pb.StreamRolloutsRequest(run_id=run_id, policy_version=version, world_size=world_size)
    return [item.rollout.actor_id if item.HasField("rollout") else "end"
            for item in learner.StreamRollouts(request, timeout=timeout)]


# Weights.

def test_an_actor_gets_exactly_what_the_learner_published(coordinator):
    _, actors, learner = coordinator
    model = make_model(CONFIG)

    ack = learner.PublishWeights(weights(3, "run-a", model))
    reply = fetch(actors)

    assert ack.replaced
    assert (reply.version, reply.run_id) == (3, "run-a")
    assert config_from_proto(reply.config) == CONFIG
    assert state_dict_digest(decode_state_dict(reply.state_dict)) == state_dict_digest(model.policy.state_dict())


def test_a_waiting_actor_gets_the_next_version_as_soon_as_it_is_published(coordinator):
    _, actors, learner = coordinator
    learner.PublishWeights(weights(0, "run-a"))
    result = {}
    waiter = threading.Thread(target=lambda: result.update(reply=fetch(actors, min_version=1, run_id="run-a")))
    waiter.start()
    time.sleep(0.2)

    learner.PublishWeights(weights(1, "run-a"))
    waiter.join(timeout=5)

    assert result["reply"].version == 1 and result["reply"].HasField("config")


def test_after_the_long_poll_the_reply_has_the_version_but_no_weights(coordinator):
    _, actors, learner = coordinator
    learner.PublishWeights(weights(0, "run-a"))

    started = time.monotonic()
    reply = fetch(actors, min_version=1, run_id="run-a")

    assert time.monotonic() - started >= LONG_POLL_SECONDS * 0.9
    assert reply.version == 0 and not reply.HasField("config") and not reply.state_dict


def test_an_actor_from_an_earlier_training_run_is_answered_at_once(coordinator):
    _, actors, learner = coordinator
    learner.PublishWeights(weights(5, "run-b"))

    reply = fetch(actors, min_version=6, run_id="run-a", timeout=LONG_POLL_SECONDS / 2)

    assert (reply.version, reply.run_id) == (5, "run-b")


def test_republishing_the_same_version_is_a_no_op(coordinator):
    _, _, learner = coordinator

    assert learner.PublishWeights(weights(1, "run-a")).replaced
    assert not learner.PublishWeights(weights(1, "run-a")).replaced


def test_weights_without_a_config_are_refused(coordinator):
    _, _, learner = coordinator

    with pytest.raises(grpc.RpcError) as error:
        learner.PublishWeights(pb.Weights(version=1, run_id="run-a", state_dict=b"x"))

    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_it_reports_which_version_it_holds(coordinator):
    _, _, learner = coordinator
    empty = learner.CurrentVersion(pb.CurrentVersionRequest())

    learner.PublishWeights(weights(4, "run-a"))
    held = learner.CurrentVersion(pb.CurrentVersionRequest())

    assert (empty.version, empty.run_id) == (0, "")
    assert (held.version, held.run_id) == (4, "run-a")


# Rollouts and rounds.

def test_a_stale_rollout_is_refused(coordinator, rollout):
    _, actors, learner = coordinator
    learner.PublishWeights(weights(1, "run-a"))

    ack = actors.SubmitRollout(rollout_to_proto(rollout, "actor-a", "run-a", 0))

    assert not ack.accepted
    assert "stale: made with v0 of run run-a, the round is for v1 of run run-a" in ack.reason


def test_a_rollout_from_another_training_run_is_refused(coordinator, rollout):
    _, actors, learner = coordinator
    learner.PublishWeights(weights(0, "run-new"))

    ack = actors.SubmitRollout(rollout_to_proto(rollout, "actor-a", "run-old", 0))

    assert not ack.accepted and "stale" in ack.reason


def test_a_rollout_without_action_masks_is_refused(coordinator, rollout):
    _, actors, learner = coordinator
    learner.PublishWeights(weights(0, "run-a"))
    message = rollout_to_proto(rollout, "actor-a", "run-a", 0)
    message.ClearField("action_masks")

    ack = actors.SubmitRollout(message)

    assert not ack.accepted and "action masks" in ack.reason


def test_an_actor_outside_the_round_is_refused_and_told_to_wait_for_the_next(start, rollout):
    _, actors, learner = start("actor-a")
    learner.PublishWeights(weights(0, "run-a"))
    time.sleep(LEASE_SECONDS)  # past the grace after starting, when anyone's rollout is taken

    ack = actors.SubmitRollout(rollout_to_proto(rollout, "stranger", "run-a", 0))

    assert not ack.accepted and "joins the next one" in ack.reason and ack.wait_for_next


def test_the_same_actor_again_is_accepted_but_held_once(coordinator, rollout):
    running, actors, learner = coordinator
    learner.PublishWeights(weights(0, "run-a"))
    message = rollout_to_proto(rollout, "actor-a", "run-a", 0)

    first, again = actors.SubmitRollout(message), actors.SubmitRollout(message)  # a retry after a lost ack
    actors.SubmitRollout(rollout_to_proto(rollout, "actor-b", "run-a", 0))

    assert first.accepted and again.accepted and "already holding" in again.reason
    assert stream(learner) == ["actor-a", "actor-b", "end"]


def test_before_any_weights_a_submit_is_unavailable_so_the_actor_retries(coordinator, rollout):
    _, actors, _ = coordinator

    with pytest.raises(grpc.RpcError) as error:
        actors.SubmitRollout(rollout_to_proto(rollout, "actor-a", "run-a", 0))

    assert error.value.code() == grpc.StatusCode.UNAVAILABLE


def test_a_round_is_streamed_until_acked(coordinator, rollout):
    running, actors, learner = coordinator
    learner.PublishWeights(weights(0, "run-a"))
    for actor in ("actor-a", "actor-b"):
        actors.SubmitRollout(rollout_to_proto(rollout, actor, "run-a", 0))

    first = stream(learner)
    again = stream(learner)  # as a learner that died before acking would
    ack = learner.AckRound(pb.AckRoundRequest(run_id="run-a", policy_version=0))

    assert first == again == ["actor-a", "actor-b", "end"]
    assert ack.deleted
    assert not learner.AckRound(pb.AckRoundRequest(run_id="run-a", policy_version=0)).deleted


def test_a_stream_waits_for_the_round_to_fill(coordinator, rollout):
    _, actors, learner = coordinator
    learner.PublishWeights(weights(0, "run-a"))
    actors.SubmitRollout(rollout_to_proto(rollout, "actor-a", "run-a", 0))

    with pytest.raises(grpc.RpcError) as error:
        stream(learner, timeout=0.5)  # only 1 of 2 is in

    # Still waiting when the deadline passed. Which code says so is a race: the
    # client's own timer (DEADLINE_EXCEEDED), or the coordinator seeing the
    # client hang up and answering first (CANCELLED).
    assert error.value.code() in (grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.CANCELLED)


def test_more_than_one_learner_is_unimplemented(coordinator):
    _, _, learner = coordinator

    with pytest.raises(grpc.RpcError) as error:
        stream(learner, world_size=2)

    assert error.value.code() == grpc.StatusCode.UNIMPLEMENTED


# Metrics.

def test_metrics_count_rollouts_and_rounds(start, rollout):
    running, actors, learner = start("actor-a")
    assert running.metrics()["coordinator_live_actors"] == 1
    learner.PublishWeights(weights(4, "run-a"))
    actors.SubmitRollout(rollout_to_proto(rollout, "actor-a", "run-a", 3))  # stale
    actors.SubmitRollout(rollout_to_proto(rollout, "actor-a", "run-a", 4))  # fills the round
    stream(learner, version=4)
    assert running.metrics()["coordinator_round_size"] == 1
    learner.AckRound(pb.AckRoundRequest(run_id="run-a", policy_version=4))

    metrics = running.metrics()

    assert metrics['coordinator_rollouts_total{result="accepted"}'] == 1
    assert metrics['coordinator_rollouts_total{result="refused_stale"}'] == 1
    assert metrics['coordinator_rollouts_total{result="refused_not_member"}'] == 0
    assert metrics["coordinator_rounds_completed_total"] == 1
    assert metrics["coordinator_rounds_acked_total"] == 1
    assert metrics["coordinator_weights_version"] == 4


def test_it_stops_cleanly_on_sigterm(coordinator):
    running, _, _ = coordinator

    running.process.send_signal(signal.SIGTERM)

    assert running.wait(timeout=5) == 0
    assert any("stopping" in line for line in running.log)
