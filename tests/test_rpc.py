"""The contract end to end: message encoding, then a real coordinator and learner
with actors submitting rollouts and fetching weights.

Needs the code generated from rpc/learner.proto, which the image build creates.
"""
import threading
import time

import numpy as np
import pytest
import torch as th

pytest.importorskip("rpc.learner_pb2", reason="generate it from rpc/learner.proto first")

import run_learner  # noqa: E402
from model.policy import TrainingConfig, make_model  # noqa: E402
from rpc import learner_pb2 as pb  # noqa: E402
from rpc.codec import (BUFFER_FIELDS, config_from_proto, config_to_proto,  # noqa: E402
                       decode_state_dict, encode_state_dict, rollout_from_proto,
                       rollout_to_proto, state_dict_digest)
from tests.rollouts import fill, make_buffer, play  # noqa: E402
from tests.stack import LONG_POLL_SECONDS, eventually, stack, wait_for_version  # noqa: E402,F401


@pytest.fixture
def rollout(observation_space):
    return fill(make_buffer(observation_space, size=16))


# Encoding.

def test_a_rollout_survives_the_round_trip_exactly(rollout):
    message = pb.Rollout.FromString(rollout_to_proto(rollout, "actor-a", "run-a", 3).SerializeToString())

    decoded = rollout_from_proto(message)

    assert (decoded["actor_id"], decoded["run_id"], decoded["policy_version"], decoded["n_steps"]) == \
        ("actor-a", "run-a", 3, 16)
    assert decoded["observations"].keys() == rollout.observations.keys()
    for key, array in rollout.observations.items():
        np.testing.assert_array_equal(decoded["observations"][key], array)
        assert decoded["observations"][key].dtype == array.dtype
    for field, attribute in BUFFER_FIELDS.items():
        np.testing.assert_array_equal(decoded[field], getattr(rollout, attribute))
    np.testing.assert_array_equal(decoded["action_masks"], rollout.action_masks)
    assert decoded["action_masks"].dtype == bool


def test_only_the_filled_steps_are_sent(observation_space):
    buffer = make_buffer(observation_space, size=16)
    filled = fill(make_buffer(observation_space, size=16))
    for key in buffer.observations:
        buffer.observations[key][:5] = filled.observations[key][:5]
    buffer.pos = 5

    decoded = rollout_from_proto(rollout_to_proto(buffer, "actor-a", "run-a", 0))

    assert decoded["n_steps"] == 5
    assert all(array.shape[0] == 5 for array in decoded["observations"].values())


def test_a_rollout_with_a_short_array_is_refused(rollout):
    message = rollout_to_proto(rollout, "actor-a", "run-a", 0)
    message.n_steps = 17

    with pytest.raises(ValueError, match="expected 17 steps"):
        rollout_from_proto(message)


def test_weights_survive_the_round_trip_and_the_digest_tracks_them():
    state_dict = make_model(TrainingConfig()).policy.state_dict()

    decoded = decode_state_dict(encode_state_dict(state_dict))

    assert state_dict_digest(decoded) == state_dict_digest(state_dict)
    first = next(iter(decoded))
    decoded[first] = decoded[first] + 1
    assert state_dict_digest(decoded) != state_dict_digest(state_dict)


def test_auto_picks_the_gpu_only_when_torch_sees_one(monkeypatch):
    monkeypatch.setattr(th.cuda, "is_available", lambda: False)
    assert run_learner.pick_device("auto") == "cpu"
    assert run_learner.pick_device(None) == "cpu"
    monkeypatch.setattr(th.cuda, "is_available", lambda: True)
    assert run_learner.pick_device("auto") == "cuda"
    assert run_learner.pick_device("cpu") == "cpu"  # asked for by name: kept


def test_a_config_survives_the_round_trip_exactly():
    config = TrainingConfig(n_steps=512, gamma=0.9, ent_coef=0.01, attention_layers=2,
                            reward_scale=0.05)

    message = pb.PolicyConfig.FromString(config_to_proto(config).SerializeToString())

    assert config_from_proto(message) == config


# The running system.

# A config unlike the defaults, so the tests notice if an actor ignores what the learner sent.
LEARNER_CONFIG = TrainingConfig(n_steps=256, gamma=0.9, embed_dim=8, attention_width=32, attention_layers=1, attention_heads=2)


@pytest.fixture
def start(stack):
    """start(round_size) -> (learner, connect): a coordinator with that round size and a learner on it."""
    def start(round_size=1):
        stack.start_coordinator(round_size)
        return stack.start_learner(LEARNER_CONFIG), stack.client

    return start


def test_an_actor_gets_the_learners_exact_weights(start):
    learner, connect = start()
    client = connect("actor-a")

    version, config, state_dict = client.get_weights()

    assert (version, client.run_id) == (0, learner.run_id)
    assert config == LEARNER_CONFIG
    assert state_dict_digest(state_dict) == state_dict_digest(learner.policy.state_dict())


def test_an_actor_builds_the_learners_network_from_the_config_it_was_sent(start):
    learner, connect = start()
    _, config, state_dict = connect("actor-a").get_weights()

    actor_model = make_model(config)  # what run_environment does
    actor_model.policy.load_state_dict(state_dict)

    assert state_dict_digest(actor_model.policy.state_dict()) == state_dict_digest(learner.policy.state_dict())
    assert (actor_model.n_steps, actor_model.gamma) == (256, 0.9)
    # a network built with other sizes can't take the learner's weights
    with pytest.raises(RuntimeError):
        make_model(TrainingConfig(embed_dim=8, attention_width=64, attention_layers=1, attention_heads=2)).policy.load_state_dict(state_dict)


def test_submitting_before_fetching_weights_is_an_error(start, rollout):
    _, connect = start()

    with pytest.raises(RuntimeError, match="get_weights"):
        connect("actor-a").put(rollout)


def test_a_full_round_trains_and_publishes_the_next_version(start, rollout):
    learner, connect = start()
    client = connect("actor-a")
    client.get_weights()
    before = state_dict_digest(learner.policy.state_dict())

    assert client.put(rollout).accepted
    wait_for_version(learner, 1)

    version, _, state_dict = client.get_weights()
    assert version == 1
    assert state_dict_digest(state_dict) != before
    assert learner.last_stats.steps == 16


def test_the_learner_waits_for_every_actor_and_trains_on_all_their_steps(start, rollout):
    learner, connect = start(round_size=2)
    first, second = connect("actor-a"), connect("actor-b")
    first.get_weights()
    second.get_weights()

    first.put(rollout)
    time.sleep(0.3)
    assert learner.version == 0
    second.put(rollout)
    wait_for_version(learner, 1)

    assert learner.last_stats.steps == 32


def test_a_rollout_from_before_the_update_is_refused_as_stale(start, rollout):
    learner, connect = start()
    client = connect("actor-a")
    client.get_weights()
    client.put(rollout)
    wait_for_version(learner, 1)

    ack = client.put(rollout)  # still tagged v0

    assert not ack.accepted
    assert "made with v0" in ack.reason


def test_the_learner_acks_each_round_after_training_on_it(start, stack, rollout):
    learner, connect = start()
    client = connect("actor-a")
    client.get_weights()

    client.put(rollout)
    wait_for_version(learner, 1)

    eventually(lambda: stack.coordinator.logged("acked the round for v0 (deleted=true)") == 1,
               "the learner never acked v0's round")


def test_a_rollout_the_network_cant_use_is_dropped_and_the_rest_trained_on(start, rollout, observation_space):
    learner, connect = start(round_size=2)
    good, bad = connect("actor-good"), connect("actor-bad")
    good.get_weights()
    bad.get_weights()
    wrong = make_buffer(observation_space, size=16)
    key = next(iter(wrong.observations))
    wrong.observations[key] = np.zeros((16, 3), dtype=np.float32)
    wrong.pos = 16

    assert bad.put(wrong).accepted  # only the learner knows the network's shapes
    good.put(rollout)
    wait_for_version(learner, 1)

    assert learner.dropped == 1
    assert learner.last_stats.steps == 16


def test_a_round_with_nothing_usable_is_acked_then_stops_the_learner(start, stack, observation_space):
    learner, connect = start()
    client = connect("actor-a")
    client.get_weights()
    wrong = make_buffer(observation_space, size=16)
    wrong.observations[next(iter(wrong.observations))] = np.zeros((16, 3), dtype=np.float32)
    wrong.pos = 16

    client.put(wrong)
    eventually(lambda: learner.error is not None, "the learner kept going with nothing to train on")

    assert isinstance(learner.error, run_learner.NothingToTrain)
    assert stack.coordinator.logged("acked the round for v0 (deleted=true)") == 1
    assert learner.version == 0


def test_a_training_failure_stops_the_learner(start, rollout, monkeypatch):
    monkeypatch.setattr(run_learner, "train", lambda *args, **kwargs: 1 / 0)
    learner, connect = start()
    client = connect("actor-a")
    client.get_weights()

    client.put(rollout)

    eventually(lambda: learner.error is not None, "the learner kept going after training failed")
    assert isinstance(learner.error, ZeroDivisionError)


def test_the_first_ratio_is_1_when_the_actor_played_with_the_learners_weights(start):
    learner, connect = start()
    client = connect("actor-a")
    _, config, state_dict = client.get_weights()
    actor_model = make_model(config)
    actor_model.policy.load_state_dict(state_dict)

    client.put(play(actor_model))
    wait_for_version(learner, 1)

    assert learner.last_stats.first_ratio_error_max < 1e-4


def test_the_first_ratio_is_not_1_when_the_actor_played_with_other_weights(start):
    learner, connect = start()
    client = connect("actor-a")
    _, config, state_dict = client.get_weights()
    other = make_model(config)
    other.policy.load_state_dict(state_dict)
    # Shift the action logits so the two policies surely disagree. Two fresh
    # random networks can by chance be within 1% of each other here.
    generator = th.Generator().manual_seed(0)
    with th.no_grad():
        for parameter in other.policy.action_net.parameters():
            parameter.add_(th.randn(parameter.shape, generator=generator))

    client.put(play(other))
    wait_for_version(learner, 1)

    assert learner.last_stats.first_ratio_error_max > 1e-2


def test_an_actor_waits_for_the_version_its_rollout_goes_into(start, rollout):
    learner, connect = start()
    client = connect("actor-a")
    client.get_weights()
    client.put(rollout)

    state_dict = client.next_weights()  # returns once the update is published

    assert client.version == 1
    assert state_dict_digest(state_dict) == state_dict_digest(learner.policy.state_dict())


def test_waiting_outlasts_the_long_poll_by_asking_again(start, rollout):
    learner, connect = start(round_size=2)
    first, second = connect("actor-a"), connect("actor-b")
    first.get_weights()
    second.get_weights()
    first.put(rollout)
    got = {}
    waiter = threading.Thread(target=lambda: got.setdefault("weights", first.next_weights()))
    waiter.start()

    time.sleep(LONG_POLL_SECONDS * 4)  # several long polls come back empty meanwhile
    assert "weights" not in got
    second.put(rollout)
    waiter.join(timeout=30)

    assert first.version == 1
    assert "weights" in got


def test_after_a_refused_rollout_the_actor_takes_the_current_version(start, rollout):
    _, connect = start()
    client = connect("actor-a")
    client.get_weights()
    client.version = 7
    assert not client.put(rollout).accepted

    client.next_weights()  # doesn't wait for v8

    assert client.version == 0
