"""The inference service (rpc/inference.py): batched decisions match the
actor's own, a decision waits for the weights it asks for, and an actor whose
weights are gone drops its rollout and moves on."""
import threading
import time

import grpc
import numpy as np
import pytest
import torch as th

pytest.importorskip("rpc.learner_pb2", reason="generate it from rpc/learner.proto first")

from concurrent import futures  # noqa: E402

from environment.run_env import Actor, LocalPolicy, WeightsGone, act, to_tensors  # noqa: E402
from model.custom_rollout_buffer import CustomRolloutBuffer  # noqa: E402
from model.policy import TrainingConfig, make_model  # noqa: E402
from rpc import learner_pb2_grpc  # noqa: E402
from rpc.inference import Batcher, InferenceService, Models, unhealthy  # noqa: E402
from rpc.inference_client import RemotePolicy  # noqa: E402
from sts2.env import N_ACTIONS, Sts2Env  # noqa: E402
from tests.conftest import load_sts2, sts2_fixture_names  # noqa: E402

CONFIG = TrainingConfig(n_steps=16, embed_dim=8, attention_width=32, attention_layers=2, attention_heads=4)


def screens():
    """(observation, mask) for every fixture screen: fights, rewards, map, shop, events..."""
    out = []
    for name in sts2_fixture_names():
        env = Sts2Env()
        env.update_game_state(load_sts2(name))
        out.append((env.observe(), env.action_mask()))
    return out


def loaded(config, run_id="run-a", version=1):
    th.manual_seed(0)
    model = make_model(config)
    models = Models(th.device("cpu"))
    models.add(run_id, version, config, model.policy.state_dict())
    return models, model


def local_answer(model, observation, mask, action):
    """The log_prob of action and the value, as the actor's own network computes them."""
    obs_tensor = to_tensors(observation, "cpu")
    with th.no_grad():
        distribution = model.policy.get_distribution(
            obs_tensor, action_masks=th.as_tensor(mask, dtype=th.bool).reshape(1, -1))
        log_prob = distribution.log_prob(th.tensor([action])).item()
        value = model.policy.predict_values(obs_tensor).item()
    return log_prob, value


def test_a_batch_answers_each_decision_as_the_actor_would_alone():
    models, model = loaded(CONFIG)
    batcher = Batcher(max_batch=64, gather_seconds=0.05)
    held = models.get("run-a", 1, timeout=0)
    slots = [(observation, mask, batcher.decide(held, observation, mask)) for observation, mask in screens()]
    batcher.run_once()
    assert batcher.batches == 1 and batcher.decisions == len(slots)
    for observation, mask, slot in slots:
        action, log_prob, value = slot.result(timeout=0)
        assert mask[action], "a masked action was chosen"
        local_log_prob, local_value = local_answer(model, observation, mask, action)
        assert log_prob == pytest.approx(local_log_prob, abs=1e-4)
        assert value == pytest.approx(local_value, abs=1e-4)


def test_requests_for_different_weights_are_run_with_their_own():
    models, model_1 = loaded(CONFIG, version=1)
    held_1 = models.get("run-a", 1, 0)
    th.manual_seed(1)
    model_2 = make_model(CONFIG)
    models.add("run-a", 2, CONFIG, model_2.policy.state_dict())
    batcher = Batcher(gather_seconds=0.05)
    observation, mask = screens()[0]
    first = batcher.decide(held_1, observation, mask)
    second = batcher.decide(models.get("run-a", 2, 0), observation, mask)
    batcher.run_once()
    for slot, model in ((first, model_1), (second, model_2)):
        action, log_prob, value = slot.result(timeout=0)
        assert (log_prob, value) == pytest.approx(local_answer(model, observation, mask, action), abs=1e-4)


def test_a_decision_waits_for_weights_not_loaded_yet():
    models, model = loaded(CONFIG, version=1)
    got = []
    waiter = threading.Thread(target=lambda: got.append(models.get("run-a", 2, timeout=10)))
    waiter.start()
    time.sleep(0.2)
    assert not got, "answered before v2 was loaded"
    models.add("run-a", 2, CONFIG, model.policy.state_dict())
    waiter.join(timeout=5)
    assert got and got[0] is models.model


def test_weights_older_than_the_newest_or_from_a_replaced_run_are_gone():
    models, model = loaded(CONFIG, version=1)
    models.add("run-a", 2, CONFIG, model.policy.state_dict())
    with pytest.raises(WeightsGone):
        models.get("run-a", 1, timeout=0)
    models.add("run-b", 0, CONFIG, model.policy.state_dict())
    with pytest.raises(WeightsGone):
        models.get("run-a", 3, timeout=0)


def serve(models, port=0):
    """Start an inference service for models on port (0: a free one). Returns (server, port)."""
    batcher = Batcher(gather_seconds=0.001)
    threading.Thread(target=batcher.run_forever, daemon=True).start()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    learner_pb2_grpc.add_InferenceAPIServicer_to_server(InferenceService(models, batcher, weights_timeout=1), server)
    port = server.add_insecure_port(f"localhost:{port}")
    server.start()
    return server, port


@pytest.fixture
def service():
    """An inference service on a free port with v1 of run-a loaded: (address, models, model)."""
    models, model = loaded(CONFIG, version=1)
    server, port = serve(models)
    yield f"localhost:{port}", models, model
    server.stop(0)


class Version:
    def __init__(self, run_id, version):
        self.run_id, self.version = run_id, version


def test_an_actor_gets_the_same_answers_through_the_service(service):
    address, _, model = service
    remote = RemotePolicy(address, Version("run-a", 1), N_ACTIONS)
    for observation, mask in screens():
        obs_tensor = to_tensors(observation, "cpu")
        action, value, log_prob = remote.decide(obs_tensor, mask)
        assert mask[action]
        assert (log_prob.item(), value.item()) == pytest.approx(
            local_answer(model, observation, mask, action), abs=1e-4)
    observation, _ = screens()[0]
    assert remote.value(to_tensors(observation, "cpu")).item() == pytest.approx(
        LocalPolicy(model).value(to_tensors(observation, "cpu")).item(), abs=1e-4)


def test_an_actor_on_weights_the_service_dropped_is_told_they_are_gone(service):
    address, models, model = service
    models.add("run-a", 2, CONFIG, model.policy.state_dict())
    remote = RemotePolicy(address, Version("run-a", 1), N_ACTIONS)
    observation, mask = screens()[0]
    with pytest.raises(WeightsGone):
        remote.decide(to_tensors(observation, "cpu"), mask)
    remote.weights_client.version = 2
    action, _, _ = remote.decide(to_tensors(observation, "cpu"), mask)
    assert mask[action]


def test_an_actor_whose_weights_are_gone_drops_the_rollout_and_moves_on():
    env = Sts2Env()
    env.update_game_state(load_sts2(sts2_fixture_names()[0]))
    model = make_model(CONFIG, env=env)

    class GoneOnce(LocalPolicy):
        calls = 0

        def decide(self, obs_tensor, action_mask):
            self.calls += 1
            if self.calls == 3:
                raise WeightsGone("v1 is no longer loaded")
            return super().decide(obs_tensor, action_mask)

    buffer = CustomRolloutBuffer(16, env.observation_space, env.action_space, device="cpu", n_envs=1)
    moved = []
    actor = Actor(env, GoneOnce(model), buffer, lambda: None, on_weights_gone=lambda: moved.append(True))
    for _ in range(2):
        actor.decide()
        actor._record(0.0, False)
    assert buffer.pos == 2
    actor.decide()
    assert moved == [True] and buffer.pos == 0
    actor._record(0.0, False)
    assert buffer.pos == 1


def test_the_local_policy_decides_as_before():
    env = Sts2Env()
    env.update_game_state(load_sts2(sts2_fixture_names()[0]))
    model = make_model(CONFIG, env=env)
    obs_tensor = to_tensors(env.observe(), "cpu")
    mask = env.action_mask()
    th.manual_seed(5)
    expected = act(model, obs_tensor, mask)
    th.manual_seed(5)
    got = LocalPolicy(model).decide(obs_tensor, mask)
    assert got[0] == expected[0] and th.equal(got[1], expected[1]) and th.equal(got[2], expected[2])
    assert np.asarray(mask).any()


def test_the_service_follows_the_weights_the_learner_publishes():
    import os

    from rpc import learner_pb2 as pb
    from rpc.client import ActorClient
    from rpc.codec import GRPC_OPTIONS, config_to_proto, encode_state_dict
    from rpc.inference import WeightsFollower
    from tests.stack import COORDINATOR_BIN, Coordinator

    if not os.path.exists(COORDINATOR_BIN):
        pytest.skip(f"no coordinator binary at {COORDINATOR_BIN}")
    coordinator = Coordinator()
    channel = grpc.insecure_channel(coordinator.address, options=GRPC_OPTIONS)
    try:
        learner = learner_pb2_grpc.LearnerAPIStub(channel)
        th.manual_seed(0)
        model = make_model(CONFIG)

        def publish(version):
            learner.PublishWeights(pb.Weights(version=version, run_id="run-a", config=config_to_proto(CONFIG),
                                              state_dict=encode_state_dict(model.policy.state_dict())))

        models = Models(th.device("cpu"))
        follower = WeightsFollower(ActorClient(coordinator.address, "inference", any_config=True, member=False), models,
                                   log=lambda message: None)
        publish(1)
        follower.follow_once()
        assert models.newest == ("run-a", 1)
        publish(2)
        follower.follow_once()
        assert models.newest == ("run-a", 2)
        observation, mask = screens()[0]
        held = models.get("run-a", 2, timeout=0)
        assert local_answer(held, observation, mask, int(np.flatnonzero(mask)[0])) == pytest.approx(
            local_answer(model, observation, mask, int(np.flatnonzero(mask)[0])))
    finally:
        channel.close()
        coordinator.kill()


# Failures.

def decide_in_background(remote):
    observation, mask = screens()[0]
    result = {}

    def run():
        try:
            result["action"] = remote.decide(to_tensors(observation, "cpu"), mask)[0]
        except Exception as e:  # noqa: BLE001 - handed to the test
            result["error"] = e

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, result


def test_an_actor_waits_through_the_service_restarting_and_gets_its_answer():
    models, model = loaded(CONFIG, version=1)
    server, port = serve(models)
    remote = RemotePolicy(f"localhost:{port}", Version("run-a", 1), N_ACTIONS)
    observation, mask = screens()[0]
    remote.decide(to_tensors(observation, "cpu"), mask)

    server.stop(0).wait()
    thread, result = decide_in_background(remote)
    time.sleep(1.5)
    assert thread.is_alive(), f"answered while the service was down: {result}"

    restarted, _ = serve(loaded(CONFIG, version=1)[0], port)
    try:
        thread.join(timeout=20)
        assert "error" not in result, result.get("error")
        assert mask[result["action"]]
    finally:
        restarted.stop(0)


def test_an_actor_whose_version_the_restarted_service_no_longer_holds_is_told_they_are_gone():
    models, model = loaded(CONFIG, version=1)
    server, port = serve(models)
    remote = RemotePolicy(f"localhost:{port}", Version("run-a", 1), N_ACTIONS)
    observation, mask = screens()[0]
    remote.decide(to_tensors(observation, "cpu"), mask)

    server.stop(0).wait()
    newer = Models(th.device("cpu"))
    newer.add("run-a", 2, CONFIG, model.policy.state_dict())
    restarted, _ = serve(newer, port)
    try:
        with pytest.raises(WeightsGone):
            remote.decide(to_tensors(observation, "cpu"), mask)
        remote.weights_client.version = 2
        assert mask[remote.decide(to_tensors(observation, "cpu"), mask)[0]]
    finally:
        restarted.stop(0)


def test_a_stopped_thread_or_a_stuck_batch_makes_the_service_unhealthy():
    batcher = Batcher()
    running = threading.Thread(target=threading.Event().wait, name="gpu", daemon=True)
    running.start()
    assert unhealthy([running], batcher, stuck_seconds=60) is None

    batcher.busy_since = time.monotonic() - 61
    assert "batch has been running" in unhealthy([running], batcher, stuck_seconds=60)

    batcher.busy_since = None
    stopped = threading.Thread(target=lambda: None, name="weights")
    stopped.start()
    stopped.join()
    assert unhealthy([running, stopped], batcher, stuck_seconds=60) == "the weights thread has stopped"


def test_a_batch_that_fails_still_leaves_the_batcher_idle_and_answers_with_the_error():
    batcher = Batcher(gather_seconds=0)
    slot = batcher.decide(object(), *screens()[0])
    batcher.run_once()
    assert batcher.busy_since is None
    with pytest.raises(Exception):
        slot.result(timeout=0)
