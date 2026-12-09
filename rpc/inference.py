"""The inference service: one process runs the policy for every actor.

Each actor keeps one Decide stream open (learner.proto InferenceAPI). gRPC runs
each stream on its own thread. That thread finds the weights the request asks
for (Models), puts the request on one queue together with an empty reply slot
(a Future), and waits on the slot. One GPU thread (Batcher) takes the requests
waiting on the queue, runs those for the same weights as one batch, and puts
each row of the result in its request's slot, which wakes that stream's thread
to send it back.

If the GPU thread or the weights thread stops, or a batch gets stuck, the
process exits (run_inference.py), so it is restarted and actors waiting on it
reconnect instead of waiting forever.

Weights come from the coordinator (WeightsFollower): it waits there for each
new version and loads it in place of the last. A request for an older version
is answered with WeightsGone: the coordinator only takes rollouts made with the
newest, so the actor drops what it played and moves on.
"""
import queue
import threading
import time
from concurrent.futures import Future

import grpc
import numpy as np
import torch as th

from environment.run_env import WeightsGone
from model.policy import make_model
from rpc import learner_pb2 as pb
from rpc import learner_pb2_grpc
from rpc.codec import tensor_to_array


class Models:
    """The newest policy loaded from the coordinator, as (run_id, version) and model."""

    def __init__(self, device):
        self.device = device
        self.newest = None
        self.model = None
        self.changed = threading.Condition()

    def add(self, run_id, version, config, state_dict):
        model = make_model(config, device=self.device)
        model.policy.load_state_dict(state_dict)
        model.policy.set_training_mode(False)
        with self.changed:
            self.newest, self.model = (run_id, version), model
            self.changed.notify_all()

    def get(self, run_id, version, timeout):
        """The model for these weights, waiting up to timeout for them to be loaded.

        Raises WeightsGone if they never will be: an older version than the
        one loaded, or a training run that has been replaced. Raises
        TimeoutError if they're newer and didn't arrive in time.
        """
        deadline = time.monotonic() + timeout
        with self.changed:
            while True:
                if self.newest == (run_id, version):
                    return self.model
                if self.newest is not None:
                    newest_run, newest_version = self.newest
                    if newest_run != run_id:
                        raise WeightsGone(f"run {run_id} was replaced by run {newest_run}")
                    if version < newest_version:
                        raise WeightsGone(f"v{version} was replaced by v{newest_version}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"v{version} of run {run_id} isn't loaded yet")
                self.changed.wait(remaining)


class Batcher:
    """Runs queued decisions in batches on one thread."""

    def __init__(self, max_batch=64, gather_seconds=0.002):
        self.max_batch, self.gather_seconds = max_batch, gather_seconds
        self.queue = queue.Queue()
        self.batches = 0
        self.decisions = 0
        self.busy_since = None  # when the batch being run was taken off the queue

    def decide(self, model, observation, action_mask):
        """Queue one decision. Returns a Future of (action, log_prob, value)."""
        slot = Future()
        self.queue.put((model, observation, action_mask, slot))
        return slot

    def run_forever(self):
        while True:
            self.run_once()

    def run_once(self):
        """Wait for a request, gather what else arrives in the next gather_seconds, run them."""
        waiting = [self.queue.get()]
        self.busy_since = time.monotonic()
        deadline = self.busy_since + self.gather_seconds
        while len(waiting) < self.max_batch:
            try:
                waiting.append(self.queue.get(timeout=max(deadline - time.monotonic(), 0)))
            except queue.Empty:
                break
        by_model = {}
        for request in waiting:
            by_model.setdefault(id(request[0]), []).append(request)
        for requests in by_model.values():
            try:
                answers = self._run(requests[0][0], requests)
            except Exception as e:
                for *_, slot in requests:
                    slot.set_exception(e)
                continue
            for (*_, slot), answer in zip(requests, answers):
                slot.set_result(answer)
        self.batches += 1
        self.decisions += len(waiting)
        self.busy_since = None

    @staticmethod
    def _run(model, requests):
        device = model.device
        observations = {key: th.as_tensor(np.stack([r[1][key] for r in requests]), dtype=th.float32, device=device)
                        for key in requests[0][1]}
        masks = th.as_tensor(np.stack([r[2] for r in requests]), dtype=th.bool, device=device)
        with th.no_grad():
            distribution = model.policy.get_distribution(observations, action_masks=masks)
            actions = distribution.get_actions()
            log_probs = distribution.log_prob(actions)
            values = model.policy.predict_values(observations).flatten()
        return list(zip(actions.tolist(), log_probs.tolist(), values.tolist()))


def unhealthy(threads, batcher, stuck_seconds):
    """Why the service can no longer answer, or None if it can: one of its
    threads has died, or a batch has been running for over stuck_seconds."""
    for thread in threads:
        if not thread.is_alive():
            return f"the {thread.name} thread has stopped"
    busy_since = batcher.busy_since
    if busy_since is not None and time.monotonic() - busy_since > stuck_seconds:
        return f"a batch has been running for {time.monotonic() - busy_since:.0f}s"
    return None


class InferenceService(learner_pb2_grpc.InferenceAPIServicer):
    def __init__(self, models, batcher, weights_timeout=60.0):
        self.models, self.batcher, self.weights_timeout = models, batcher, weights_timeout

    def Decide(self, requests, context):
        for request in requests:
            try:
                model = self.models.get(request.run_id, request.policy_version, self.weights_timeout)
            except WeightsGone as e:
                context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
            except TimeoutError as e:
                context.abort(grpc.StatusCode.UNAVAILABLE, str(e))
            observation = {key: tensor_to_array(t) for key, t in request.observation.items()}
            action, log_prob, value = self.batcher.decide(
                model, observation, tensor_to_array(request.action_mask)).result()
            yield pb.DecideReply(action=action, log_prob=log_prob, value=value)


class WeightsFollower:
    """Loads each new version the coordinator holds into models."""

    def __init__(self, client, models, log=print):
        self.client, self.models, self.log = client, models, log

    def run_forever(self):
        while True:
            self.follow_once()

    def follow_once(self):
        """Wait for a version newer than the one loaded, then fetch and load it."""
        loaded = self.models.newest
        min_version = loaded[1] + 1 if loaded else 0
        version, config, _ = self.client.get_weights(min_version, version_only=True)
        if (self.client.run_id, version) == loaded:
            return
        started = time.monotonic()
        version, config, state_dict = self.client.get_weights(version)
        self.models.add(self.client.run_id, version, config, state_dict)
        self.log(f"loaded v{version} of run {self.client.run_id} in {time.monotonic() - started:.1f}s")
