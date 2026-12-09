"""The actor's side of InferenceAPI: decisions are made by the inference service (rpc/inference.py)."""
import queue
import time

import grpc
import numpy as np
import torch as th

from environment.run_env import WeightsGone
from rpc import learner_pb2 as pb
from rpc import learner_pb2_grpc
from rpc.codec import GRPC_OPTIONS, array_to_tensor

RETRY_FIRST_SECONDS = 1
RETRY_MAX_SECONDS = 10


class RemotePolicy:
    """Decides through the inference service, with the weights weights_client last
    fetched (rpc/client.py ActorClient: its run_id and version). Holds no network.

    One Decide stream stays open: each decision sends a request and reads its
    reply. While the service can't answer (down, or not holding those weights
    yet), the decision is sent again until it can.
    """

    device = th.device("cpu")

    def __init__(self, address, weights_client, n_actions):
        self.weights_client = weights_client
        self.n_actions = n_actions
        self._channel = grpc.insecure_channel(address, options=GRPC_OPTIONS)
        self._stub = learner_pb2_grpc.InferenceAPIStub(self._channel)
        self._requests = None
        self._replies = None

    def _open(self):
        self._requests = queue.Queue()
        self._replies = self._stub.Decide(iter(self._requests.get, None), wait_for_ready=True)

    def _close(self):
        if self._requests is not None:
            self._requests.put(None)
        self._requests = self._replies = None

    def _ask(self, obs_tensor, action_mask):
        request = pb.DecideRequest(run_id=self.weights_client.run_id, policy_version=self.weights_client.version,
                                   action_mask=array_to_tensor(np.asarray(action_mask, dtype=bool).reshape(-1)))
        for key, value in obs_tensor.items():
            request.observation[key].CopyFrom(array_to_tensor(value[0].cpu().numpy()))
        delay = RETRY_FIRST_SECONDS
        while True:
            if self._replies is None:
                self._open()
            self._requests.put(request)
            try:
                return next(self._replies)
            except grpc.RpcError as e:
                self._close()
                if e.code() == grpc.StatusCode.FAILED_PRECONDITION:
                    raise WeightsGone(e.details()) from None
                if e.code() not in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                    raise
                print(f"inference service can't answer ({e.code().name}: {e.details()}), retrying in {delay}s",
                      flush=True)
                time.sleep(delay)
                delay = min(delay * 2, RETRY_MAX_SECONDS)

    def decide(self, obs_tensor, action_mask):
        reply = self._ask(obs_tensor, action_mask)
        return reply.action, th.tensor([[reply.value]]), th.tensor([reply.log_prob])

    def value(self, obs_tensor):
        return th.tensor([[self._ask(obs_tensor, np.ones(self.n_actions, dtype=bool)).value]])

    def load(self, state_dict):
        raise RuntimeError("the inference service holds the weights")
