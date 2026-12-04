"""The learner's side of the rounds: stream one from the coordinator, and ack it once trained on."""
import sys
import time

import grpc

from rpc import learner_pb2 as pb
from rpc import learner_pb2_grpc
from rpc.codec import GRPC_OPTIONS

# Worth reconnecting for: the coordinator is down or restarting, or dropped the round mid-stream.
RETRY_CODES = (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED, grpc.StatusCode.ABORTED)
RETRY_FIRST_SECONDS = 1
RETRY_MAX_SECONDS = 10
ACK_TIMEOUT = 30


def log(message):
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


class Closed(Exception):
    """close() was called while waiting on the coordinator."""


class RoundClient:
    def __init__(self, address):
        self.address = address
        self._channel = grpc.insecure_channel(address, options=GRPC_OPTIONS)
        self._stub = learner_pb2_grpc.LearnerAPIStub(self._channel)
        self._closed = False

    def _retrying(self, attempt):
        """attempt(), again after a pause for as long as the coordinator can't be reached."""
        delay = RETRY_FIRST_SECONDS
        while True:
            try:
                return attempt()
            except (grpc.RpcError, ValueError) as e:  # ValueError: a call on a closed channel
                if self._closed:
                    raise Closed() from e
                if not isinstance(e, grpc.RpcError) or e.code() not in RETRY_CODES:
                    raise
                log(f"learner: coordinator at {self.address} failed ({e.code().name}: {e.details()}), "
                    f"retrying in {delay}s")
                time.sleep(delay)
                delay = min(delay * 2, RETRY_MAX_SECONDS)

    def receive(self, run_id, version, take):
        """Stream the round for (run_id, version), calling take(pb.Rollout) on each rollout.

        Returns once the end marker arrives. If the stream breaks, the round is
        asked for again and sent from the start, so take can see a rollout twice
        and must keep only the first.
        """
        request = pb.StreamRolloutsRequest(run_id=run_id, policy_version=version, rank=0, world_size=1)

        def attempt():
            # No deadline: waiting for every actor takes as long as their rollouts do.
            for item in self._stub.StreamRollouts(request, wait_for_ready=True):
                if item.HasField("end"):
                    return
                take(item.rollout)
            raise RuntimeError("the round's stream ended without its end marker")

        self._retrying(attempt)

    def ack(self, run_id, version):
        """Tell the coordinator the round for (run_id, version) is trained on and checkpointed."""
        request = pb.AckRoundRequest(run_id=run_id, policy_version=version)
        return self._retrying(lambda: self._stub.AckRound(request, timeout=ACK_TIMEOUT, wait_for_ready=True))

    def close(self):
        """Hang up; a receive() or ack() in progress raises Closed."""
        self._closed = True
        self._channel.close()
