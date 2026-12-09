"""The actor's side of learner.proto: weights come from the coordinator, and rollouts go back to it."""
import threading
import time

import grpc

from rpc import learner_pb2 as pb
from rpc import learner_pb2_grpc
from rpc.codec import GRPC_OPTIONS, config_from_proto, decode_state_dict, rollout_to_proto

# How long one call may take. Longer than the coordinator's long poll (30 s),
# and while it is unreachable a call waits this long for it to come back.
CALL_TIMEOUT = 60

# The coordinator is down, restarting, or has no weights yet: wait and try again rather than crash.
RETRY_CODES = (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)
RETRY_FIRST_SECONDS = 1
RETRY_MAX_SECONDS = 10
HEARTBEAT_SECONDS = 5  # the coordinator drops an actor from rounds after a lease (30 s) without one


class LearnerRestartedWithNewConfig(Exception):
    """A new training run uses a different network or settings than this actor built."""


class ActorClient:
    """Fetches weights from the coordinator and submits rollouts to it.

    Has the same put() as the experience queue run_environment expects, so the
    actor hands it finished rollouts without knowing they leave the process.
    Calls ride out the coordinator going away: they are retried until it is back.
    With any_config, weights for a different network are accepted too (the
    inference service builds a network per version).

    A member (an actor) registers with the coordinator on its first fetch and
    then heartbeats on a background thread, so rounds wait for it while it's
    alive and go on without it once it stops. If the coordinator doesn't know
    it any more (it restarted), the heartbeat registers it again.
    """

    def __init__(self, coordinator_address, actor_id, any_config=False, member=True,
                 heartbeat_seconds=HEARTBEAT_SECONDS):
        self.actor_id = actor_id
        self.any_config = any_config
        self.member = member
        self.heartbeat_seconds = heartbeat_seconds
        self._heartbeats = None
        self._stop = threading.Event()
        self._channel = grpc.insecure_channel(coordinator_address, options=GRPC_OPTIONS)
        self.stub = learner_pb2_grpc.ActorAPIStub(self._channel)
        self.version = None  # the weights last fetched: their version,
        self.run_id = ""  # their training run,
        self.config = None  # and the config they came with
        self.last_accepted = False  # whether the last submitted rollout was accepted
        self.wait_for_next = False  # whether the last refusal said to play the next version

    def _call(self, method, request):
        """method(request), retried with backoff for as long as the coordinator can't answer."""
        delay = RETRY_FIRST_SECONDS
        while True:
            try:
                # wait_for_ready: while the coordinator is down, wait for it instead of failing at once.
                return method(request, timeout=CALL_TIMEOUT, wait_for_ready=True)
            except grpc.RpcError as e:
                if e.code() not in RETRY_CODES:
                    raise
                print(f"coordinator unavailable ({e.code().name}: {e.details()}), retrying in {delay}s", flush=True)
                time.sleep(delay)
                delay = min(delay * 2, RETRY_MAX_SECONDS)

    def register(self):
        """Join the coordinator's rounds and start heartbeating. Returns the
        version to play the first rollout with (0: nothing published yet)."""
        reply = self._call(self.stub.Register, pb.RegisterRequest(actor_id=self.actor_id))
        print(f"registered with the coordinator, first rollout with v{reply.first_version}", flush=True)
        if self._heartbeats is None:
            self._heartbeats = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._heartbeats.start()
        return reply.first_version

    def _heartbeat_loop(self):
        while not self._stop.wait(self.heartbeat_seconds):
            try:
                reply = self.stub.Heartbeat(pb.HeartbeatRequest(actor_id=self.actor_id), timeout=self.heartbeat_seconds)
                if not reply.known:
                    registration = self.stub.Register(pb.RegisterRequest(actor_id=self.actor_id),
                                                      timeout=self.heartbeat_seconds)
                    print(f"registered with the coordinator again, next rollout in v{registration.first_version}'s "
                          f"round or later", flush=True)
            except grpc.RpcError:
                pass  # unreachable: the next heartbeat tries again

    def close(self):
        """Stop heartbeating: the coordinator drops this actor from rounds once its lease runs out."""
        self._stop.set()

    def get_weights(self, min_version=0, version_only=False):
        """Fetch the policy, waiting until it is at least min_version.

        If a new training run has started since the last fetch, returns its
        weights straight away, whatever min_version was. Returns
        (version, config, state_dict); with version_only, state_dict is None.
        A member's first call registers it, and waits for the version it was
        told to start at.
        """
        if self.member and self._heartbeats is None:
            min_version = max(min_version, self.register())
        while True:
            request = pb.GetWeightsRequest(actor_id=self.actor_id, min_version=min_version, run_id=self.run_id,
                                           version_only=version_only)
            reply = self._call(self.stub.GetWeights, request)
            if reply.HasField("config"):
                break
            # The coordinator held the call as long as it would; ask again.
        config = config_from_proto(reply.config)
        if self.run_id and reply.run_id != self.run_id:
            print(f"new training run ({self.run_id} -> {reply.run_id}), now on v{reply.version}", flush=True)
        if self.config is not None and config != self.config and not self.any_config:
            # This actor's network was built for the old config; the new weights won't fit.
            raise LearnerRestartedWithNewConfig(f"was {self.config}, now {config}")
        self.version, self.config, self.run_id = reply.version, config, reply.run_id
        return reply.version, config, None if version_only else decode_state_dict(reply.state_dict)

    def put(self, rollout):
        """Submit one finished rollout, tagged with the weights it was played with."""
        if self.version is None:
            raise RuntimeError("get_weights() must be called before submitting rollouts")
        message = rollout_to_proto(rollout, self.actor_id, self.run_id, self.version)
        ack = self._call(self.stub.SubmitRollout, message)
        self.last_accepted = ack.accepted
        self.wait_for_next = ack.wait_for_next
        status = "accepted" if ack.accepted else "REFUSED"
        note = f" ({ack.reason})" if ack.reason else ""
        print(f"rollout submitted: {message.n_steps} steps, v{self.version}, {status}{note}", flush=True)
        return ack

    def next_weights(self, version_only=False):
        """The weights to play the next rollout with. Blocks until they exist.

        After an accepted rollout that's the next version, which the learner
        publishes once the round is complete; also after a refusal that says
        the actor isn't in this round. After any other refusal, it's whatever
        is current. The config can't change underneath the actor, so
        only the weights are returned (None with version_only: only the
        version moves on).
        """
        min_version = self.version + 1 if self.last_accepted or self.wait_for_next else 0
        _, _, state_dict = self.get_weights(min_version, version_only)
        return state_dict
