"""Run one actor: play STS2 on the headless host and hand off rollouts.

With COORDINATOR_ADDR set, the actor fetches its starting weights from the
coordinator, submits each finished rollout back to it over gRPC, and then
waits there for the learner's next version before playing the next rollout.
It also reports each run's result to the coordinator for the dashboard.
Without it, rollouts go to a stand-in that logs and drops them, so the actor
can be tested with nothing else running.

The weights come with the learner's TrainingConfig (rollout length, gamma,
network shape), so the actor has no settings of its own. Without a
coordinator it uses the defaults in model/policy.py.

Env: COORDINATOR_ADDR (host:port), STS_ACTOR_ID [hostname],
STS2_HOST_DLL (set by the image's entrypoint), STS2_ASCENSION [0],
STS2_EPISODE_LOG [episodes.jsonl in the working directory],
STS2_HALL_OF_FAME [unset: none kept] the folder each character's best runs are
kept in, shared by all actors (sts2/hall_of_fame.py),
ACTOR_INFERENCE [local] local: run the network here; server: the inference
service at INFERENCE_ADDR (host:port) decides (run_inference.py), and only the
weights' version is fetched from the coordinator. Needs COORDINATOR_ADDR.
"""
import os
import socket
import time

from environment.run_env import run_environment
from model.policy import TrainingConfig
from sts2.hall_of_fame import HallOfFame


class LoggingSink:
    """Stands in for the coordinator: log each rollout, keep nothing."""

    def __init__(self):
        self.count = 0
        self.started = time.monotonic()

    def put(self, rollout):
        self.count += 1
        steps = rollout.pos
        elapsed = time.monotonic() - self.started
        print(f"rollout {self.count}: {steps} steps, "
              f"reward sum={rollout.rewards[:steps].sum():.1f}, "
              f"episodes ended={int(rollout.dones[:steps].sum())}, "
              f"{steps * self.count / elapsed:.2f} steps/s overall", flush=True)


def main():
    actor_id = os.environ.get("STS_ACTOR_ID") or socket.gethostname()
    coordinator_address = os.environ.get("COORDINATOR_ADDR")
    config = TrainingConfig()
    initial_state_dict = None
    next_weights = None
    stats = None
    policy_version = None
    policy = None
    on_weights_gone = None
    remote = os.environ.get("ACTOR_INFERENCE", "local") == "server"

    if coordinator_address:
        # Imported here so the standalone mode doesn't need the generated gRPC code.
        from rpc.client import ActorClient
        from rpc.codec import state_dict_digest
        from rpc.stats import StatsReporter

        sink = ActorClient(coordinator_address, actor_id)
        stats = StatsReporter(coordinator_address, actor_id)

        def policy_version():
            return sink.version

        if remote:
            from rpc.inference_client import RemotePolicy
            from sts2.env import Sts2Env

            inference_address = os.environ["INFERENCE_ADDR"]
            version, config, _ = sink.get_weights(version_only=True)
            policy = RemotePolicy(inference_address, sink, Sts2Env().action_space.n)
            print(f"actor {actor_id}: deciding through {inference_address}, weights v{version}, {config}", flush=True)

            def next_weights():
                started = time.monotonic()
                sink.next_weights(version_only=True)
                print(f"actor {actor_id}: now on weights v{sink.version}, "
                      f"waited {time.monotonic() - started:.1f}s", flush=True)

            def on_weights_gone():
                sink.get_weights(version_only=True)
                print(f"actor {actor_id}: moved on to weights v{sink.version}", flush=True)
        else:
            version, config, initial_state_dict = sink.get_weights()
            print(f"actor {actor_id}: loaded weights v{version} from {coordinator_address}, "
                  f"sha={state_dict_digest(initial_state_dict)}, {config}", flush=True)

            def next_weights():
                started = time.monotonic()
                state_dict = sink.next_weights()
                print(f"actor {actor_id}: loaded weights v{sink.version}, "
                      f"sha={state_dict_digest(state_dict)}, waited {time.monotonic() - started:.1f}s", flush=True)
                return state_dict
    else:
        print(f"actor {actor_id}: no COORDINATOR_ADDR, rollouts are logged and dropped", flush=True)
        sink = LoggingSink()

    run_environment(
        env_id=actor_id,
        experience_queue=sink,
        config=config,
        initial_state_dict=initial_state_dict,
        next_weights=next_weights,
        ascension=int(os.environ.get("STS2_ASCENSION", "0")),
        episode_log=os.environ.get("STS2_EPISODE_LOG", "episodes.jsonl"),
        stats=stats,
        policy_version=policy_version,
        hall_of_fame=HallOfFame(os.environ["STS2_HALL_OF_FAME"]) if os.environ.get("STS2_HALL_OF_FAME") else None,
        policy=policy,
        on_weights_gone=on_weights_gone,
    )


if __name__ == "__main__":
    main()
