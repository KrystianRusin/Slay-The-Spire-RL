"""Run the inference service: the policy on the GPU, deciding for every actor (rpc/inference.py).

Actors started with ACTOR_INFERENCE=server send it each decision instead of
running the network themselves. It follows the coordinator's weights.

Env: COORDINATOR_ADDR (host:port), INFERENCE_PORT [50053],
INFERENCE_DEVICE [auto: the GPU if there is one], INFERENCE_MAX_BATCH [64],
INFERENCE_GATHER_MS [2] how long a batch waits for more requests after the
first, INFERENCE_THREADS [128] the
most actor streams served at once, INFERENCE_STUCK_SECONDS [60] how long a batch
may run before the service exits so it gets restarted.
"""
import os
import threading
import time
from concurrent import futures

import grpc
import torch as th

from rpc import learner_pb2_grpc
from rpc.client import ActorClient
from rpc.codec import GRPC_OPTIONS
from rpc.inference import Batcher, InferenceService, Models, WeightsFollower, unhealthy

REPORT_SECONDS = 60
CHECK_SECONDS = 5


def main():
    device = os.environ.get("INFERENCE_DEVICE", "auto")
    if device == "auto":
        device = "cuda" if th.cuda.is_available() else "cpu"
    models = Models(th.device(device))
    batcher = Batcher(max_batch=int(os.environ.get("INFERENCE_MAX_BATCH", "64")),
                      gather_seconds=float(os.environ.get("INFERENCE_GATHER_MS", "2")) / 1000)
    follower = WeightsFollower(ActorClient(os.environ["COORDINATOR_ADDR"], "inference", any_config=True, member=False), models)

    threads = [threading.Thread(target=follower.run_forever, name="weights", daemon=True),
               threading.Thread(target=batcher.run_forever, name="gpu", daemon=True)]
    for thread in threads:
        thread.start()
    stuck_seconds = float(os.environ.get("INFERENCE_STUCK_SECONDS", "60"))

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=int(os.environ.get("INFERENCE_THREADS", "128"))),
                         options=GRPC_OPTIONS)
    learner_pb2_grpc.add_InferenceAPIServicer_to_server(InferenceService(models, batcher), server)
    port = int(os.environ.get("INFERENCE_PORT", "50053"))
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    print(f"inference: serving on :{port} on {device}", flush=True)

    decisions, batches, reported = 0, 0, time.monotonic()
    while True:
        time.sleep(CHECK_SECONDS)
        reason = unhealthy(threads, batcher, stuck_seconds)
        if reason:
            print(f"inference: exiting, {reason}", flush=True)
            os._exit(1)
        if time.monotonic() - reported < REPORT_SECONDS:
            continue
        reported = time.monotonic()
        new_decisions, new_batches = batcher.decisions - decisions, batcher.batches - batches
        decisions, batches = batcher.decisions, batcher.batches
        if new_batches:
            print(f"inference: {new_decisions / REPORT_SECONDS:.0f} decisions/s, "
                  f"{new_decisions / new_batches:.1f} per batch", flush=True)


if __name__ == "__main__":
    main()
