"""Measure a checkpoint: the same seeds played taking the likeliest action
(greedy) and sampling from the policy, as training does.

    python3 evaluate.py CHECKPOINT [--runs 60] [--workers 12] [--out results.jsonl]

--runs is per character and mode. Runs in the game image, with the game and
host mounted (docs/runbook.md).
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import zlib

import torch as th

from environment.run_env import Actor, LocalPolicy, act, play_run
from model.checkpoint import load_file, load_policy
from model.policy import make_model
from sts2.env import Sts2Env
from sts2.host import Host, HostError
from sts2.vocab import CHARACTERS

MODES = ("greedy", "sampled")


class Discard:
    """A rollout buffer that keeps nothing: these runs aren't trained on."""
    buffer_size = math.inf
    pos = 0

    def add(self, *step):
        pass

    def __len__(self):
        return 0


class Player(LocalPolicy):
    greedy = False

    def decide(self, obs_tensor, action_mask):
        return act(self.model, obs_tensor, action_mask, deterministic=self.greedy)


def start_worker(path):
    global actor
    th.set_num_threads(1)
    state = load_file(path)
    env = Sts2Env(gamma=state["config"].gamma)
    player = Player(make_model(state["config"], env=env))
    load_policy(player.model.policy, state["policy"])
    actor = Actor(env, player, Discard(), on_rollout_full=None)


def play(job):
    mode, character, seed, ascension = job
    actor.policy.greedy = mode == "greedy"
    th.manual_seed(zlib.crc32(seed.encode()))
    result = {"character": character, "seed": seed}
    host = None
    try:
        host = Host(log_file=open(os.devnull, "w"))
        result = play_run(actor, host, character, seed, ascension)
    except HostError as e:
        result.update(outcome="host_error", error=str(e)[:300])
    finally:
        if host is not None:
            host.close()
    for key in ("recording", "card_choices", "last_decisions"):
        result.pop(key, None)
    return {"mode": mode, **result}


def summary(runs):
    """One table line: means over the runs that finished, with standard errors."""
    done = [r for r in runs if r["outcome"] != "host_error"]
    n = len(done)
    if not n:
        return f"runs    0  errors {len(runs)}"
    floors = [r["floors_climbed"] for r in done]
    mean = sum(floors) / n
    spread = math.sqrt(sum((f - mean) ** 2 for f in floors) / max(n - 1, 1) / n)

    def share(hits):
        p = sum(hits) / n
        return f"{100 * p:5.1f}% +-{100 * math.sqrt(p * (1 - p) / n):4.1f}"

    return (f"runs {n:4d}  floors {mean:5.1f} +-{spread:3.1f}  act 2 {share([r['act'] >= 2 for r in done])}  "
            f"act 3 {share([r['act'] >= 3 for r in done])}  wins {share([r['outcome'] == 'victory' for r in done])}  "
            f"cut off {sum(r['outcome'] == 'cut_off' for r in done)}  errors {len(runs) - n}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--out", help="also write each run here, one JSON line each")
    args = parser.parse_args()

    jobs = [(mode, character, f"eval-{character}-{i}", args.ascension)
            for i in range(args.runs) for character in CHARACTERS for mode in MODES]
    results = []
    with mp.get_context("spawn").Pool(args.workers, start_worker, (args.checkpoint,)) as pool:
        out = open(args.out, "w") if args.out else None
        for result in pool.imap_unordered(play, jobs):
            results.append(result)
            if out:
                out.write(json.dumps(result) + "\n")
                out.flush()
            if len(results) % 50 == 0:
                print(f"{len(results)}/{len(jobs)} runs", flush=True)
    for character in ["all", *CHARACTERS]:
        for mode in MODES:
            runs = [r for r in results if r["mode"] == mode and character in ("all", r["character"])]
            print(f"{character:12} {mode:8} {summary(runs)}")


if __name__ == "__main__":
    main()
