"""Record a run on the headless host, or play a recorded one back.

    python3 replay_run.py record --character Defect --seed my-seed --out run.json
    python3 replay_run.py play run.json

record plays one run with the newest checkpoint's policy (random weights if
there is none) and saves its recording (sts2/replay.py). play starts a fresh
host on the recording's seed, sends the same commands, prints each decision,
and stops at the first answer that differs from the recording.

In a container, with the game check first (as the other services run):
    docker compose run --rm -v ./run/train/sts2-learner:/learner:ro -v ./run/replays:/replays \\
        sts2-random python3 /opt/sts/app/replay_run.py record --checkpoints /learner/checkpoints \\
        --character Defect --seed my-seed --out /replays/run.json
"""
import argparse
import json
import os
import sys

import torch as th

from environment.run_env import Actor, play_run
from model import checkpoint
from model.custom_rollout_buffer import CustomRolloutBuffer
from model.policy import TrainingConfig, make_model
from sts2.env import Sts2Env
from sts2.host import Host
from sts2.replay import Divergence, replay
from sts2.vocab import CHARACTERS


def record(args):
    state = checkpoint.load_latest(args.checkpoints) if args.checkpoints else None
    config = state["config"] if state else TrainingConfig()
    env = Sts2Env(gamma=config.gamma)
    model = make_model(config, env=env)
    if state:
        model.policy.load_state_dict(state["policy"])
        print(f"Policy v{state['version']} from {state['path']}", flush=True)
    else:
        print("No checkpoint: playing with random weights", flush=True)
    # The actor fills a rollout buffer as it plays; here nothing trains on it.
    buffer = CustomRolloutBuffer(buffer_size=config.n_steps, observation_space=env.observation_space,
                                 action_space=env.action_space, device=model.device, gamma=model.gamma,
                                 gae_lambda=model.gae_lambda, n_envs=1)
    actor = Actor(env, model, buffer, on_rollout_full=buffer.reset, reward_scale=config.reward_scale)
    host = Host(log_file=open(os.devnull, "w"))
    try:
        result = play_run(actor, host, args.character, args.seed)
    finally:
        host.close()
    recording = result["recording"]
    if state:
        recording["policy_version"] = state["version"]
    with open(args.out, "w") as f:
        json.dump(recording, f)
    print(f"{result['outcome']}: act {result['act']} floor {result['floor']}, {result['steps']} decisions, "
          f"{len(recording['commands'])} commands -> {args.out}", flush=True)


def play(args):
    with open(args.recording) as f:
        recording = json.load(f)
    print(f"{recording['character']}, seed {recording['seed']}: recorded {recording.get('outcome')} "
          f"at act {recording.get('act')} floor {recording.get('floor')}", flush=True)

    def show(step, entry, reply):
        if args.quiet or entry is None:
            return
        at = entry.get("at") or {}
        print(f"{step:5}  act {at.get('act')} floor {str(at.get('floor')):>2}  "
              f"hp {str(at.get('hp')):>3}  gold {str(at.get('gold')):>4}  "
              f"{entry['text']}" + ("" if entry["ok"] else "  (refused)"), flush=True)

    host = Host(log_file=open(os.devnull, "w"))
    try:
        replay(recording, host, on_step=show)
    except Divergence as e:
        sys.exit(f"Diverged at {e}")
    finally:
        host.close()
    print(f"Replayed all {len(recording['commands'])} commands: every answer matched the recording.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("record", help="play one run and save its recording")
    r.add_argument("--character", choices=CHARACTERS, required=True)
    r.add_argument("--seed", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--checkpoints", help="folder of learner checkpoints (default: random weights)")
    p = sub.add_parser("play", help="replay a recording on a fresh host")
    p.add_argument("recording")
    p.add_argument("--quiet", action="store_true", help="only report the outcome")
    args = parser.parse_args()
    th.set_num_threads(2)
    record(args) if args.mode == "record" else play(args)


if __name__ == "__main__":
    main()
