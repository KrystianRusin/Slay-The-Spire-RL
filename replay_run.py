"""Record a run on the headless host, or play a recorded one back.

    python3 replay_run.py record --character Defect --seed my-seed --out run.json
    python3 replay_run.py play run.json
    python3 replay_run.py watch run.json [--delay 1]

record plays one run with the newest checkpoint's policy (random weights if
there is none) and saves its recording (sts2/replay.py). play starts a fresh
host on the recording's seed, sends the same commands, prints each decision,
and stops at the first answer that differs from the recording.

watch plays the recording in the real, rendered game, through the STS2MCP mod
(docs/runbook.md, built by scripts/build_sts2mcp.sh), from the main menu: it
starts a run as the recording's character on its seed, then makes each
recorded decision once the game shows the screen it was made on, checking the
screen, act, floor, HP and gold match the recording first. Screens the
headless host resolves itself are clicked through as when the policy plays
live (sts2/live.py). Needs no Docker: plain python3 on the desktop.

In a container, with the game check first (as the other services run):
    docker compose run --rm -v ./run/train/sts2-learner:/learner:ro -v ./run/replays:/replays \\
        sts2-random python3 /opt/sts/app/replay_run.py record --checkpoints /learner/checkpoints \\
        --character Defect --seed my-seed --out /replays/run.json
"""
import argparse
import json
import os
import sys
import time
import urllib.error

from sts2.live import URL, LiveGame
from sts2.replay import Divergence, Unresolved, replay, resolve, where
from sts2.vocab import CHARACTERS

# Compared between the recording and the real game before each decision; on the map that
# opens an act (floor 0), only the screen, act and gold.
CHECKED = ("decision", "act", "floor", "hp", "gold")
CHECKED_AT_ACT_START = ("decision", "act", "gold")


def record(args):
    import torch as th

    from environment.run_env import Actor, LocalPolicy, play_run
    from model import checkpoint
    from model.custom_rollout_buffer import CustomRolloutBuffer
    from model.policy import TrainingConfig, make_model
    from sts2.env import Sts2Env
    from sts2.host import Host

    th.set_num_threads(2)
    state = checkpoint.load_latest(args.checkpoints) if args.checkpoints else None
    config = state["config"] if state else TrainingConfig()
    env = Sts2Env(gamma=config.gamma)
    model = make_model(config, env=env)
    if state:
        checkpoint.load_policy(model.policy, state["policy"])
        print(f"Policy v{state['version']} from {state['path']}", flush=True)
    else:
        print("No checkpoint: playing with random weights", flush=True)
    # The actor fills a rollout buffer as it plays; here nothing trains on it.
    buffer = CustomRolloutBuffer(buffer_size=config.n_steps, observation_space=env.observation_space,
                                 action_space=env.action_space, device=model.device, gamma=model.gamma,
                                 gae_lambda=model.gae_lambda, n_envs=1)
    actor = Actor(env, LocalPolicy(model), buffer, on_rollout_full=buffer.reset, reward_scale=config.reward_scale)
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
    from sts2.host import Host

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


def act_starts(recording):
    """act -> how many floors were climbed before it, as LiveGame.act_start."""
    last = {}
    for entry in recording["commands"]:
        at = entry.get("at") or {}
        if at.get("act") and at.get("floor") is not None:
            last[at["act"]] = max(last.get(at["act"], 0), at["floor"])
    starts, total = {}, 0
    for act in sorted(last):
        starts[act] = total
        total += last[act]
    return starts


def resume_step(recording, steps, seen):
    """The first step made from where the game is (it saves on entering a room and after a fight)."""
    before = [recording["start"]["at"]] + [entry["at"] for entry in steps[:-1]]
    for step, at in enumerate(before):
        if all(at.get(k) == seen.get(k) for k in CHECKED):
            return step
    return None


def finish(game, read=2.5, hold=8, timeout=90):
    """After the last boss: on to the game's final screen, and stay there.

    The headless host ends a win when the boss dies. The real game goes on:
    Proceed, then a scene with the Architect that offers one option at a time.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        s = game.state()
        kind = s.get("state_type")
        options = (s.get("event") or {}).get("options") or []
        if kind == "game_over":
            print("The run is over: on the final screen.", flush=True)
            time.sleep(hold)
            return True
        if kind == "rewards" and (s.get("rewards") or {}).get("can_proceed"):
            time.sleep(read)
            game.post({"action": "proceed"})
        elif kind == "event" and len(options) == 1:
            time.sleep(read)   # long enough to read the line it answers
            print(f"  [ending] {options[0].get('title')}", flush=True)
            game.post({"action": "choose_event_option", "index": options[0]["index"]})
        time.sleep(0.5)
    print("Didn't reach the final screen; the game is left where it is.", flush=True)
    return False


def watch(args):
    with open(args.recording) as f:
        recording = json.load(f)
    character = recording["character"]
    steps = [entry for entry in recording["commands"] if entry["ok"]]
    print(f"{character}, seed {recording['seed']}: recorded {recording.get('outcome')} at act "
          f"{recording.get('act')} floor {recording.get('floor')}, {len(steps)} decisions", flush=True)
    game = LiveGame(args.url, delay=args.delay)
    game.seed = recording["seed"]
    # Before 2026-12-22 the headless host never gave these (the card a Thieving
    # Hopper stole, a card removal): claiming one would change every later shuffle.
    if args.old_host:
        game.leave_rewards = ("special_card", "card_removal")
    expected, step, in_run, mismatch_since = recording["start"]["at"], 0, False, None
    resuming = args.resume

    while step < len(steps):
        try:
            s = game.state()
        except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
            print("Waiting for the game: start it with the STS2MCP mod enabled (localhost:15526)...", flush=True)
            time.sleep(3)
            continue
        kind = s.get("state_type")
        can_continue = kind == "menu" and not in_run and "continue" in [
            str(o if isinstance(o, str) else o.get("name")).lower() for o in s.get("options") or []]
        if can_continue and resuming:
            print("  [menu] continue", flush=True)
            game.post({"action": "menu_select", "option": "continue"})
            time.sleep(2)
            continue
        if can_continue:
            sys.exit("A run is in progress in the game: abandon it (main menu > Continue > Abandon), then rerun.")
        if kind == "game_over" and in_run:
            sys.exit(f"The run ended at step {step + 1} of {len(steps)}, before the recording did.")
        try:
            if game.handle_automatically(s, character):
                continue
        except RuntimeError as e:
            sys.exit(f"{e}\nThe mod needs the seed patch: rebuild it (scripts/build_sts2mcp.sh), install it, "
                     "restart the game.")
        payload = game.to_payload(s)
        if payload is None:
            time.sleep(0.5)
            continue
        if not in_run:
            in_run = True
            game.act_start.clear()
            ascension = int((s.get("run") or {}).get("ascension") or 0)
            if ascension != recording.get("ascension", 0):
                sys.exit(f"The game started at ascension {ascension}, the recording at {recording.get('ascension', 0)}: "
                         "set it on the character select screen.")

            if resuming:
                # Mid-act, the game can't say which floor its act began on; the recording can.
                game.act_start.update(act_starts(recording))
                payload = game.to_payload(s)

        seen = where(payload)
        if resuming:
            step = resume_step(recording, steps, seen)
            if step is None:
                sys.exit(f"Nothing in the recording matches where the run in the game is: {seen}")
            expected, resuming = steps[step - 1]["at"] if step else recording["start"]["at"], False
            print(f"Resuming at step {step + 1}", flush=True)
        checked = CHECKED_AT_ACT_START if expected.get("floor") == 0 else CHECKED
        different = {k: (expected.get(k), seen.get(k)) for k in checked if expected.get(k) != seen.get(k)}
        if different:
            mismatch_since = mismatch_since or time.monotonic()
            if time.monotonic() - mismatch_since < args.patience:
                time.sleep(0.3)
                continue
            message = ", ".join(f"{k} {a} in the recording, {b} in the game" for k, (a, b) in different.items())
            if not args.keep_going:
                sys.exit(f"Diverged before step {step + 1} ({steps[step]['text']}): {message}")
            print(f"  (differs: {message})", flush=True)
        entry = steps[step]
        try:
            command = resolve(entry["send"], entry.get("refs"), payload)
        except Unresolved as e:
            if time.monotonic() - (mismatch_since or time.monotonic()) >= args.patience:
                sys.exit(f"Diverged at step {step + 1} ({entry['text']}): {e}")
            mismatch_since = mismatch_since or time.monotonic()
            time.sleep(0.3)
            continue
        mismatch_since = None
        print(f"{step + 1:5}  act {seen.get('act')} floor {str(seen.get('floor')):>2}  hp {str(seen.get('hp')):>3}  "
              f"gold {str(seen.get('gold')):>4}  {entry['text']}", flush=True)
        for request in game.to_requests(command):
            reply = game.post(request)
            deadline = time.monotonic() + args.patience
            while reply.get("status") != "ok" and time.monotonic() < deadline:
                time.sleep(0.5)
                reply = game.post(request)
            if reply.get("status") != "ok":
                sys.exit(f"The game refused step {step + 1} ({entry['text']}): {reply.get('error')}")
        game.wait_until_settled(s)
        expected, step = entry["at"], step + 1
    print(f"Replayed all {len(steps)} decisions in the game.", flush=True)
    if recording.get("outcome") == "victory":
        finish(game)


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
    w = sub.add_parser("watch", help="play a recording in the real game, through the STS2MCP mod")
    w.add_argument("recording")
    w.add_argument("--url", default=URL)
    w.add_argument("--delay", type=float, default=0.5, help="seconds to pause after each action")
    w.add_argument("--patience", type=float, default=5.0,
                   help="seconds the game may differ from the recording, or refuse an action, before the replay stops")
    w.add_argument("--old-host", action="store_true",
                   help="for recordings from before 2026-12-22, when the headless host dropped some rewards")
    w.add_argument("--resume", action="store_true",
                   help="continue the unfinished run in the game (an earlier replay of this recording)")
    w.add_argument("--keep-going", action="store_true", help="report differences but carry on")
    args = parser.parse_args()
    {"record": record, "play": play, "watch": watch}[args.mode](args)


if __name__ == "__main__":
    main()
