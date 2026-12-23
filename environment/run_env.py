"""The actor loop: play STS2 runs on the headless host with the current policy,
and hand each full rollout off for training.

Each run gets its own host process (the host can't start a second run). The
loop asks the Actor for a command, sends it, and tells the Actor how the host
answered: with the next payload (accepted), with an error (refused), or not at
all (the host died). A pick that adds a card to a selection that isn't full
yet needs no host at all, and is handled by the Actor alone.
"""
import copy
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import torch as th

from model.custom_rollout_buffer import CustomRolloutBuffer
from model.policy import TrainingConfig, make_model
from sts2.env import Sts2Env, bought_nothing
from sts2.host import Host, HostError
from sts2.metrics import FightTracker, PlayTracker, ProgressTracker, card_reward_choice, report_episode
from sts2.replay import Recorder
from sts2.vocab import CHARACTERS

# A run that hasn't ended after this many decisions is cut off: a policy that
# found a loop (buy, refuse, buy...) mustn't stall its actor forever. Real runs
# are far shorter (measured: 99.9% under ~750 decisions, the longest act 3 run
# ~1,350), and every decision past that is spent going round a loop.
MAX_RUN_STEPS = int(os.environ.get("STS2_MAX_RUN_STEPS", "1500"))
# A run is also cut off once it has spent this long waiting for the host's
# replies. Normal runs spend a few seconds; an engine stuck answering each
# end_turn only after its 5 s wait would otherwise take hours to reach
# MAX_RUN_STEPS. Time waiting for weights or the policy isn't counted.
MAX_RUN_HOST_SECONDS = float(os.environ.get("STS2_MAX_RUN_HOST_SECONDS", "300"))
# Refusals in a row on one payload before the run is abandoned as stuck.
MAX_REFUSALS = 20


def hand_off_rollout(rollout_buffer, experience_queue):
    """Queue a completed rollout for the learner and clear the buffer for the next one."""
    # Queue.put may pickle on a background thread, so it must get a copy the reset cannot reach.
    experience_queue.put(copy.deepcopy(rollout_buffer))
    rollout_buffer.reset()


def act(model, obs_tensor, action_mask, deterministic=False):
    """Sample an action from the masked policy. Returns (action, value, log_prob).

    log_prob is taken from the same masked distribution the action was drawn
    from, which is what the learner recomputes for the PPO ratio.
    """
    mask = th.as_tensor(action_mask, dtype=th.bool, device=model.device).reshape(1, -1)
    with th.no_grad():
        distribution = model.policy.get_distribution(obs_tensor, action_masks=mask)
        action = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(action)
        value = model.policy.predict_values(obs_tensor)
    return int(action.item()), value, log_prob


def to_tensors(obs, device):
    return {key: th.as_tensor(value, dtype=th.float32).unsqueeze(0).to(device) for key, value in obs.items()}


class WeightsGone(Exception):
    """The weights this rollout is played with can no longer be used to decide."""


class LocalPolicy:
    """Decides with a network held in this process."""

    def __init__(self, model):
        self.model = model
        self.device = model.device

    def decide(self, obs_tensor, action_mask):
        return act(self.model, obs_tensor, action_mask)

    def value(self, obs_tensor):
        with th.no_grad():
            return self.model.policy.predict_values(obs_tensor)

    def load(self, state_dict):
        self.model.policy.load_state_dict(state_dict)


class Actor:
    """Chooses actions for the current payload and records PPO steps.

    An action is only finished once the game answers it: the reply says what
    reward it earned and whether it ended the run. So the chosen step is held
    as the candidate until accepted() (or internal()) records it; refused()
    drops it and the next decide() picks again without it.

    on_rollout_full() is called each time the buffer fills, after the returns
    are computed and before the next action is chosen, so it can hand the
    rollout off and swap in new weights.

    policy decides (LocalPolicy, or rpc/inference_client.py RemotePolicy). If
    it raises WeightsGone, the steps recorded so far are dropped and
    on_weights_gone() moves the policy onto weights it can use; the rollout
    starts again from this decision.
    """

    def __init__(self, env, policy, buffer, on_rollout_full, reward_scale=1.0, on_weights_gone=None):
        self.env = env
        self.policy = policy
        self.buffer = buffer
        self.on_rollout_full = on_rollout_full
        self.on_weights_gone = on_weights_gone
        self.reward_scale = reward_scale
        self.candidate = None  # (obs_tensor, action, value, log_prob, mask)
        self.command = None  # the candidate's command
        self.episode_reward = 0.0
        self.episode_steps = 0

    def begin_run(self, character, ascension, first_state):
        self.env.begin_run(character, ascension)
        self.env.update_game_state(first_state)
        self.episode_reward, self.episode_steps = 0.0, 0

    def decide(self):
        """Pick an action for the current payload. Returns (action, command); command None = no host needed."""
        obs_tensor = to_tensors(self.env.observe(), self.policy.device)
        commands = self.env.commands()
        mask = self.env.action_mask()
        try:
            action, value, log_prob = self.policy.decide(obs_tensor, mask)
        except WeightsGone as e:
            print(f"dropping the {self.buffer.pos} steps of this rollout: {e}", flush=True)
            self.buffer.reset()
            self.on_weights_gone()
            action, value, log_prob = self.policy.decide(obs_tensor, mask)
        self.candidate = (obs_tensor, action, value, log_prob, mask)
        self.command = commands[action]
        return action, self.command

    def accepted(self, reply):
        """The host carried out the candidate and answered with reply."""
        previous = self.env.state
        self.env.update_game_state(reply, self.command)
        reward = self.env.calculate_reward(previous, reply)
        self._record(reward, self.env.is_done(reply))

    def internal(self):
        """The candidate needs no host: apply it here (a selection pick)."""
        self.env.apply_internal(self.candidate[1])
        self._record(self.env.calculate_reward(None, None), False)

    def refused(self):
        """The host refused the candidate. Don't record it, and don't offer it again for this payload."""
        self.env.refused.add(self.candidate[1])
        self.candidate = None

    def cut_off(self):
        """The run ends without a game over (host died, stuck, too long): mark its last step as the end."""
        self.candidate = None
        if self.episode_steps > 0 and self.buffer.pos > 0:
            self.buffer.dones[self.buffer.pos - 1] = 1.0

    def _record(self, reward, done):
        obs_tensor, action, value, log_prob, mask = self.candidate
        self.candidate = None
        self.episode_reward += reward  # unscaled, for the logs
        self.episode_steps += 1
        self.buffer.add(obs_tensor, th.tensor(action, dtype=th.long), reward * self.reward_scale, done,
                        value, log_prob, mask)
        if len(self.buffer) >= self.buffer.buffer_size:
            last_value = self.policy.value(to_tensors(self.env.observe(), self.policy.device))
            self.buffer.compute_returns_and_advantage(last_values=last_value, dones=done)
            self.on_rollout_full()


def launch(make_host, character, seed, ascension=0):
    """A fresh host with a run started on it. Returns (host, first payload)."""
    host = make_host()
    try:
        return host, host.start_run(character, seed, ascension)
    except BaseException:
        host.close()
        raise


def play_run(actor, host, character, seed, ascension=0, first_state=None):
    """Play one run on host to the end. Returns a result dict for the logs.

    first_state is the start_run reply, if the run was already started (see
    launch). The result's "recording" holds the commands that played the run,
    to replay it (sts2/replay.py); it's too long for the episode log.
    """
    started = time.monotonic()
    state = first_state if first_state is not None else host.start_run(character, seed, ascension)
    if state.get("type") == "error":
        raise HostError(f"start_run failed: {state.get('message')}")
    actor.begin_run(character, ascension, state)
    recorder = Recorder(character, seed, ascension, state)
    fight = FightTracker()
    climb = ProgressTracker()
    play = PlayTracker()
    card_choices = []  # (chosen, options) for each card reward answered
    dead_events = []  # events that crashed in the host and were left (sts2/env.py DEAD_EVENT_REPEATS)
    refusals = 0
    outcome = "cut_off"
    result_extra = {}
    host_seconds = 0.0
    while actor.episode_steps < MAX_RUN_STEPS and host_seconds < MAX_RUN_HOST_SECONDS:
        climb.see(actor.env.state)
        if actor.env.is_done(actor.env.state):
            outcome = "victory" if actor.env.state.get("victory") else "defeat"
            break
        fight.see(actor.env.state)
        action, command = actor.decide()
        if command is None:
            play.see(actor.env.state, {"action": "select (no host command)"})
            actor.internal()
            continue
        choice = card_reward_choice(actor.env.state, command)
        sent_at = time.monotonic()
        reply = host.send(command)
        host_seconds += time.monotonic() - sent_at
        recorder.sent(actor.env.state, command, reply)
        if reply.get("type") == "error":
            if reply.get("error_code") == "combat_turn_timeout" or refusals >= MAX_REFUSALS:
                raise HostError(f"stuck at {actor.env.state.get('decision')}: {reply.get('message')}")
            refusals += 1
            actor.refused()
            continue
        if bought_nothing(actor.env.state, command, reply):
            actor.refused()
            continue
        refusals = 0
        if choice:
            card_choices.append(choice)
        if actor.env.event_is_dead:
            dead_events.append(actor.env.state.get("event_name"))
        play.see(actor.env.state, command)
        actor.accepted(reply)
    else:
        actor.cut_off()
        # Where it went round in circles: the last decisions, and the screen it was stuck on.
        stuck = actor.env.state or {}
        result_extra = {"cut_off_by": "steps" if actor.episode_steps >= MAX_RUN_STEPS else "host_time",
                        "last_decisions": play.recent(), "stuck_on": {
            "decision": stuck.get("decision"), "event_name": stuck.get("event_name"),
            "description": (stuck.get("description") or "")[:300],
            "options": [{"index": o.get("index"), "title": o.get("title"), "locked": o.get("is_locked"),
                         "description": (o.get("description") or "")[:200]}
                        for o in stuck.get("options") or []]}}
    state = actor.env.state or {}
    climb.see(state)  # the last payload, if the run was cut off before it was shown
    act_reached = state.get("act") or (state.get("context") or {}).get("act")
    floor = state.get("floor") or (state.get("context") or {}).get("floor")
    result = {"character": character, "seed": seed, "outcome": outcome, "act": act_reached, "floor": floor,
              "steps": actor.episode_steps, "reward": round(actor.episode_reward, 2),
              "seconds": round(time.monotonic() - started, 1), "host_seconds": round(host_seconds, 1),
              "floors_climbed": climb.floors_climbed(), "boss_acts": sorted(climb.bosses),
              "play": play.result(), **result_extra}
    if dead_events:
        result["dead_events"] = dead_events
    if card_choices:
        result["card_choices"] = card_choices  # reported, then dropped before the episode log
    if outcome == "defeat":
        # The fight still in progress when the game ended (None: died outside one).
        result["killed_by"] = fight.encounter()
        result["room_type"] = fight.room_type if result["killed_by"] else None
    result["recording"] = recorder.finish(result)
    return result


def run_environment(env_id, experience_queue, config=None, initial_state_dict=None, next_weights=None,
                    make_host=None, ascension=0, episode_log=None, rng=None, stats=None, policy_version=None,
                    hall_of_fame=None, policy=None, on_weights_gone=None):
    """Play runs forever, filling rollouts and handing them to experience_queue.

    config is the TrainingConfig to build the policy from (the learner's, sent
    with its weights); defaults to model/policy.py. initial_state_dict, if
    given, replaces the policy's random initial weights. next_weights, if
    given, is called after each rollout is handed off and returns the
    state_dict to play the next one with. make_host builds a fresh Host per
    run. episode_log, if given, is a path each run's result is appended to as
    one JSON line. stats, if given, is a StatsReporter (rpc/stats.py) each run's
    result is reported to. policy_version, if given, returns the version of the
    weights being played, recorded with each run (the version playing when it
    ended: a run can span a weights change). hall_of_fame, if given, is a
    HallOfFame (sts2/hall_of_fame.py) offered each finished run's recording.
    policy, if given, decides instead of a network built here (e.g. RemotePolicy,
    which holds no weights: next_weights then returns None); on_weights_gone is
    called when it can no longer decide with the rollout's weights (Actor).
    """
    config = config or TrainingConfig()
    rng = rng or random.Random()
    make_host = make_host or (lambda: Host(log_file=open(os.devnull, "w")))
    env = Sts2Env(gamma=config.gamma)  # the HP reward is discounted like the learner's returns
    if policy is None:
        device = th.device("cuda" if th.cuda.is_available() else "cpu")
        policy = LocalPolicy(make_model(config, env=env, device=device))
        if initial_state_dict is not None:
            policy.load(initial_state_dict)

    rollout_buffer = CustomRolloutBuffer(
        buffer_size=config.n_steps,
        observation_space=env.observation_space,
        action_space=env.action_space,
        device=policy.device,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        n_envs=1,
    )

    def on_rollout_full():
        hand_off_rollout(rollout_buffer, experience_queue)
        if next_weights is not None:
            weights = next_weights()
            if weights is not None:
                policy.load(weights)

    actor = Actor(env, policy, rollout_buffer, on_rollout_full, reward_scale=config.reward_scale,
                  on_weights_gone=on_weights_gone)

    # Starting a host and its run takes about a second, as long as a short
    # run itself. So the next run's host is started on a background thread
    # while this one plays (it's a separate process; the thread only waits).
    starter = ThreadPoolExecutor(max_workers=1)

    def start_next():
        character = rng.choice(CHARACTERS)
        seed = f"{env_id}-{rng.getrandbits(48):012x}"
        return character, seed, starter.submit(launch, make_host, character, seed, ascension)

    upcoming = start_next()
    episode = 0
    while True:
        character, seed, started = upcoming
        upcoming = start_next()
        host = None
        try:
            host, first_state = started.result()
            result = play_run(actor, host, character, seed, ascension, first_state=first_state)
        except HostError as e:
            actor.cut_off()
            result = {"character": character, "seed": seed, "outcome": "host_error", "error": str(e)[:300],
                      "steps": actor.episode_steps, "reward": round(actor.episode_reward, 2)}
        finally:
            if host is not None:
                host.close()
        result["episode"] = episode
        result["time"] = round(time.time(), 1)
        if policy_version is not None:
            result["policy_version"] = policy_version()
        print(f"Environment {env_id}: episode {episode} {result['outcome']}: {character} "
              f"act={result.get('act')} floor={result.get('floor')} reward={result['reward']:.1f} "
              f"steps={result['steps']}" + (f" ({result['error']})" if "error" in result else ""), flush=True)
        if stats is not None:
            report_episode(stats, result)
        result.pop("card_choices", None)  # too long for a log line
        recording = result.pop("recording", None)
        if hall_of_fame is not None and recording is not None:
            recording["policy_version"] = result.get("policy_version")
            try:
                kept = hall_of_fame.consider(recording)
                if kept:
                    print(f"Environment {env_id}: kept in the hall of fame: {kept}", flush=True)
            except OSError as e:  # a full disk mustn't stop the actor
                print(f"Environment {env_id}: couldn't save to the hall of fame: {e}", flush=True)
        if episode_log:
            with open(episode_log, "a") as f:
                f.write(json.dumps(result) + "\n")
        episode += 1
