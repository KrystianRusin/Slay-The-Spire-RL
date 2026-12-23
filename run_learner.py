"""The learner: owns the master copy of the policy and trains it, one round at a time.

A round is one rollout per actor, all played with the current weights. The
learner streams it from the coordinator at COORDINATOR_ADDR, runs one PPO
update on it, saves a checkpoint, publishes the next version to the
coordinator (where actors wait for it), and only then acks the round, so a
learner that dies mid-round gets the same round again after it restarts.

Checkpoints go to LEARNER_CHECKPOINT_DIR (if set), and on startup it resumes
from the newest one there. Each holds the training run's ID, which names these
weights together with their version: a fresh start makes a new one.

Env: COORDINATOR_ADDR (host:port), LEARNER_N_STEPS [from TrainingConfig],
LEARNER_CHECKPOINT_DIR [unset: no checkpoints], LEARNER_DEVICE [auto: cuda if
torch sees a GPU, else cpu; or cpu, cuda].
"""
import dataclasses
import os
import sys
import time
import uuid

import numpy as np
import torch

from model import checkpoint
from model.custom_rollout_buffer import CustomRolloutBuffer
from model.model_utils import train
from model.policy import TrainingConfig, exploration_coefs, make_model
from rpc import learner_pb2 as pb
from rpc.codec import BUFFER_FIELDS, config_to_proto, encode_state_dict, rollout_from_proto, state_dict_digest
from rpc.publisher import WeightsPublisher
from rpc.rounds import RoundClient
from rpc.stats import StatsReporter


def log(message):
    """One line to stdout in a single write, so lines from different threads don't interleave."""
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


class NothingToTrain(Exception):
    """Every rollout in a round was dropped: the actors and the learner disagree about the network."""


def check_matches_model(rollout, model):
    """Raise ValueError if a rollout's arrays can't be trained on by model."""
    if rollout["action_masks"] is None:
        raise ValueError("no action masks")
    for key, space in model.observation_space.spaces.items():
        array = rollout["observations"].get(key)
        if array is None or array.shape[1:] != space.shape:
            raise ValueError(f"observations[{key}] doesn't match the shape {space.shape}")
    for field in BUFFER_FIELDS:
        expected = (1,) if field == "actions" else ()
        if rollout[field].shape[1:] != expected:
            raise ValueError(f"{field} has shape {rollout[field].shape}")
    if rollout["action_masks"].shape[1:] != (model.action_space.n,):
        raise ValueError(f"action_masks has shape {rollout['action_masks'].shape}")


def merge_rollouts(rollouts, model):
    """One buffer holding every actor's steps, ready to train on."""
    total = sum(rollout["n_steps"] for rollout in rollouts)
    buffer = CustomRolloutBuffer(
        buffer_size=total,
        observation_space=model.observation_space,
        action_space=model.action_space,
        device=model.device,
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
        n_envs=1,
    )
    for key in buffer.observations:
        buffer.observations[key] = np.concatenate([rollout["observations"][key] for rollout in rollouts])
    for field, attribute in BUFFER_FIELDS.items():
        setattr(buffer, attribute, np.concatenate([rollout[field] for rollout in rollouts]))
    buffer.action_masks = np.concatenate([rollout["action_masks"] for rollout in rollouts])
    buffer.pos = total
    buffer.full = True
    return buffer


def pick_device(wanted):
    """LEARNER_DEVICE's value as a torch device name: auto is the GPU if torch sees one."""
    if wanted in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return wanted


def describe_device(device):
    device = torch.device(device)
    return f"GPU ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "CPU"


class Learner:
    def __init__(self, config, publisher, rounds, checkpoint_dir=None, stats=None, device="cpu"):
        """publisher: has publish(pb.Weights); rounds: has receive() and ack(), normally a RoundClient;
        stats: has add() and set(), normally a StatsReporter (rpc/stats.py), or None to report nothing."""
        self.config = config
        self.stats = stats
        self.publisher = publisher
        self.rounds = rounds
        self.checkpoint_dir = checkpoint_dir
        self.model = make_model(config, device=device)
        self.policy = self.model.policy
        self.version = 0
        self.run_id = None
        self.last_stats = None
        self.dropped = 0  # rollouts dropped as unusable, over the learner's life
        resumed_from = self._resume() if checkpoint_dir else None
        if self.run_id is None:
            self.run_id = uuid.uuid4().hex[:12]
            if checkpoint_dir and resumed_from is None:
                # Saved at once, so a crash before the first update resumes this run, not a new one.
                checkpoint.save_checkpoint(checkpoint_dir, 0, self.model, config, self.run_id)
        self._config = config_to_proto(config)
        self._round_started = time.monotonic()  # when the current version was published
        log(f"learner: {'resumed from ' + resumed_from if resumed_from else 'fresh start'}, "
            f"run {self.run_id} at v{self.version} on {describe_device(self.model.device)}, sha={state_dict_digest(self.policy.state_dict())}")
        self.publisher.publish(self._weights_message())

    def _resume(self):
        """Load the newest checkpoint, if any. Returns its path, or None for a fresh start."""
        state = checkpoint.load_latest(self.checkpoint_dir)
        if state is None:
            return None
        # Carrying on under different settings would mix two runs into one.
        for change in checkpoint.check_config(state["config"], self.config):
            log(f"learner: resuming with a changed setting: {change}")
        checkpoint.restore(self.model, state)
        self.version = state["version"]
        self.run_id = state.get("run_id")  # None in checkpoints from before runs had IDs: a new one is made
        return state["path"]

    def _weights_message(self):
        return pb.Weights(version=self.version, run_id=self.run_id, config=self._config,
                          state_dict=encode_state_dict(self.policy.state_dict()))

    def receive_round(self):
        """The current version's round: the usable rollouts, in arrival order."""
        kept = {}  # actor_id -> rollout
        arrivals = []

        def take(message):
            if message.actor_id in kept:
                return  # sent again after a reconnect
            try:
                rollout = rollout_from_proto(message)
                if (rollout["run_id"], rollout["policy_version"]) != (self.run_id, self.version):
                    raise ValueError(f"made with v{rollout['policy_version']} of run {rollout['run_id']}")
                check_matches_model(rollout, self.model)
            except ValueError as e:
                self.dropped += 1
                if self.stats:
                    self.stats.add("learner_rollouts_dropped_total")
                log(f"learner: dropped rollout from {message.actor_id} (v{message.policy_version}): {e}")
                return
            kept[message.actor_id] = rollout
            arrivals.append(time.monotonic())
            log(f"learner: rollout from {rollout['actor_id']} for v{self.version}, {rollout['n_steps']} steps, "
                f"reward sum={rollout['rewards'].sum():.1f}, episodes ended={int(rollout['dones'].sum())}, "
                f"legal actions/step={rollout['action_masks'].sum(axis=1).mean():.1f}, "
                f"{message.ByteSize() / 1e6:.1f} MB, {len(kept)} so far")

        self.rounds.receive(self.run_id, self.version, take)
        self._arrival_spread = arrivals[-1] - arrivals[0] if arrivals else 0.0
        return list(kept.values())

    def train_round(self, rollouts):
        """One update on rollouts; then checkpoint, publish, and ack the round."""
        if not rollouts:
            # Ack first: it deletes the unusable round, so once the actors are
            # fixed, the restarted learner gets a fresh one instead of the same again.
            self.rounds.ack(self.run_id, self.version)
            raise NothingToTrain(f"every rollout in the round for v{self.version} was dropped")
        started = time.monotonic()
        stats = train(self.model, merge_rollouts(rollouts, self.model), target_kl=self.config.target_kl,
                      explore=exploration_coefs(self.config))
        trained = self.version
        if self.checkpoint_dir:
            # Saved before it is published: once an actor can play with a version,
            # a restarted learner resumes at that version, not the one before.
            checkpoint.save_checkpoint(self.checkpoint_dir, trained + 1, self.model, self.config, self.run_id)
        self.version = trained + 1
        self.last_stats = stats
        self.publisher.publish(self._weights_message())
        self.rounds.ack(self.run_id, trained)

        now = time.monotonic()
        round_seconds, self._round_started = now - self._round_started, now  # publish to publish
        log(f"learner: trained v{trained} -> v{self.version} on {stats.steps} steps from "
            f"{len(rollouts)} actor(s) in {now - started:.1f}s, "
            f"sha={state_dict_digest(self.policy.state_dict())}, "
            f"policy_loss={stats.policy_loss:.4f}, value_loss={stats.value_loss:.2f}, "
            f"entropy_loss={stats.entropy_loss:.4f}, approx_kl={stats.approx_kl:.4f}, "
            f"first |ratio-1| mean={stats.first_ratio_error_mean:.6f} "
            f"max={stats.first_ratio_error_max:.6f}, "
            f"returns mean={stats.returns_mean:.2f} std={stats.returns_std:.2f}, "
            f"explained_variance={stats.explained_variance:.3f}, epochs={stats.epochs:.0f}/{self.model.n_epochs}")
        log(f"learner: round for v{trained} took {round_seconds:.1f}s, "
            f"{stats.steps / round_seconds:.2f} steps/s overall, "
            f"rollouts arrived over {self._arrival_spread:.1f}s")
        if self.stats:
            self._report(stats, train_seconds=now - started, round_seconds=round_seconds)
        return stats

    def _report(self, stats, train_seconds, round_seconds):
        """The round's training numbers, for the dashboard: gauges hold the latest round's."""
        for name, value in (("policy_loss", stats.policy_loss), ("value_loss", stats.value_loss),
                            ("entropy_loss", stats.entropy_loss), ("approx_kl", stats.approx_kl),
                            ("explained_variance", stats.explained_variance),
                            ("returns_mean", stats.returns_mean), ("returns_std", stats.returns_std),
                            ("first_ratio_error_max", stats.first_ratio_error_max),
                            ("epochs", stats.epochs),
                            ("train_seconds", train_seconds), ("round_seconds", round_seconds),
                            ("steps_per_second", stats.steps / round_seconds)):
            self.stats.set(f"learner_{name}", value=value)
        self.stats.add("learner_steps_trained_total", value=stats.steps)

    def run(self):
        while True:
            self.train_round(self.receive_round())


def main():
    coordinator_address = os.environ.get("COORDINATOR_ADDR")
    if not coordinator_address:
        sys.exit("learner: COORDINATOR_ADDR must be set: rounds come from the coordinator")
    config = TrainingConfig()
    if os.environ.get("LEARNER_N_STEPS"):
        config = dataclasses.replace(config, n_steps=int(os.environ["LEARNER_N_STEPS"]))

    try:
        learner = Learner(config, WeightsPublisher(coordinator_address), RoundClient(coordinator_address),
                          os.environ.get("LEARNER_CHECKPOINT_DIR") or None,
                          stats=StatsReporter(coordinator_address, "learner"),
                          device=pick_device(os.environ.get("LEARNER_DEVICE")))
    except checkpoint.ConfigMismatch as e:
        log(f"learner: refusing to resume, the newest checkpoint has a different config: {e}\n"
            f"learner: to start a new run, move the checkpoint folder away")
        sys.exit(1)
    try:
        learner.run()
    except NothingToTrain as e:
        log(f"learner: FATAL: {e}. Are the actors running the same code as the learner? "
            f"Exiting; the round is acked, so a restart starts clean.")
        sys.exit(1)


if __name__ == "__main__":
    main()
