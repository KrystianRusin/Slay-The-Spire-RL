"""Save and load the learner's training state, so a restart carries on where it stopped.

A checkpoint holds the policy weights, the optimizer state (Adam's running
averages), the version number, the config, and the training run's ID (which
names these weights' run, so it stays the same across resumes). Files are named v000123.pt.
The newest few are kept, plus every MILESTONE-th version for good, so an
earlier, better policy can still be gone back to if training gets worse.

Each file is written under a temporary name and then renamed. A rename is all
or nothing, so a crash part way through a save leaves the previous checkpoints
intact instead of a half-written file that the next start would try to load.
"""
import dataclasses
import os
import re

import torch

from model.policy import TrainingConfig

KEEP = 3
MILESTONE = 100
# Settings that only steer the update, not the network's shape or what actors
# compute: a run can resume with these changed (lower the entropy bonus when
# progress stalls, say). Anything else changed means a different run.
TUNABLE = ("learning_rate", "ent_coef", "campfire_coef", "card_reward_coef", "target_kl", "clip_range", "n_epochs", "batch_size")
_NAME = re.compile(r"^v(\d+)\.pt$")
_LAYER = re.compile(r"features_extractor\.encoder\.layers\.(\d+)\.")
_TEMP_SUFFIX = ".tmp"
# A run can also resume with more of these, but not fewer.
GROWABLE = ("attention_layers",)
_NEW_INPUTS = ("features_extractor.extra.", "features_extractor.words.", "features_extractor.embeddings.boss.")


class ConfigMismatch(Exception):
    """The checkpoint was trained with a different config than the one asked for."""


def checkpoint_path(directory, version):
    return os.path.join(directory, f"v{version:06d}.pt")


def list_checkpoints(directory):
    """(version, path) of every finished checkpoint in directory, oldest first."""
    if not os.path.isdir(directory):
        return []
    found = []
    for name in os.listdir(directory):
        match = _NAME.match(name)
        if match:
            found.append((int(match.group(1)), os.path.join(directory, name)))
    return sorted(found)


def save_checkpoint(directory, version, model, config, run_id, keep=KEEP):
    """Write version's checkpoint, then delete all but the newest keep and the milestones. Returns its path."""
    os.makedirs(directory, exist_ok=True)
    path = checkpoint_path(directory, version)
    temp = path + _TEMP_SUFFIX
    state = {
        "version": version,
        "run_id": run_id,
        "config": dataclasses.asdict(config),
        "policy": model.policy.state_dict(),
        "optimizer": model.policy.optimizer.state_dict(),
    }
    with open(temp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())  # on disk before the rename makes it the newest
    os.replace(temp, path)

    for old_version, old in list_checkpoints(directory)[:-keep]:
        if old_version % MILESTONE:
            os.remove(old)
    for name in os.listdir(directory):  # leftovers from a save that crashed
        if name.endswith(_TEMP_SUFFIX):
            os.remove(os.path.join(directory, name))
    return path


def load_latest(directory):
    """The newest checkpoint as a dict, or None if there isn't one."""
    checkpoints = list_checkpoints(directory)
    if not checkpoints:
        return None
    return load_file(checkpoints[-1][1])


def load_file(path):
    """One checkpoint file as a dict, its config as a TrainingConfig."""
    # weights_only: only tensors and plain containers, never arbitrary pickled objects.
    # map_location: a checkpoint saved by a GPU learner loads anywhere (restore
    # copies the weights onto the model's own device).
    state = torch.load(path, weights_only=True, map_location="cpu")
    # Fields added since the checkpoint was saved take their defaults.
    known = {field.name for field in dataclasses.fields(TrainingConfig)}
    state["config"] = TrainingConfig(**{
        key: tuple(value) if isinstance(value, list) else value
        for key, value in state["config"].items() if key in known
    })
    state["path"] = path
    return state


def check_config(saved, wanted):
    """Raise ConfigMismatch naming every field where saved and wanted differ, apart from
    TUNABLE ones and GROWABLE ones that grow. Returns those changes, as text, for the log."""
    saved_fields, wanted_fields = dataclasses.asdict(saved), dataclasses.asdict(wanted)
    allowed, blocking = [], []
    for key, wanted_value in wanted_fields.items():
        saved_value = saved_fields.get(key)
        if saved_value == wanted_value:
            continue
        fine = key in TUNABLE or (key in GROWABLE and wanted_value > saved_value)
        (allowed if fine else blocking).append(f"{key}: checkpoint has {saved_value}, asked for {wanted_value}")
    if blocking:
        raise ConfigMismatch("; ".join(blocking))
    return allowed


def _attention_layer(key):
    """Which attention layer the weight named key belongs to, -1 if none."""
    match = _LAYER.search(key)
    return int(match.group(1)) if match else -1


def _attention_layers(state_dict):
    return max(map(_attention_layer, state_dict), default=-1) + 1


def load_policy(policy, state_dict):
    """Load weights into policy. Inputs and attention layers the network gained since
    they were saved (sts2/attention.py) start out leaving its play unchanged."""
    layers = _attention_layers(state_dict)
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    wrong = [*unexpected, *[key for key in missing if not any(new in key for new in _NEW_INPUTS)
                            and not (layers and _attention_layer(key) >= layers)]]
    if wrong:
        raise RuntimeError(f"these weights don't fit the network: {', '.join(wrong)}")
    if layers < _attention_layers(policy.state_dict()):
        policy.features_extractor.pass_through_from(layers)


def _optimizer_state(policy, state):
    """state's optimizer state, renumbered for policy's parameters: they are saved
    by position, and policy may have parameters the checkpoint doesn't."""
    saved = state["optimizer"]
    names = [name for name, _ in policy.named_parameters()]
    positions = [i for i, name in enumerate(names) if name in state["policy"]]
    group = saved["param_groups"][0]
    return {"state": {positions[i]: values for i, values in saved["state"].items()},
            "param_groups": [{**group, "params": list(range(len(names)))}]}


def restore(model, state):
    """Load a checkpoint's weights and optimizer state into model."""
    load_policy(model.policy, state["policy"])
    model.policy.optimizer.load_state_dict(_optimizer_state(model.policy, state))
    # The optimizer state carries the learning rate it was saved with: use the model's own.
    for group in model.policy.optimizer.param_groups:
        group["lr"] = model.learning_rate
