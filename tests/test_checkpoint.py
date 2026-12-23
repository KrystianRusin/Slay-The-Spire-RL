"""The learner saves its state after every update and resumes from it on restart."""
import dataclasses
import os

import numpy as np
import pytest
import torch as th

pytest.importorskip("rpc.learner_pb2", reason="generate it from rpc/learner.proto first")

from run_learner import Learner  # noqa: E402
from model import checkpoint  # noqa: E402
from model.policy import TrainingConfig, make_model  # noqa: E402
from rpc.codec import rollout_from_proto, rollout_to_proto, state_dict_digest  # noqa: E402
from tests.rollouts import play  # noqa: E402

CONFIG = TrainingConfig(n_steps=128, embed_dim=8, attention_width=32, attention_layers=1, attention_heads=2)


class Recorder:
    """Stands in for the coordinator: keeps what the learner publishes and acks."""

    def __init__(self):
        self.published = []
        self.acked = []

    def publish(self, weights):
        self.published.append(weights)

    def ack(self, run_id, version):
        self.acked.append((run_id, version))


def LearnerService(config, recorder, checkpoint_dir=None):
    return Learner(config, recorder, recorder, checkpoint_dir)


def played_by(service):
    return rollout_from_proto(rollout_to_proto(play(service.model), "actor-a", service.run_id, service.version))


def train_one_round(service, seed, rollout=None):
    """One update, by default on a rollout played with the service's current weights."""
    rollout = rollout or played_by(service)
    np.random.seed(seed)  # the minibatch order
    service._arrival_spread = 0.0
    service.train_round([rollout])


def optimizer_tensors(service):
    state = service.policy.optimizer.state_dict()["state"]
    return [tensor for slot in state.values() for tensor in slot.values() if th.is_tensor(tensor)]


def test_without_a_checkpoint_folder_it_starts_fresh_and_saves_nothing(tmp_path):
    service = LearnerService(CONFIG, Recorder())
    train_one_round(service, seed=0)

    assert service.version == 1
    assert list(tmp_path.iterdir()) == []


def test_a_fresh_start_saves_v0_so_a_crash_before_the_first_update_resumes_the_same_run(tmp_path):
    first = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path))

    resumed = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path))

    assert [v for v, _ in checkpoint.list_checkpoints(str(tmp_path))] == [0]
    assert (resumed.version, resumed.run_id) == (0, first.run_id)
    assert state_dict_digest(resumed.policy.state_dict()) == state_dict_digest(first.policy.state_dict())


def test_a_fresh_start_is_a_new_training_run(tmp_path):
    one = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path / "a"))
    other = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path / "b"))

    assert one.run_id != other.run_id


def test_a_checkpoint_from_before_run_ids_resumes_under_a_new_one(tmp_path):
    model = make_model(CONFIG)
    checkpoint.save_checkpoint(str(tmp_path), 4, model, CONFIG, run_id=None)

    resumed = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path))

    assert resumed.version == 4 and resumed.run_id


def test_the_round_is_acked_only_after_the_checkpoint_and_the_publish(tmp_path, monkeypatch):
    recorder = Recorder()
    service = LearnerService(CONFIG, recorder, checkpoint_dir=str(tmp_path))
    events = []
    save = checkpoint.save_checkpoint
    monkeypatch.setattr(checkpoint, "save_checkpoint", lambda *a, **k: events.append("checkpoint") or save(*a, **k))
    monkeypatch.setattr(recorder, "publish", lambda w: events.append(f"publish v{w.version}"))
    monkeypatch.setattr(recorder, "ack", lambda run_id, version: events.append(f"ack v{version}"))

    train_one_round(service, seed=0)

    assert events == ["checkpoint", "publish v1", "ack v0"]


def test_a_restarted_learner_resumes_with_the_same_weights_and_optimizer(tmp_path):
    first = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path))
    train_one_round(first, seed=0)

    resumed = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path))

    assert (resumed.version, resumed.run_id) == (1, first.run_id)
    assert state_dict_digest(resumed.policy.state_dict()) == state_dict_digest(first.policy.state_dict())
    # What actors get: the resumed learner's first publish is the first one's last.
    assert resumed.publisher.published[0].state_dict == first.publisher.published[-1].state_dict
    saved, loaded = optimizer_tensors(first), optimizer_tensors(resumed)
    assert saved and len(saved) == len(loaded)
    assert all(th.equal(a, b) for a, b in zip(saved, loaded))


def test_resuming_trains_exactly_like_never_stopping(tmp_path):
    kept_running = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path / "a"))
    train_one_round(kept_running, seed=0)
    resumed = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path / "b"))
    checkpoint.restore(resumed.model, checkpoint.load_latest(str(tmp_path / "a")))
    resumed.version = 1
    # Same weights but a fresh optimizer: what we'd get without saving its state.
    weights_only = LearnerService(CONFIG, Recorder())
    weights_only.policy.load_state_dict(kept_running.policy.state_dict())
    weights_only.version = 1

    rollout = played_by(kept_running)  # the same steps for all three
    for service in (kept_running, resumed, weights_only):
        train_one_round(service, seed=1, rollout=rollout)

    digest = state_dict_digest(kept_running.policy.state_dict())
    assert state_dict_digest(resumed.policy.state_dict()) == digest
    assert state_dict_digest(weights_only.policy.state_dict()) != digest


def test_only_the_newest_three_are_kept(tmp_path):
    model = make_model(CONFIG)
    for version in range(1, 6):
        checkpoint.save_checkpoint(str(tmp_path), version, model, CONFIG, "run-a")

    assert [v for v, _ in checkpoint.list_checkpoints(str(tmp_path))] == [3, 4, 5]
    assert sorted(os.listdir(tmp_path)) == ["v000003.pt", "v000004.pt", "v000005.pt"]


def test_a_half_written_save_is_ignored_then_cleaned_up(tmp_path):
    model = make_model(CONFIG)
    checkpoint.save_checkpoint(str(tmp_path), 1, model, CONFIG, "run-a")
    (tmp_path / "v000002.pt.tmp").write_bytes(b"the learner died here")

    assert checkpoint.load_latest(str(tmp_path))["version"] == 1

    checkpoint.save_checkpoint(str(tmp_path), 2, model, CONFIG, "run-a")
    assert sorted(os.listdir(tmp_path)) == ["v000001.pt", "v000002.pt"]


def test_a_different_config_is_refused_and_named(tmp_path):
    train_one_round(LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path)), seed=0)
    changed = TrainingConfig(n_steps=256, gamma=0.9, embed_dim=8, attention_width=32, attention_layers=1, attention_heads=2)

    with pytest.raises(checkpoint.ConfigMismatch, match="n_steps.*gamma"):
        LearnerService(changed, Recorder(), checkpoint_dir=str(tmp_path))


def test_the_checkpoint_is_on_disk_before_actors_can_get_the_version(tmp_path, monkeypatch):
    service = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path))
    published_when_saved = []
    save = checkpoint.save_checkpoint

    def recording_save(directory, version, *args, **kwargs):
        published_when_saved.append(service.version)
        return save(directory, version, *args, **kwargs)

    monkeypatch.setattr(checkpoint, "save_checkpoint", recording_save)
    train_one_round(service, seed=0)

    assert published_when_saved == [0]  # v1 was saved while actors were still served v0
    assert service.version == 1


def test_every_hundredth_version_is_kept_for_good(tmp_path):
    model = make_model(CONFIG)
    for version in range(95, 206):
        checkpoint.save_checkpoint(str(tmp_path), version, model, CONFIG, "run-a")
    assert [v for v, _ in checkpoint.list_checkpoints(str(tmp_path))] == [100, 200, 203, 204, 205]


def test_tuning_settings_can_change_on_resume_and_take_effect(tmp_path):
    train_one_round(LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path)), seed=0)
    tuned = TrainingConfig(n_steps=128, embed_dim=8, attention_width=32, attention_layers=1, attention_heads=2,
                           learning_rate=1e-5, ent_coef=0.001, target_kl=0.02)

    resumed = LearnerService(tuned, Recorder(), checkpoint_dir=str(tmp_path))

    assert resumed.version == 1
    assert resumed.model.ent_coef == 0.001
    assert all(group["lr"] == 1e-5 for group in resumed.model.policy.optimizer.param_groups)


def without_the_new_inputs(model):
    """model's weights and optimizer state as a checkpoint from before the network had them."""
    new = ("features_extractor.extra.", "features_extractor.embeddings.boss.")
    names = [name for name, _ in model.policy.named_parameters()]
    kept = [i for i, name in enumerate(names) if not name.startswith(new)]
    optimizer = model.policy.optimizer.state_dict()
    return {
        "policy": {key: value for key, value in model.policy.state_dict().items() if not any(n in key for n in new)},
        "optimizer": {"state": {position: optimizer["state"][i] for position, i in enumerate(kept)},
                      "param_groups": [{**optimizer["param_groups"][0], "params": list(range(len(kept)))}]},
    }


def test_a_checkpoint_from_before_the_new_inputs_resumes_with_each_optimizer_state_on_its_own_weight(tmp_path):
    service = LearnerService(CONFIG, Recorder())
    train_one_round(service, seed=0)
    old = without_the_new_inputs(service.model)
    model = make_model(CONFIG)
    checkpoint.restore(model, old)

    before = dict(service.policy.named_parameters())
    for name, parameter in model.policy.named_parameters():
        state = model.policy.optimizer.state.get(parameter)
        if name.startswith(("features_extractor.extra.", "features_extractor.embeddings.boss.")):
            assert not state
        else:
            assert th.equal(parameter, before[name])
            assert th.equal(state["exp_avg"], service.policy.optimizer.state[before[name]]["exp_avg"])


def test_weights_missing_anything_else_are_refused():
    model = make_model(CONFIG)
    weights = model.policy.state_dict()
    weights.pop("value_net.net.0.weight")
    with pytest.raises(RuntimeError, match="value_net"):
        checkpoint.load_policy(model.policy, weights)


def test_a_run_resumes_with_more_attention_layers_playing_the_same_and_trains_them(tmp_path):
    before = LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path))
    train_one_round(before, seed=1)
    after = LearnerService(dataclasses.replace(CONFIG, attention_layers=3), Recorder(), checkpoint_dir=str(tmp_path))
    assert (after.version, after.run_id) == (1, before.run_id)

    rollout = play(before.model)
    observations = {key: th.as_tensor(value[:32]) for key, value in rollout.observations.items()}
    actions, masks = th.as_tensor(rollout.actions[:32]), th.as_tensor(rollout.action_masks[:32])
    with th.no_grad():
        for old, new in zip(before.policy.evaluate_actions(observations, actions.flatten(), masks),
                            after.policy.evaluate_actions(observations, actions.flatten(), masks)):
            assert th.allclose(old, new, atol=1e-5)

    names = [name for name, _ in after.policy.named_parameters()]
    state = after.policy.optimizer.state_dict()["state"]
    old_state = dict(zip([name for name, _ in before.policy.named_parameters()],
                         before.policy.optimizer.state_dict()["state"].values()))
    assert {names[i] for i in state} == set(old_state)
    assert all(th.equal(values["exp_avg"], old_state[names[i]]["exp_avg"]) for i, values in state.items())

    train_one_round(after, seed=2)
    train_one_round(after, seed=3)
    for layer in after.policy.features_extractor.encoder.layers[1:]:
        assert all(parameter.abs().sum() > 0 for parameter in layer.parameters())
    resumed = LearnerService(dataclasses.replace(CONFIG, attention_layers=3), Recorder(), checkpoint_dir=str(tmp_path))
    assert state_dict_digest(resumed.policy.state_dict()) == state_dict_digest(after.policy.state_dict())


def test_fewer_attention_layers_are_refused(tmp_path):
    LearnerService(dataclasses.replace(CONFIG, attention_layers=2), Recorder(), checkpoint_dir=str(tmp_path))
    with pytest.raises(checkpoint.ConfigMismatch, match="attention_layers"):
        LearnerService(CONFIG, Recorder(), checkpoint_dir=str(tmp_path))
