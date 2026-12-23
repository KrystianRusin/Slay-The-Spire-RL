from typing import NamedTuple

import numpy as np
import torch as th


class PPOLoss(NamedTuple):
    total: th.Tensor
    policy: th.Tensor
    value: th.Tensor
    entropy: th.Tensor
    ratio: th.Tensor


class TrainStats(NamedTuple):
    steps: int
    policy_loss: float
    value_loss: float
    entropy_loss: float
    approx_kl: float
    # |new_prob / old_prob - 1| on the first minibatch, before any optimizer step.
    # About 0 only if the learner sees what the actor saw: same weights, observations and masks.
    first_ratio_error_mean: float
    first_ratio_error_max: float
    # The value targets, and how much of their variance the value head (as the
    # actors had it) already explained: 1 is perfect, 0 no better than the mean.
    returns_mean: float
    returns_std: float
    explained_variance: float
    # Epochs run before the KL brake stopped the update (n_epochs if it didn't).
    epochs: float = 0.0


def uniform_kl(log_probs, action_masks, steps):
    """KL(uniform over the legal actions || policy), summed over the chosen steps and averaged over all.

    Its gradient on a logit is (probability - uniform), so an action the policy
    has all but dropped is pulled back as hard as any.
    """
    legal = action_masks.float()
    counts = legal.sum(dim=1)
    mean_log_prob = (log_probs.masked_fill(~action_masks, 0.0) * legal).sum(dim=1) / counts
    return ((-counts.log() - mean_log_prob) * steps).mean()


def ppo_loss(policy, batch, clip_range, ent_coef, vf_coef, campfire_coef=0.0):
    """Clipped PPO loss for one minibatch from CustomRolloutBuffer.get.

    log_prob and entropy come from the masked distribution, the one the actor
    sampled from, so the ratio compares like with like.
    """
    actions = batch["actions"].long().flatten()
    observations, masks = batch["observations"], batch["action_masks"]
    campfire_loss = 0.0
    if campfire_coef:
        values, log_prob, entropy, log_probs = policy.evaluate_all(observations, actions, masks)
        campfire_loss = campfire_coef * uniform_kl(log_probs, masks, policy.at_campfire(observations))
    else:
        values, log_prob, entropy = policy.evaluate_actions(observations, actions, action_masks=masks)
    values = values.flatten()

    advantages = batch["advantages"]
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    ratio = th.exp(log_prob - batch["log_probs"])
    policy_loss_1 = advantages * ratio
    policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
    policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

    value_loss = th.nn.functional.mse_loss(batch["returns"], values)
    entropy_loss = -th.mean(entropy)
    total = policy_loss + ent_coef * entropy_loss + vf_coef * value_loss + campfire_loss
    return PPOLoss(total, policy_loss, value_loss, entropy_loss, ratio)


def train(model, buffer, progress_remaining=1.0, target_kl=0.0, campfire_coef=0.0):
    """One PPO update over buffer: n_epochs of shuffled minibatches.

    Errors propagate, so a broken update can't pass for a working one.
    Returns TrainStats; the losses and KL are averages over the last epoch.
    """
    clip_range = model.clip_range(progress_remaining)
    first_ratio = None
    returns, values = buffer.returns[:buffer.pos], buffer.values[:buffer.pos]
    returns_variance = np.var(returns)
    explained_variance = 1 - np.var(returns - values) / returns_variance if returns_variance > 0 else float("nan")

    # A policy can ask for similar steps to share minibatches (sts2/attention.py).
    group = getattr(model.policy, "minibatch_groups", None)
    groups = group({key: obs[:buffer.pos] for key, obs in buffer.observations.items()}) if group else None
    epochs_run, braked = 0, False
    for _ in range(model.n_epochs):
        epoch = []
        for batch in buffer.get(model.batch_size, groups=groups):
            loss = ppo_loss(model.policy, batch, clip_range, model.ent_coef, model.vf_coef, campfire_coef)
            ratio = loss.ratio.detach()
            if first_ratio is None:
                first_ratio = ratio  # computed before any optimizer step

            model.policy.optimizer.zero_grad()
            loss.total.backward()
            th.nn.utils.clip_grad_norm_(model.policy.parameters(), model.max_grad_norm)
            model.policy.optimizer.step()

            approx_kl = th.mean(ratio - 1 - th.log(ratio))
            epoch.append([loss.policy.item(), loss.value.item(), loss.entropy.item(), approx_kl.item()])
            if target_kl and approx_kl.item() > 1.5 * target_kl:
                braked = True  # the policy moved far enough for this round
                break
        epochs_run += 1
        if braked:
            break

    policy_loss, value_loss, entropy_loss, approx_kl = np.mean(epoch, axis=0)
    first_error = th.abs(first_ratio - 1)
    return TrainStats(buffer.pos, float(policy_loss), float(value_loss), float(entropy_loss), float(approx_kl),
                      first_error.mean().item(), first_error.max().item(),
                      float(np.mean(returns)), float(np.std(returns)), float(explained_variance),
                      float(epochs_run))
