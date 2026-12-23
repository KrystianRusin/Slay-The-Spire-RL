from typing import NamedTuple

import numpy as np
import torch as th


# How many steps go through the network at once. A minibatch is worked through in
# pieces of this size and their gradients added up: the same update, less GPU memory.
PIECE_SIZE = 128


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


def uniform_kl(log_probs, action_masks, weights):
    """KL(uniform over the legal actions || policy) at each step times its weight, averaged over the steps.

    Its gradient on a logit is (probability - uniform), so an action the policy
    has all but dropped is pulled back as hard as any.
    """
    legal = action_masks.float()
    counts = legal.sum(dim=1)
    mean_log_prob = (log_probs.masked_fill(~action_masks, 0.0) * legal).sum(dim=1) / counts
    return ((-counts.log() - mean_log_prob) * weights).mean()


def normalize_advantages(batch):
    """batch with its advantages at mean 0, standard deviation 1."""
    advantages = batch["advantages"]
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return {**batch, "advantages": advantages}


def split(batch, size):
    """batch cut into pieces of up to size steps."""
    def cut(value, start):
        if isinstance(value, dict):
            return {key: cut(inner, start) for key, inner in value.items()}
        return value[start:start + size]

    return [cut(batch, start) for start in range(0, len(batch["actions"]), size)]


def ppo_loss(policy, batch, clip_range, ent_coef, vf_coef, explore=None):
    """Clipped PPO loss for a minibatch from CustomRolloutBuffer.get, or a piece of
    one, with its advantages normalized. Every term is a mean over the steps.

    explore: {decision: coefficient}, where to reward keeping every option likely.

    log_prob and entropy come from the masked distribution, the one the actor
    sampled from, so the ratio compares like with like.
    """
    actions = batch["actions"].long().flatten()
    observations, masks = batch["observations"], batch["action_masks"]
    explore_loss = 0.0
    if explore:
        values, log_prob, entropy, log_probs = policy.evaluate_all(observations, actions, masks)
        explore_loss = uniform_kl(log_probs, masks, policy.exploration(observations, explore))
    else:
        values, log_prob, entropy = policy.evaluate_actions(observations, actions, action_masks=masks)
    values = values.flatten()

    advantages = batch["advantages"]
    ratio = th.exp(log_prob - batch["log_probs"])
    policy_loss_1 = advantages * ratio
    policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
    policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

    value_loss = th.nn.functional.mse_loss(batch["returns"], values)
    entropy_loss = -th.mean(entropy)
    total = policy_loss + ent_coef * entropy_loss + vf_coef * value_loss + explore_loss
    return PPOLoss(total, policy_loss, value_loss, entropy_loss, ratio)


def train(model, buffer, progress_remaining=1.0, target_kl=0.0, explore=None, piece_size=PIECE_SIZE):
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
            model.policy.optimizer.zero_grad()
            ratios, losses = [], 0.0
            for piece in split(normalize_advantages(batch), piece_size):
                loss = ppo_loss(model.policy, piece, clip_range, model.ent_coef, model.vf_coef, explore)
                share = len(piece["actions"]) / len(batch["actions"])
                (loss.total * share).backward()
                ratios.append(loss.ratio.detach())
                losses += th.stack([loss.policy, loss.value, loss.entropy]).detach() * share
            ratio = th.cat(ratios)
            if first_ratio is None:
                first_ratio = ratio  # computed before any optimizer step

            th.nn.utils.clip_grad_norm_(model.policy.parameters(), model.max_grad_norm)
            model.policy.optimizer.step()

            approx_kl = th.mean(ratio - 1 - th.log(ratio))
            epoch.append([*losses.tolist(), approx_kl.item()])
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
