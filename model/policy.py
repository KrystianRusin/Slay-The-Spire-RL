"""The one place the policy network and its PPO settings are defined.

The learner builds its model from a TrainingConfig and sends that config to
actors with the weights (see rpc/learner.proto), so actors build the identical
network and load the weights into it. Change a setting here and every actor
picks it up the next time it fetches weights.
"""
from dataclasses import dataclass

from sb3_contrib.ppo_mask import MaskablePPO

from sts2.env import Sts2Env
from sts2.attention import AttentionExtractor, AttentionPolicy
from sts2.features import Sts2Extractor


@dataclass(frozen=True)
class TrainingConfig:
    # Used by actors: how long a rollout is, and how advantages/returns are computed.
    n_steps: int = 2048
    # How far ahead the policy looks: about 1 / (1 - gamma) decisions. A run
    # reaches the act 1 boss after ~300 decisions, and a card picked on floor 3
    # pays off (or doesn't) in that fight, so the horizon has to span the act:
    # 0.997 is ~330 decisions (0.99 was ~100, too short to credit deck building).
    gamma: float = 0.997
    gae_lambda: float = 0.95
    # Actors multiply every reward by this, so returns come out around unit size
    # and the value loss doesn't swamp the policy's share of the gradient. The
    # raw rewards (sts2/env.py) are already about unit size per floor.
    reward_scale: float = 0.2
    # Used by the learner's update.
    # Approx KL kept climbing while the policy stopped improving (each update
    # moved it further for no gain): to ~0.035 at 2.5e-4 with the small
    # network, and to ~0.09 at 1e-4 with this one. Bigger networks move more
    # per step at the same rate.
    learning_rate: float = 3e-5
    # How much the loss rewards staying random, to keep exploring. Lowered from
    # 0.01: once progress slowed at the act 2 wall, that pull outweighed the
    # little left to learn, entropy crept up (0.68 -> 0.78 over a night) and
    # the policy got worse.
    ent_coef: float = 0.003
    # The KL brake: an update stops its remaining epochs once a minibatch's
    # approx KL (how far the policy moved) passes 1.5x this. 0 turns it off.
    target_kl: float = 0.03
    clip_range: float = 0.2
    n_epochs: int = 4
    batch_size: int = 512
    # The network's size (~28M parameters). The weights only fit a network
    # built with the same values. The game has hundreds of cards, relics and
    # monsters, and what matters is how they combine, so most of the size is
    # in understanding them:
    #   embed_dim        numbers that describe each name (a card, a relic...)
    #   row_width_scale  times each group's row width in sts2/env.py: how much
    #                    the network keeps about each card in hand, enemy, option
    #   policy/value_layers  hidden layers after that, which make the decision
    #                    and estimate the value (each has its own)
    embed_dim: int = 64
    row_width_scale: int = 4
    policy_layers: tuple = (1024, 1024, 512)
    value_layers: tuple = (1024, 1024, 512)
    # "mlp" (the above, sts2/features.py) or "attention" (sts2/attention.py:
    # a transformer over every card, enemy, option..., then a head that scores
    # each action from the tokens it involves). For attention, embed_dim is
    # used, the row and layer sizes above are not; its own sizes:
    #   attention_width   size of each token
    #   attention_layers  rounds of every token looking at every other
    #   attention_heads   separate "questions" each token asks per round
    architecture: str = "attention"
    attention_width: int = 256
    attention_layers: int = 4
    attention_heads: int = 8


def make_model(config, env=None, device="cpu"):
    """Build a MaskablePPO with fresh random weights from config.

    env only supplies the observation and action spaces; it is never stepped here.
    """
    # One extractor for both heads in either: the value and the policy look at the same game.
    if config.architecture == "attention":
        policy = AttentionPolicy
        policy_kwargs = {"net_arch": {"pi": [], "vf": []},  # no MLP: the heads read the tokens directly
                         "features_extractor_class": AttentionExtractor,
                         "features_extractor_kwargs": {"embed_dim": config.embed_dim,
                                                       "width": config.attention_width,
                                                       "layers": config.attention_layers,
                                                       "heads": config.attention_heads},
                         "share_features_extractor": True}
    elif config.architecture == "mlp":
        policy = "MultiInputPolicy"
        policy_kwargs = {"net_arch": {"pi": list(config.policy_layers), "vf": list(config.value_layers)},
                         "features_extractor_class": Sts2Extractor,
                         "features_extractor_kwargs": {"embed_dim": config.embed_dim,
                                                       "width_scale": config.row_width_scale},
                         "share_features_extractor": True}
    else:
        raise ValueError(f"architecture must be mlp or attention, not {config.architecture!r}")
    return MaskablePPO(
        policy,
        env if env is not None else Sts2Env(),
        n_steps=config.n_steps,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        learning_rate=config.learning_rate,
        ent_coef=config.ent_coef,
        clip_range=config.clip_range,
        n_epochs=config.n_epochs,
        batch_size=config.batch_size,
        policy_kwargs=policy_kwargs,
        device=device,
    )
