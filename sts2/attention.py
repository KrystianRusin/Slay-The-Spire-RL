import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from sts2.env import GROUPS, MAX_ENEMIES, MAX_HAND, MAX_OPTIONS, MAX_POTIONS, N_ACTIONS
from sts2.vocab import VOCABS

# The groups whose tokens the heads read, in the order they're flattened.
HEAD_GROUPS = (("global", 1), ("hand", MAX_HAND), ("enemies", MAX_ENEMIES), ("potions", MAX_POTIONS),
               ("options", MAX_OPTIONS))
HEAD_TOKENS = sum(rows for _, rows in HEAD_GROUPS)


class AttentionExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, embed_dim=64, width=256, layers=4, heads=8):
        super().__init__(observation_space, features_dim=HEAD_TOKENS * width)
        self.width = width
        labels = sorted({label for group in GROUPS.values() for label in group.ids})
        self.embeddings = nn.ModuleDict({label: nn.Embedding(VOCABS[label].size, embed_dim) for label in labels})
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(len(group.ids) * embed_dim + group.n_num, width), nn.ReLU(),
                                nn.Linear(width, width))
            for name, group in GROUPS.items()
        })
        self.kinds = nn.ParameterDict({name: nn.Parameter(th.zeros(width)) for name in GROUPS})
        layer = nn.TransformerEncoderLayer(width, heads, dim_feedforward=2 * width, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, observations):
        tokens, present, spans, start = [], [], {}, 0
        for name, group in GROUPS.items():
            ids = observations[f"{name}_ids"].long()
            num = observations[f"{name}_num"]
            embedded = [self.embeddings[label](ids[..., col].clamp(0, VOCABS[label].size - 1))
                        for col, label in enumerate(group.ids)]
            tokens.append(self.encoders[name](th.cat([*embedded, num], dim=-1)) + self.kinds[name])
            present.append(num[..., 0] > 0)  # column 0 is "this row is present"
            spans[name] = (start, start + group.rows)
            start += group.rows
        tokens, present = th.cat(tokens, dim=1), th.cat(present, dim=1)  # (batch, all rows, width), (batch, all rows)

        # Only rows present somewhere in the batch go through attention (cost
        # grows with the square of the count): for one actor's decision that's
        # just the cards, enemies... that exist. The rest of the batch's
        # absent rows are masked so nothing attends to them.
        # The global row is always present (it carries the value and the global actions).
        keep = present.any(dim=0)
        # On a GPU (the learner) the transformer layers run in bfloat16, about
        # twice as fast; everything else stays float32. Actors run on the CPU
        # in float32, so the learner's log-probs differ from theirs by a little
        # (measured: up to ~3% in the probability ratio, mean ~0.6%, well
        # inside PPO's 20% clip). The first-ratio check reads ~0.03, not ~0.
        with th.autocast(device_type="cuda", dtype=th.bfloat16, enabled=tokens.is_cuda):
            encoded = self.encoder(tokens[:, keep], src_key_padding_mask=~present[:, keep]).float()
        out = tokens.new_zeros(tokens.shape)
        out[:, keep] = self.norm(encoded)
        out = out * present.unsqueeze(-1)  # absent rows: zeros (their actions are masked anyway)

        heads = [out[:, spans[name][0]:spans[name][1]] for name, _ in HEAD_GROUPS]
        return th.cat(heads, dim=1).flatten(start_dim=1)


def split_tokens(latent, width):
    """The flat features back into (global, hand, enemies, potions, options) token tensors."""
    tokens = latent.view(latent.shape[0], HEAD_TOKENS, width)
    parts, start = [], 0
    for _, rows in HEAD_GROUPS:
        parts.append(tokens[:, start:start + rows])
        start += rows
    glob, hand, enemies, potions, options = parts
    return glob[:, 0], hand, enemies, potions, options


class PairScore(nn.Module):
    """A score for every (source, target) pair, from both tokens and the global one, with shared weights."""

    def __init__(self, width):
        super().__init__()
        self.source, self.target, self.glob = (nn.Linear(width, width), nn.Linear(width, width, bias=False),
                                               nn.Linear(width, width, bias=False))
        self.out = nn.Linear(width, 1)

    def forward(self, sources, targets, glob):
        # (batch, S, 1, w) + (batch, 1, T, w) + (batch, 1, 1, w): every pair without building pairs by hand.
        hidden = (self.source(sources)[:, :, None] + self.target(targets)[:, None]
                  + self.glob(glob)[:, None, None])
        return self.out(th.relu(hidden)).squeeze(-1)  # (batch, S, T)


class OneScore(nn.Module):
    """A score for every token, from it and the global token."""

    def __init__(self, width):
        super().__init__()
        self.token, self.glob = nn.Linear(width, width), nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, 1)

    def forward(self, tokens, glob):
        return self.out(th.relu(self.token(tokens) + self.glob(glob)[:, None])).squeeze(-1)  # (batch, N)


class PointerHead(nn.Module):
    """The 148 action logits, in sts2/env.py's order, each from the tokens its action involves."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.no_target = nn.Parameter(th.zeros(width))  # stands in for the enemy when a card has no target
        self.play, self.potion = PairScore(width), PairScore(width)
        self.discard, self.option = OneScore(width), OneScore(width)
        self.globals = nn.Linear(width, 3)  # end turn, skip, confirm

    def forward(self, latent):
        glob, hand, enemies, potions, options = split_tokens(latent, self.width)
        targets = th.cat([self.no_target.expand(enemies.shape[0], 1, -1), enemies], dim=1)  # target 0: none
        end_turn, skip, confirm = self.globals(glob).split(1, dim=1)
        logits = th.cat([end_turn,
                         self.play(hand, targets, glob).flatten(1),  # hand card h at target t: h * TARGETS + t
                         self.potion(potions, targets, glob).flatten(1),
                         self.discard(potions, glob),
                         self.option(options, glob),
                         skip, confirm], dim=1)
        assert logits.shape[1] == N_ACTIONS
        return logits


class ValueHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.net = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, latent):
        return self.net(split_tokens(latent, self.width)[0])


class AttentionPolicy(MaskableActorCriticPolicy):
    """MaskablePPO's policy with the pointer and value heads in place of its two output Linears."""

    @staticmethod
    def minibatch_groups(observations):
        """A group per step, for training to put similar steps in the same minibatch (see
        CustomRolloutBuffer.get). A minibatch pays attention for every row present in any of
        its steps, so mixing fights (hand, enemies) with map and shop screens (options) makes
        every step carry both. Grouped: ~40% less time per round."""
        in_fight = observations["hand_num"][:, :, 0].any(axis=1)
        has_options = observations["options_num"][:, :, 0].any(axis=1)
        return in_fight.astype(np.int8) * 2 + has_options.astype(np.int8)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        width = self.features_extractor.width
        self.action_net, self.value_net = PointerHead(width), ValueHead(width)
        # Small final layers, as SB3 does for its own: the first policy is
        # close to uniform over legal actions, and the first values near 0.
        for head, gain in ((self.action_net, 0.01), (self.value_net, 1.0)):
            for module in head.modules():
                if isinstance(module, nn.Linear) and module.out_features in (1, 3):
                    nn.init.orthogonal_(module.weight, gain=gain)
                    nn.init.zeros_(module.bias)
        # The optimizer was made for the Linears just replaced.
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
