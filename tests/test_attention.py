"""The attention network: shapes, slot symmetry, absent rows, and that it trains."""
import copy
import dataclasses

import numpy as np
import pytest
import torch as th

from model.model_utils import train, uniform_kl
from model.policy import TrainingConfig, make_model
from sts2.env import EXTRAS, GROUPS, N_ACTIONS, PLAY_BASE, POTION_BASE, TARGETS, Sts2Env
from sts2.attention import WRITES_TO_TOKENS, word_table
from sts2.vocab import VOCABS, WORD_IDS, WORDS
from tests.conftest import load_sts2
from tests.rollouts import fill, make_buffer, play

SMALL = TrainingConfig(n_steps=64, batch_size=32, embed_dim=8, attention_width=32,
                       attention_layers=2, attention_heads=4)


@pytest.fixture(scope="module")
def model():
    th.manual_seed(0)
    return make_model(SMALL)


def observe(payload):
    env = Sts2Env()
    env.update_game_state(payload)
    return {key: th.as_tensor(value)[None] for key, value in env.observe().items()}


def combat(enemies=3, hand=4):
    """A fight with distinct enemies and cards, so swapping two of them changes the observation."""
    payload = copy.deepcopy(load_sts2("combat_play"))
    first = payload["enemies"][0]
    payload["enemies"] = [dict(first, index=i, hp=10 + 7 * i, max_hp=40 + i) for i in range(enemies)]
    card = payload["hand"][0]
    payload["hand"] = [dict(card, index=i, cost=i % 3, damage=6 + i) for i in range(hand)]
    return payload


def logits(model, obs):
    with th.no_grad():
        features = model.policy.extract_features(obs, model.policy.features_extractor)
        return model.policy.action_net(features)[0]


def swap_rows(obs, group, a, b):
    swapped = {key: value.clone() for key, value in obs.items()}
    for kind in ("ids", "num"):
        rows = swapped[f"{group}_{kind}"][0]
        rows[[a, b]] = rows[[b, a]]
    return swapped


def test_it_scores_every_action_and_values_the_position(model):
    obs = observe(combat())
    assert logits(model, obs).shape == (N_ACTIONS,)
    with th.no_grad():
        assert model.policy.predict_values(obs).shape == (1, 1)


def test_swapping_two_enemies_swaps_their_scores_and_nothing_else(model):
    obs = observe(combat())
    before, after = logits(model, obs), logits(model, swap_rows(obs, "enemies", 0, 1))
    # Enemy row j is target j + 1. A card aimed at enemy 0 before is aimed at it in row 1 after.
    expected = before.clone()
    for base, sources in ((PLAY_BASE, 10), (POTION_BASE, 5)):
        for s in range(sources):
            first, second = base + s * TARGETS + 1, base + s * TARGETS + 2
            expected[[first, second]] = before[[second, first]]
    assert th.allclose(after, expected, atol=1e-5)


def test_swapping_two_hand_cards_swaps_their_scores(model):
    obs = observe(combat())
    before, after = logits(model, obs), logits(model, swap_rows(obs, "hand", 0, 2))
    card = lambda logit, h: logit[PLAY_BASE + h * TARGETS:PLAY_BASE + (h + 1) * TARGETS]
    assert th.allclose(card(after, 0), card(before, 2), atol=1e-5)
    assert th.allclose(card(after, 2), card(before, 0), atol=1e-5)


def test_what_is_written_in_an_absent_row_changes_nothing(model):
    obs = observe(combat(enemies=2))
    noisy = {key: value.clone() for key, value in obs.items()}
    noisy["enemies_ids"][0, 3:] = 5  # rows 3-4: no enemy there (their "present" column stays 0)
    noisy["enemies_num"][0, 3:, 1:] = 0.7
    assert th.allclose(logits(model, obs), logits(model, noisy), atol=1e-6)


def test_a_decision_scores_the_same_alone_and_in_a_batch(model):
    # In a batch, rows present in one decision are kept for all and masked in the others.
    small, big = observe(combat(enemies=1, hand=2)), observe(combat(enemies=4, hand=7))
    batch = {key: th.cat([small[key], big[key]]) for key in small}
    with th.no_grad():
        features = model.policy.extract_features(batch, model.policy.features_extractor)
        together = model.policy.action_net(features)
    assert th.allclose(together[0], logits(model, small), atol=1e-5)
    assert th.allclose(together[1], logits(model, big), atol=1e-5)


def test_a_ppo_update_runs_and_moves_the_weights():
    th.manual_seed(1)
    model = make_model(SMALL)
    before = [p.detach().clone() for p in model.policy.parameters()]
    stats = train(model, fill(make_buffer(model.observation_space, size=64)))
    assert stats.steps == 64
    assert any(not th.equal(a, b) for a, b in zip(before, model.policy.parameters()))


def test_training_groups_fights_apart_from_map_and_shop_screens():
    fight, shop = observe(combat()), observe(load_sts2("shop"))
    observations = {key: th.cat([fight[key], shop[key], fight[key]]).numpy() for key in fight}
    groups = make_model(SMALL).policy.minibatch_groups(observations)
    assert groups[0] == groups[2] != groups[1]


def test_the_kl_brake_stops_an_update_that_moves_too_far():
    th.manual_seed(1)
    model = make_model(SMALL)
    model.policy.optimizer.param_groups[0]["lr"] = 0.05  # big steps: KL passes any small target at once
    stats = train(model, fill(make_buffer(model.observation_space, size=64)), target_kl=1e-4)
    assert stats.epochs < model.n_epochs


def test_the_campfire_term_makes_upgrading_likely_again_when_resting_is_all_it_does():
    th.manual_seed(1)
    model = make_model(SMALL)
    policy = model.policy
    env = Sts2Env()
    env.update_game_state(load_sts2("rest_site"))
    obs = observe(load_sts2("rest_site"))
    mask = th.as_tensor(env.action_mask())[None]
    rest, smith = [int(i) for i in mask[0].nonzero().flatten()[:2]]
    action = th.tensor([rest])

    explore = {"rest_site": 1.0}
    assert policy.exploration(obs, explore).tolist() == [1.0]
    assert policy.exploration(observe(combat()), explore).tolist() == [0.0]

    expected = policy.evaluate_actions(obs, action, action_masks=mask)
    values, log_prob, entropy, log_probs = policy.evaluate_all(obs, action, mask)
    for got, want in zip((values, log_prob, entropy), expected):
        assert th.allclose(got, want, atol=1e-6)

    optimizer = th.optim.Adam(policy.parameters(), lr=3e-3)
    for _ in range(60):  # teach it to always rest
        optimizer.zero_grad()
        (-policy.evaluate_all(obs, action, mask)[1].mean()).backward()
        optimizer.step()
    dropped = policy.evaluate_all(obs, action, mask)[3][0, smith].exp().item()
    for _ in range(60):
        optimizer.zero_grad()
        uniform_kl(policy.evaluate_all(obs, action, mask)[3], mask, policy.exploration(obs, explore)).backward()
        optimizer.step()
    revived = policy.evaluate_all(obs, action, mask)[3][0, smith].exp().item()
    assert dropped < 0.01 and revived > 0.3


def test_the_added_inputs_change_nothing_until_they_are_trained(model):
    obs = observe(combat())
    filled = {key: value.clone() for key, value in obs.items()}
    for group in EXTRAS:
        filled[f"{group}_num"] = th.rand_like(filled[f"{group}_num"])
        if EXTRAS[group].ids:
            filled[f"{group}_ids"] = th.ones_like(filled[f"{group}_ids"])
    assert th.equal(logits(model, obs), logits(model, filled))

    trained = copy.deepcopy(model)
    for layer in WRITES_TO_TOKENS:
        th.nn.init.normal_(trained.policy.features_extractor.extra[layer].weight)
    assert not th.allclose(logits(trained, obs), logits(trained, filled), atol=1e-3)


def test_a_minibatch_worked_through_in_pieces_gives_the_same_update():
    config = dataclasses.replace(SMALL, n_epochs=1, batch_size=128)
    decision = GROUPS["global"].ids.index("decision")

    def update(piece_size):
        th.manual_seed(0)
        np.random.seed(0)
        model = make_model(config)
        buffer = play(model)
        buffer.observations["global_ids"][::5, 0, decision] = VOCABS["decision"].id_of("rest_site")
        stats = train(model, buffer, explore={"rest_site": 0.05, "card_reward": 0.02}, piece_size=piece_size)
        return stats, [parameter.grad for parameter in model.policy.parameters()]

    (stats, gradients), (stats_in_pieces, gradients_in_pieces) = update(128), update(50)  # 50, 50, 28
    assert stats_in_pieces == pytest.approx(stats, rel=1e-3, abs=1e-5)
    for whole, summed in zip(gradients, gradients_in_pieces):
        assert th.allclose(whole, summed, atol=1e-5)
    assert any(gradient.abs().max() > 1e-3 for gradient in gradients)


def test_each_decision_explores_with_its_own_coefficient(model):
    coefs = {"rest_site": 0.5, "card_reward": 0.25}
    for payload, weight in (("rest_site", 0.5), ("card_reward", 0.25), ("shop", 0.0)):
        assert model.policy.exploration(observe(load_sts2(payload)), coefs).tolist() == [weight]


def test_the_words_of_a_card_are_what_its_text_says():
    def words(label, name):
        return {WORDS[i] for i in WORD_IDS[label][VOCABS[label].id_of(name)]}

    assert words("card", "Accuracy") == {"additional", "damage", "deal", "shiv"}
    assert "shiv" in words("card", "Blade Dance") & words("relic", "Ninja Scroll") & words("power", "Accuracy")
    assert "poison" in words("card", "Deadly Poison") & words("relic", "Snecko Skull")
    assert "shiv" not in words("card", "Backflip")
    # Late in lists where two names share an id, so a position isn't an id.
    assert words("power", "Weak") >= {"attack", "damage", "less"}
    assert words("relic", "Snecko Skull") == {"additional", "apply", "poison"}
    for label in WORD_IDS:
        assert word_table(label).shape == (VOCABS[label].size, len(WORDS))
        assert not word_table(label)[0].any()  # an unknown name says nothing


def test_words_change_nothing_until_they_are_trained_and_then_carry_over_between_cards():
    th.manual_seed(0)
    model = make_model(SMALL)
    extractor = model.policy.features_extractor
    assert not extractor.words.weight.any()
    before = extractor._names()["card"].detach()
    assert th.equal(before, extractor.embeddings["card"].weight)

    fill_buffer = play(model)
    fill_buffer.observations["hand_ids"][:, :, 0] = VOCABS["card"].id_of("Blade Dance")
    fill_buffer.observations["hand_num"][:, :, 0] = 1.0
    train(model, fill_buffer)
    assert extractor.words.weight.any()
    moved = (extractor.words(extractor.words_card)).norm(dim=1)
    assert moved[VOCABS["card"].id_of("Accuracy")] > 0  # never seen, but shares "shiv"
