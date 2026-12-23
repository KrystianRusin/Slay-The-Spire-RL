"""The STS2 environment against real host payloads (tests/fixtures/sts2).

Each fixture is the first payload of one decision type that the headless host
sent during random-bot runs, so these check the encoder and the legal-action
table on the shapes the game actually produces.
"""
import copy

import numpy as np
import pytest

from sts2.env import (ACT_CLEARED, EXTRAS, BOSS_ARRIVAL_HP, BOSS_DAMAGE_WEIGHT, CONFIRM, DISCARD_BASE, HP_WEIGHT, KILL_BONUS, ELITE_WON, END_TURN, GROUPS, N_ACTIONS, OPTION_BASE, PLAY_BASE, POTION_BASE,
                      RUN_WON, SKIP, TARGETS, Sts2Env)
from sts2.vocab import VOCABS
from tests.conftest import load_sts2, sts2_fixture_names


def env_on(payload, character="Ironclad"):
    env = Sts2Env(character)
    env.update_game_state(payload)
    return env


@pytest.mark.parametrize("name", sts2_fixture_names())
def test_every_payload_encodes_inside_the_declared_space(name):
    env = env_on(load_sts2(name))
    obs = env.observe()
    assert set(obs) == set(env.observation_space.spaces)
    for key, space in env.observation_space.spaces.items():
        assert obs[key].shape == space.shape, key
        assert space.contains(obs[key]), key


@pytest.mark.parametrize("name", sts2_fixture_names())
def test_every_payload_has_a_legal_action_and_a_command_for_it(name):
    env = env_on(load_sts2(name))
    commands = env.commands()
    mask = env.action_mask()
    assert mask.shape == (N_ACTIONS,) and mask.any()
    assert set(np.flatnonzero(mask)) == set(commands)
    for command in commands.values():
        assert command is None or command["cmd"] == "action"


def test_combat_offers_each_playable_card_at_each_live_enemy_or_untargeted():
    payload = load_sts2("combat_play")
    env = env_on(payload)
    commands = env.commands()
    assert END_TURN in commands
    enemies = [e for e in payload["enemies"] if e["hp"] > 0]
    for h, card in enumerate(payload["hand"]):
        slots = {a for a in commands if PLAY_BASE + h * TARGETS <= a < PLAY_BASE + (h + 1) * TARGETS}
        if not card["can_play"]:
            assert not slots
        elif card["target_type"] == "AnyEnemy":
            assert len(slots) == len(enemies)
            for a in slots:
                target = a - PLAY_BASE - h * TARGETS - 1
                assert commands[a]["args"] == {"card_index": card["index"],
                                               "target_index": enemies[target]["index"]}
        else:
            assert slots == {PLAY_BASE + h * TARGETS}


def test_potions_can_be_drunk_in_combat_but_not_discarded():
    payload = copy.deepcopy(load_sts2("combat_play"))
    payload["player"]["potions"] = [{"index": 0, "id": "FAIRY_IN_A_BOTTLE", "name": "Fairy in a Bottle",
                                     "target_type": "Self"}]
    commands = env_on(payload).commands()
    assert commands[POTION_BASE]["action"] == "use_potion"
    assert not [a for a in commands if DISCARD_BASE <= a < OPTION_BASE]


def test_an_unplayable_card_is_not_offered():
    payload = copy.deepcopy(load_sts2("combat_play"))
    payload["hand"][0]["can_play"] = False
    commands = env_on(payload).commands()
    assert not any(PLAY_BASE <= a < PLAY_BASE + TARGETS for a in commands)


def test_names_in_the_payloads_are_in_the_vocabularies():
    combat = load_sts2("combat_play")
    assert all(card["name"] in VOCABS["card"] for card in combat["hand"])
    assert all(enemy["name"] in VOCABS["monster"] for enemy in combat["enemies"])
    assert all(relic["name"] in VOCABS["relic"] for relic in combat["player"]["relics"])
    obs = env_on(combat).observe()
    assert (obs["hand_ids"][: len(combat["hand"]), 0] > 0).all()


def test_the_character_is_part_of_the_observation():
    payload = load_sts2("map_select")
    a = env_on(payload, "Ironclad").observe()["global_ids"][0, 0]
    b = env_on(payload, "Regent").observe()["global_ids"][0, 0]
    assert a != b and a > 0 and b > 0


def test_a_shop_offers_only_what_you_can_afford_and_leaving():
    payload = copy.deepcopy(load_sts2("shop"))
    payload["player"]["gold"] = 0
    commands = env_on(payload).commands()
    assert set(commands) == {SKIP}
    assert commands[SKIP]["action"] == "leave_room"


def test_a_multi_card_selection_is_picked_one_card_at_a_time():
    payload = copy.deepcopy(load_sts2("card_select"))
    payload["min_select"], payload["max_select"] = 2, 2
    env = env_on(payload)
    first = env.commands()
    assert all(command is None for a, command in first.items() if a >= OPTION_BASE)
    assert CONFIRM not in first

    env.apply_internal(OPTION_BASE + 1)
    assert env.observe()["options_num"][1][GROUPS["options"].num.index("selected")] == 1.0
    second = env.commands()
    assert OPTION_BASE + 1 not in second  # already picked
    assert second[OPTION_BASE + 3]["args"] == {"indices": "1,3"}  # completes the selection


def test_a_single_card_selection_is_sent_at_once():
    commands = env_on(load_sts2("card_select")).commands()
    assert commands[OPTION_BASE]["args"] == {"indices": "0"}


def test_a_refused_action_is_not_offered_again_until_the_next_payload():
    payload = load_sts2("map_select")
    env = env_on(payload)
    env.refused.add(OPTION_BASE)
    assert OPTION_BASE not in env.commands()
    env.update_game_state(payload)
    assert OPTION_BASE in env.commands()


def test_climbing_a_floor_pays_and_hp_counts_the_same_both_ways():
    env = Sts2Env()
    before = load_sts2("map_select")
    after = copy.deepcopy(before)
    after["context"]["floor"] += 1
    assert env.calculate_reward(before, after) == pytest.approx(1.0 - 0.005)

    hurt = copy.deepcopy(before)
    hurt["player"]["hp"] -= 10
    assert env.calculate_reward(before, hurt) == pytest.approx(-HP_WEIGHT * 10 / hurt["player"]["max_hp"] - 0.005)
    # Healing the same 10 back pays what losing it cost: taking damage isn't a standing penalty.
    assert env.calculate_reward(hurt, before) == pytest.approx(HP_WEIGHT * 10 / hurt["player"]["max_hp"] - 0.005)


def test_damaging_enemies_pays_their_share_of_hp():
    env = Sts2Env()
    before = load_sts2("combat_play")
    after = copy.deepcopy(before)
    enemy = after["enemies"][0]
    enemy["hp"] -= 10
    total = sum(e["max_hp"] for e in before["enemies"])
    assert env.calculate_reward(before, after) == pytest.approx(10 / total - 0.005)


def won_fight(combat):
    """The card reward after combat: the fight was won from that payload."""
    reward = copy.deepcopy(load_sts2("card_reward"))
    reward["player"] = combat["player"]
    reward["context"] = combat["context"]
    return reward


def finishing(combat):
    """What winning from combat pays besides the win bonus: the HP left on every enemy, and every kill."""
    total = sum(e["max_hp"] for e in combat["enemies"])
    return sum(e["hp"] for e in combat["enemies"]) / total + KILL_BONUS


def test_winning_a_fight_and_the_run_pay_and_dying_costs():
    env = Sts2Env()
    combat = load_sts2("combat_play")
    assert env.calculate_reward(combat, won_fight(combat)) == pytest.approx(1.0 + finishing(combat) - 0.005)

    over = copy.deepcopy(load_sts2("game_over"))
    over["player"] = combat["player"]
    over["context"] = combat["context"]
    over["act"], over["floor"] = combat["context"]["act"], combat["context"]["floor"]
    over["victory"] = False
    assert env.calculate_reward(combat, over) == pytest.approx(-1.0 - 0.005)
    over["victory"] = True
    assert env.calculate_reward(combat, over) == pytest.approx(RUN_WON - 0.005)
    assert Sts2Env.is_done(over)


def test_beating_an_elite_pays_more_than_a_normal_fight():
    env = Sts2Env()
    combat = copy.deepcopy(load_sts2("combat_play"))
    combat["context"]["room_type"] = "Elite"
    assert env.calculate_reward(combat, won_fight(combat)) == pytest.approx(ELITE_WON + finishing(combat) - 0.005)


def test_a_choice_made_mid_fight_is_not_a_win():
    # Discarding or exhausting a card asks for a card_select inside the fight:
    # it used to pay the win bonus, so playing discard cards paid for itself.
    env = Sts2Env()
    combat = load_sts2("combat_play")
    choose = copy.deepcopy(load_sts2("card_select"))
    choose["player"], choose["context"] = combat["player"], combat["context"]
    assert env.calculate_reward(combat, choose) == pytest.approx(-0.005)


def two_enemies(hp=(20, 20)):
    combat = copy.deepcopy(load_sts2("combat_play"))
    first = combat["enemies"][0]
    combat["enemies"] = [dict(first, index=i, hp=h, max_hp=20) for i, h in enumerate(hp)]
    return combat


def test_finishing_an_enemy_pays_more_than_the_same_damage_spread_out():
    env = Sts2Env()
    before = two_enemies(hp=(5, 20))
    killed = two_enemies(hp=(0, 20))  # 5 damage that kills the first
    chipped = two_enemies(hp=(5, 15))  # 5 damage into the healthy one
    kill, chip = env.calculate_reward(before, killed), env.calculate_reward(before, chipped)
    assert chip == pytest.approx(5 / 40 - 0.005)
    assert kill == pytest.approx(5 / 40 + KILL_BONUS * 20 / 40 - 0.005)


def test_a_dead_enemy_dropped_from_the_list_still_counts_as_killed():
    env = Sts2Env()
    before = two_enemies(hp=(5, 20))
    gone = two_enemies(hp=(20,))
    gone["enemies"][0]["index"] = 1
    assert env.calculate_reward(before, gone) == pytest.approx(5 / 40 + KILL_BONUS * 20 / 40 - 0.005)


def test_a_summon_joins_the_fights_total_so_killing_it_pays_little():
    env = Sts2Env()
    before = two_enemies(hp=(20, 20))
    summoned = copy.deepcopy(before)
    summoned["enemies"].append(dict(before["enemies"][0], index=2, hp=4, max_hp=4))
    env.calculate_reward(before, summoned)
    killed = copy.deepcopy(summoned)
    killed["enemies"][2]["hp"] = 0
    assert env.calculate_reward(summoned, killed) == pytest.approx(4 / 44 + KILL_BONUS * 4 / 44 - 0.005)


def test_clearing_an_act_pays_about_as_much_as_its_floors():
    env = Sts2Env()
    before = load_sts2("map_select")
    after = copy.deepcopy(before)
    after["context"]["act"] += 1
    after["context"]["floor"] = 1
    assert env.calculate_reward(before, after) == pytest.approx(ACT_CLEARED - 0.005)
    assert ACT_CLEARED >= 15  # an act is ~16 floors: beating its boss must matter as much


def test_damaging_a_boss_pays_more_per_share_of_hp():
    env = Sts2Env()
    before = copy.deepcopy(load_sts2("combat_play"))
    before["context"]["room_type"] = "Boss"
    after = copy.deepcopy(before)
    after["enemies"][0]["hp"] -= 10
    total = sum(e["max_hp"] for e in before["enemies"])
    assert env.calculate_reward(before, after) == pytest.approx(BOSS_DAMAGE_WEIGHT * 10 / total - 0.005)


def test_walking_into_a_boss_fight_pays_for_the_hp_left():
    env = Sts2Env()
    before = copy.deepcopy(load_sts2("map_select"))
    before["context"]["room_type"] = "Map"
    boss = copy.deepcopy(load_sts2("combat_play"))
    boss["context"] = dict(before["context"], room_type="Boss")
    boss["player"] = dict(before["player"], hp=before["player"]["max_hp"] // 2)
    share = boss["player"]["hp"] / boss["player"]["max_hp"]
    hp_lost = (before["player"]["hp"] - boss["player"]["hp"]) / boss["player"]["max_hp"]
    assert env.calculate_reward(before, boss) == pytest.approx(BOSS_ARRIVAL_HP * share - HP_WEIGHT * hp_lost - 0.005)

    # Only on the way in: the turns of the fight itself don't pay it again.
    assert env.calculate_reward(boss, copy.deepcopy(boss)) == pytest.approx(-0.005)


def test_a_payload_missing_the_players_hp_costs_nothing_overall():
    env = Sts2Env()
    before = load_sts2("map_select")
    blank = copy.deepcopy(before)
    blank["player"] = dict(before["player"], hp=0, max_hp=0)  # some payload without the player's HP
    there, back = env.calculate_reward(before, blank), env.calculate_reward(blank, before)
    assert there + back == pytest.approx(2 * -0.005)


def test_with_the_learners_discount_hp_is_a_true_potential():
    gamma = 0.99
    env = Sts2Env(gamma=gamma)
    before = load_sts2("map_select")
    max_hp = before["player"]["max_hp"]
    hurt = copy.deepcopy(before)
    hurt["player"]["hp"] -= 10
    share = lambda state: state["player"]["hp"] / max_hp
    assert env.calculate_reward(before, hurt) == pytest.approx(HP_WEIGHT * (gamma * share(hurt) - share(before)) - 0.005)
    # Over a loss and the heal that undoes it, discounted the way returns are,
    # the HP terms cancel up to the potential they started from.
    there, back = env.calculate_reward(before, hurt) + 0.005, env.calculate_reward(hurt, before) + 0.005
    assert there + gamma * back == pytest.approx(HP_WEIGHT * share(before) * (gamma ** 2 - 1))


def test_an_event_that_keeps_coming_back_unchanged_is_left():
    # A crashed event in the host: every choice is accepted and the same screen returns.
    from sts2.env import DEAD_EVENT_REPEATS, SKIP, action
    env = Sts2Env()
    event = load_sts2("event_choice")
    env.update_game_state(event)
    for _ in range(DEAD_EVENT_REPEATS - 1):
        env.update_game_state(copy.deepcopy(event))
    assert len(env.commands()) > 1  # still choosing
    env.update_game_state(copy.deepcopy(event))
    assert env.commands() == {SKIP: action("leave_room")}


def test_an_event_screen_where_something_changed_is_not_a_repeat():
    from sts2.env import DEAD_EVENT_REPEATS
    env = Sts2Env()
    event = load_sts2("event_choice")
    for gold in range(DEAD_EVENT_REPEATS + 2):  # e.g. paying gold each time: the event is working
        changed = copy.deepcopy(event)
        changed["player"]["gold"] = gold
        env.update_game_state(changed)
    assert not env.event_is_dead


def num(obs, group, column, row=0):
    return obs[f"{group}_num"][row][EXTRAS[group].num.index(column)]


def test_the_boss_is_in_every_observation():
    seen = {load_sts2(name)["context"]["boss"]["id"]: int(env_on(load_sts2(name)).observe()["situation_ids"][0, 0])
            for name in ("combat_play", "shop", "card_reward", "map_select")}
    assert len(seen) == 2 and 0 not in seen.values() and len(set(seen.values())) == 2


def test_map_options_say_what_is_beyond_them_and_the_chosen_node_is_remembered():
    payload = load_sts2("map_select")
    first, second = payload["choices"][:2]
    at = lambda c: {"col": c["col"], "row": c["row"]}
    elite = {"col": 0, "row": 2, "type": "Elite", "children": []}
    payload["map"] = [[{**at(first), "type": "Monster", "children": [at(elite)]},
                       {**at(second), "type": "Monster", "children": []}], [elite]]
    env = env_on(payload)
    obs = env.observe()
    assert num(obs, "map_options", "near_Elite", 0) == 1 and num(obs, "map_options", "near_Elite", 1) == 0

    env.update_game_state(load_sts2("combat_play"), {"action": "select_map_node", "args": at(first)})
    assert num(env.observe(), "situation", "near_Elite") == 1

    later = load_sts2("rest_site")
    later["context"]["act"] = 2
    env.update_game_state(later)
    assert not env.observe()["situation_num"].any()  # another act's map


def test_a_selection_in_a_fight_shows_the_fight_and_the_card_that_opened_it():
    fight, select = load_sts2("combat_play"), load_sts2("card_select")
    env = env_on(fight)
    card = fight["hand"][1]
    select["fight"] = fight
    env.update_game_state(select, {"action": "play_card", "args": {"card_index": card["index"]}})
    obs = env.observe()
    in_fight = env_on(fight).observe()
    for group in ("hand", "enemies", "player_powers"):
        assert np.array_equal(obs[f"{group}_num"], in_fight[f"{group}_num"])
    assert obs["enemies_num"][0, 0] == 1
    assert obs["situation_ids"][0, 1] == VOCABS["card"].id_of(card["name"])
    assert obs["situation_ids"][0, 3] == VOCABS["decision"].id_of("combat_play")
    assert not any(PLAY_BASE <= a < OPTION_BASE for a in env.commands())  # only the selection can be answered

    env.update_game_state(fight)
    assert not env.observe()["situation_ids"][0, 1:].any()


def test_piles_are_counted_per_card_and_marked_on_the_deck():
    payload = load_sts2("combat_play")
    payload["player"]["deck"] = [{"name": "Strike", "type": "Attack"}, {"name": "Strike+", "type": "Attack"}]
    payload["draw_pile"] = [{"name": "Strike", "type": "Attack", "upgraded": False, "count": 3},
                            {"name": "Wound", "type": "Status", "upgraded": False, "count": 1}]
    payload["discard_pile"] = [{"name": "Strike", "type": "Attack", "upgraded": False, "count": 1}]
    obs = env_on(payload).observe()
    assert (num(obs, "deck_piles", "in_draw"), num(obs, "deck_piles", "in_discard")) == (pytest.approx(0.6), pytest.approx(0.2))
    assert num(obs, "deck_piles", "in_draw", 1) == 0  # the upgraded one isn't there
    assert obs["piles_num"][:, 0].sum() == 2
    assert obs["piles_ids"][1, 0] == VOCABS["card"].id_of("Wound")
