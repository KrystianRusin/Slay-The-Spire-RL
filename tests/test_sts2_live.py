"""The real-game adapter (sts2/live.py): mod states in the shapes its API
documents become payloads the trained environment can encode, and the
policy's commands become the mod's actions."""
import pytest

from sts2.env import END_TURN, EXTRAS, OPTION_BASE, PLAY_BASE, SKIP, TARGETS, Sts2Env
from sts2.live import CHEST_POLLS, LiveGame
from sts2.vocab import VOCABS

PLAYER = {
    "character": "The Ironclad", "hp": 70, "max_hp": 80, "block": 0, "gold": 120,
    "relics": [{"id": "BURNING_BLOOD", "name": "Burning Blood"}],
    "potions": [{"id": "FIRE_POTION", "name": "Fire Potion", "slot": 0, "target_type": "AnyEnemy"}],
    "max_potion_slots": 3, "status": [],
}


def combat_state():
    player = dict(PLAYER, energy=3, max_energy=3, draw_pile_count=5, discard_pile_count=0,
                  hand=[{"index": 0, "name": "Strike", "type": "Attack", "cost": "1", "target_type": "AnyEnemy",
                         "can_play": True, "description": "Deal 6 damage.", "is_upgraded": False},
                        {"index": 1, "name": "Defend", "type": "Skill", "cost": "1", "target_type": "Self",
                         "can_play": True, "description": "Gain 5 Block.", "is_upgraded": False}],
                  draw_pile=[{"name": "Bash", "cost": "2"}], discard_pile=[], exhaust_pile=[])
    return {"state_type": "monster", "run": {"act": 1, "floor": 2, "ascension": 0}, "player": player,
            "battle": {"round": 1, "turn": "player", "is_play_phase": True,
                       "enemies": [{"entity_id": "JAW_WORM_0", "name": "Jaw Worm", "hp": 40, "max_hp": 44,
                                    "block": 0, "status": [{"name": "Strength", "amount": 3}],
                                    "intents": [{"type": "Attack", "label": "5x2"}]}]}}


def encode(game, mod_state):
    env = Sts2Env("Ironclad")
    env.update_game_state(game.to_payload(mod_state))
    obs = env.observe()
    for key, space in env.observation_space.spaces.items():
        assert space.contains(obs[key]), key
    return env


def test_a_combat_screen_encodes_and_targets_by_entity_id():
    game = LiveGame()
    env = encode(game, combat_state())
    commands = env.commands()
    assert END_TURN in commands
    strike = commands[PLAY_BASE + 0 * TARGETS + 1]
    assert game.to_requests(strike) == [{"action": "play_card", "card_index": 0, "target": "JAW_WORM_0"}]
    defend = commands[PLAY_BASE + 1 * TARGETS]
    assert game.to_requests(defend) == [{"action": "play_card", "card_index": 1}]
    assert env.state["hand"][0]["stats"] == {"damage": 6}
    assert env.state["enemies"][0]["intents"][0]["total_damage"] == 10


def test_the_deck_seen_in_combat_is_kept_for_later_screens():
    game = LiveGame()
    game.to_payload(combat_state())
    map_state = {"state_type": "map", "run": {"act": 1, "floor": 2}, "player": PLAYER,
                 "map": {"next_options": [{"index": 0, "col": 2, "row": 3, "type": "RestSite"},
                                          {"index": 1, "col": 4, "row": 3, "type": "Elite"}]}}
    env = encode(game, map_state)
    assert len(env.state["player"]["deck"]) == 3
    second = env.commands()[OPTION_BASE + 1]
    assert game.to_requests(second) == [{"action": "choose_map_node", "index": 1}]


def test_a_shop_maps_each_purchase_to_its_flat_index():
    game = LiveGame()
    shop = {"state_type": "shop", "run": {"act": 1, "floor": 5}, "player": PLAYER,
            "shop": {"items": [
                {"index": 0, "category": "card", "price": 50, "is_stocked": True, "card_name": "Uppercut",
                 "card_type": "Attack", "card_cost": "2", "card_description": "Deal 13 damage."},
                {"index": 1, "category": "relic", "price": 150, "is_stocked": True, "relic_name": "Vajra"},
                {"index": 2, "category": "potion", "price": 50, "is_stocked": True, "potion_name": "Fire Potion"},
                {"index": 3, "category": "card_removal", "price": 75, "is_stocked": True}]}}
    env = encode(game, shop)
    commands = env.commands()
    requests = sorted(game.to_requests(c)[0]["index"] for a, c in commands.items() if a != SKIP)
    assert requests == [0, 2, 3]  # the relic costs more than the 120 gold
    assert game.to_requests(commands[SKIP]) == [{"action": "proceed"}]


def test_a_multi_card_selection_becomes_toggles_then_confirm():
    game = LiveGame()
    select = {"state_type": "card_select", "run": {"act": 1, "floor": 1}, "player": PLAYER,
              "card_select": {"screen_type": "transform", "prompt": "Choose 2 cards to Transform.",
                              "cards": [{"index": i, "name": "Strike", "type": "Attack", "cost": "1"}
                                        for i in range(4)]}}
    env = encode(game, select)
    assert env.commands()[OPTION_BASE] is None  # first pick stays local
    env.apply_internal(OPTION_BASE + 2)
    done = env.commands()[OPTION_BASE + 0]
    assert game.to_requests(done) == [{"action": "select_card", "index": 0}, {"action": "select_card", "index": 2},
                                      {"action": "confirm_selection"}]


@pytest.mark.parametrize("option_id, expected", [("rest", "HEAL"), ("smith", "SMITH")])
def test_rest_options_use_the_training_ids(option_id, expected):
    game = LiveGame()
    rest = {"state_type": "rest_site", "run": {"act": 1, "floor": 7}, "player": PLAYER,
            "rest_site": {"options": [{"index": 0, "id": option_id, "is_enabled": True}]}}
    env = encode(game, rest)
    assert env.options[0].ids[7] > 0
    assert env.state["options"][0]["option_id"] == expected
    assert game.to_requests(env.commands()[OPTION_BASE]) == [{"action": "choose_rest_option", "index": 0}]


def menu_clicks(state, character="Ironclad", game=None):
    """The menu options LiveGame clicks for state (without a game to click on)."""
    game = game or LiveGame(log=lambda message: None)
    clicked = []
    game.post = lambda body: clicked.append(body.get("option")) or {"status": "ok"}
    assert game.handle_automatically(state, character)
    return clicked


def test_menus_only_click_toward_a_new_run():
    assert menu_clicks({"state_type": "menu", "menu_screen": "main",
                        "options": ["singleplayer", "multiplayer", "compendium", "settings", "quit"]}) == ["singleplayer"]
    assert menu_clicks({"state_type": "menu", "menu_screen": "singleplayer",
                        "options": ["standard", "daily", "custom", "back"]}) == ["standard"]
    assert menu_clicks({"state_type": "menu", "menu_screen": "multiplayer",
                        "options": ["host", "back"]}) == ["back"]


def test_a_menu_without_the_way_forward_is_left_alone(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    # The main menu while it animates in: singleplayer isn't clickable yet.
    assert menu_clicks({"state_type": "menu", "menu_screen": "main", "options": ["settings", "quit"]}) == []
    # Settings has no options and the mod can't close it.
    assert menu_clicks({"state_type": "menu", "menu_screen": "settings"}) == []


def test_a_run_in_progress_is_continued():
    assert menu_clicks({"state_type": "menu", "menu_screen": "main",
                        "options": ["continue", "abandon_run", "settings", "quit"]}) == ["continue"]


def test_character_select_picks_the_character_then_embarks():
    game = LiveGame(log=lambda message: None)
    screen = {"state_type": "menu", "menu_screen": "character_select",
              "options": [{"name": "IRONCLAD", "enabled": True}, {"name": "DEFECT", "enabled": True},
                          {"name": "back", "enabled": True}]}
    assert menu_clicks(screen, "Defect", game) == ["defect"]
    assert menu_clicks(screen, "Defect", game) == ["embark"]


def test_pending_timeline_unlocks_are_mentioned_once_and_the_run_still_starts():
    said = []
    game = LiveGame(log=said.append)
    main = {"state_type": "menu", "menu_screen": "main", "options": ["singleplayer", "settings", "quit"],
            "blocked_options": [{"name": "timeline", "enabled": False, "reason": "manual_epoch_reveal_required"}]}
    assert menu_clicks(main, game=game) == ["singleplayer"]
    assert menu_clicks(main, game=game) == ["singleplayer"]
    assert sum("Timeline" in line for line in said) == 1


def rewards_screen(*items, floor=3):
    return {"state_type": "rewards", "run": {"floor": floor}, "player": {"potions": [], "max_potion_slots": 3},
            "rewards": {"items": [{"index": i, "type": t} for i, t in enumerate(items)]}}


def test_a_skipped_card_reward_is_not_opened_again():
    game = LiveGame(log=lambda message: None)
    posted = []
    game.post = lambda body: posted.append(body) or {"status": "ok"}

    game.handle_automatically(rewards_screen("card"), "Ironclad")
    # The policy skipped the cards: back on the same rewards screen, the card is still listed.
    game.to_requests({"action": "skip_card_reward"})
    game.handle_automatically(rewards_screen("card"), "Ironclad")
    # The next floor's card reward is opened as usual.
    game.handle_automatically(rewards_screen("card", floor=4), "Ironclad")

    assert posted == [{"action": "claim_reward", "index": 0}, {"action": "proceed"},
                      {"action": "claim_reward", "index": 0}]


def test_a_card_reward_is_opened_after_another_reward_took_its_index():
    # The Thieving Hopper returns the card it stole as a special_card; claiming it
    # moves the card reward to index 0.
    game = LiveGame(log=lambda message: None)
    posted = []
    game.post = lambda body: posted.append(body) or {"status": "ok"}

    game.handle_automatically(rewards_screen("special_card", "card", "card"), "Defect")
    game.handle_automatically(rewards_screen("card", "card"), "Defect")
    # Picked from the first: the second takes its place, and is skipped.
    game.handle_automatically(rewards_screen("card"), "Defect")
    game.to_requests({"action": "skip_card_reward"})
    game.handle_automatically(rewards_screen("card"), "Defect")

    assert posted == [{"action": "claim_reward", "index": 0}] * 3 + [{"action": "proceed"}]


def test_a_replay_leaves_the_stolen_card():
    game = LiveGame(log=lambda message: None)
    game.leave_rewards = ("special_card",)
    posted = []
    game.post = lambda body: posted.append(body) or {"status": "ok"}

    game.handle_automatically(rewards_screen("special_card", "card"), "Defect")
    game.handle_automatically(rewards_screen("special_card"), "Defect")  # picked from the card reward

    assert posted == [{"action": "claim_reward", "index": 1}, {"action": "proceed"}]


def treasure_room(floor=7, **treasure):
    return {"state_type": "treasure", "run": {"floor": floor}, "treasure": treasure}


def test_a_chest_is_looted_before_leaving_the_treasure_room(monkeypatch):
    monkeypatch.setattr("sts2.live.time.sleep", lambda seconds: None)
    game = LiveGame(log=lambda message: None)
    posted = []
    game.post = lambda body: posted.append(body) or {"status": "ok"}
    lantern = {"index": 0, "id": "LANTERN", "name": "Lantern"}

    game.handle_automatically(treasure_room(message="Opening chest...", can_proceed=True), "Ironclad")
    game.handle_automatically(treasure_room(relics=[lantern], can_proceed=True), "Ironclad")
    game.handle_automatically(treasure_room(relics=[lantern], can_proceed=True), "Ironclad")

    assert posted == [{"action": "claim_treasure_relic", "index": 0}, {"action": "proceed"}]


def test_an_empty_chest_is_left_after_a_while(monkeypatch):
    monkeypatch.setattr("sts2.live.time.sleep", lambda seconds: None)
    game = LiveGame(log=lambda message: None)
    posted = []
    game.post = lambda body: posted.append(body) or {"status": "ok"}
    for _ in range(CHEST_POLLS + 1):
        game.handle_automatically(treasure_room(can_proceed=True), "Ironclad")
    assert posted == [{"action": "proceed"}]


def test_an_event_page_with_only_proceed_is_clicked_through():
    game = LiveGame(log=lambda message: None)
    sent = []
    game.post = lambda body: sent.append(body) or {"status": "ok"}
    neow_done = {"state_type": "event", "event": {"event_id": "NEOW", "in_dialogue": False, "options": [
        {"index": 0, "title": "Proceed", "is_proceed": True}]}}
    assert game.handle_automatically(neow_done, "Silent")
    assert sent == [{"action": "choose_event_option", "index": 0}]
    choice = {"state_type": "event", "event": {"event_id": "NEOW", "in_dialogue": False, "options": [
        {"index": 0, "title": "Silver Crucible", "is_proceed": False}]}}
    assert not game.handle_automatically(choice, "Silent")


def test_a_choose_a_card_screen_is_picked_without_confirming():
    game = LiveGame(log=lambda message: None)
    game.to_payload({"state_type": "card_select", "card_select": {
        "screen_type": "choose", "prompt": "Choose a card.",
        "cards": [{"index": 0, "name": "Echoing Slash"}, {"index": 1, "name": "Dagger Throw"}]}})
    assert game.to_requests({"action": "select_cards", "args": {"indices": "1"}}) == [
        {"action": "select_card", "index": 1}]


def test_a_later_act_opens_on_floor_0_and_its_first_room_is_floor_1():
    game = LiveGame(log=lambda message: None)
    act2_map = {"state_type": "map", "run": {"act": 2, "floor": 17},
                "map": {"next_options": [{"index": 0, "col": 3, "row": 0, "type": "Ancient"}]}}
    assert game.to_payload(act2_map)["context"]["floor"] == 0
    ancient = {"state_type": "event", "run": {"act": 2, "floor": 18}, "event": {"event_id": "DARV", "options": []}}
    assert game.to_payload(ancient)["context"]["floor"] == 1


def test_the_map_the_boss_and_the_piles_reach_the_observation():
    game = LiveGame()
    map_state = {"state_type": "map", "run": {"act": 1, "floor": 2}, "player": PLAYER,
                 "map": {"next_options": [{"index": 0, "col": 2, "row": 3, "type": "Monster"}],
                         "current_position": {"col": 2, "row": 2}, "boss": {"col": 3, "row": 9, "id": "VANTOM_BOSS"},
                         "nodes": [{"col": 2, "row": 2, "type": "Monster", "children": [[2, 3]]},
                                   {"col": 2, "row": 3, "type": "Monster", "children": [[2, 4]]},
                                   {"col": 2, "row": 4, "type": "Elite", "children": []}]}}
    obs = encode(game, map_state).observe()
    near_elite = EXTRAS["map_options"].num.index("near_Elite")
    assert obs["map_options_num"][0, near_elite] == 1 and obs["situation_num"][0, near_elite] == 0.5

    obs = encode(game, combat_state()).observe()
    assert obs["situation_ids"][0, 0] == VOCABS["boss"].id_of("VANTOM_BOSS")
    assert obs["piles_ids"][0, 0] == VOCABS["card"].id_of("Bash")


def test_a_hand_selection_shows_the_fight():
    state = dict(combat_state(), state_type="hand_select",
                 hand_select={"prompt": "Choose a card to Discard.", "cards": [{"index": 0, "name": "Strike"}]})
    obs = encode(LiveGame(), state).observe()
    assert obs["enemies_num"][0, 0] == 1 and obs["hand_num"][1, 0] == 1
