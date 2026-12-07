"""What an actor reports about its runs: the fight a defeat happened in, and
the counters each run's result adds to (sts2/metrics.py)."""
import copy

from sts2.metrics import (CARD_REWARD, SKIP, FightTracker, PlayTracker, ProgressTracker, card_reward_choice,
                          report_episode)
from tests.conftest import load_sts2
from tests.test_sts2_actor import ScriptedHost, actor, chosen, game_over  # noqa: F401 - fixtures
from environment.run_env import play_run
from sts2.env import END_TURN, OPTION_BASE


class RecordingStats:
    """Stands in for StatsReporter: keeps what was added and chosen."""

    def __init__(self):
        self.counters = {}
        self.choices = []

    def choose(self, name, context, chosen, options):
        self.choices.append((name, context, chosen, options))

    def add(self, name, labels=None, value=1.0):
        key = (name, tuple(sorted((labels or {}).items())))
        self.counters[key] = self.counters.get(key, 0.0) + value

    def get(self, name, **labels):
        return self.counters.get((name, tuple(sorted(labels.items()))), 0.0)


def combat_with(*names):
    state = copy.deepcopy(load_sts2("combat_play"))
    template = state["enemies"][0]
    state["enemies"] = [{**template, "name": name, "index": i} for i, name in enumerate(names)]
    return state


def test_a_fight_remembers_every_enemy_that_appeared_in_it():
    fight = FightTracker()
    fight.see(combat_with("Cultist"))
    fight.see(combat_with("Cultist", "Jaw Worm"))  # one joined mid-fight
    assert fight.encounter() == "Cultist + Jaw Worm"
    assert fight.room_type == "Monster"


def test_choosing_cards_mid_fight_doesnt_end_it_but_the_rewards_screen_does():
    fight = FightTracker()
    fight.see(combat_with("Cultist"))
    fight.see(load_sts2("card_select"))
    assert fight.encounter() == "Cultist"
    fight.see(load_sts2("card_reward"))
    assert fight.encounter() is None


def test_the_next_fight_starts_fresh():
    fight = FightTracker()
    fight.see(combat_with("Cultist"))
    fight.see(load_sts2("map_select"))
    fight.see(combat_with("Jaw Worm"))
    assert fight.encounter() == "Jaw Worm"


def test_a_defeat_in_a_fight_names_it(actor, chosen):  # noqa: F811
    combat = combat_with("Shrinker Beetle")
    chosen += [END_TURN]
    result = play_run(actor, ScriptedHost(combat, [game_over()]), "Ironclad", "seed")
    assert (result["killed_by"], result["room_type"]) == ("Shrinker Beetle", "Monster")


def test_a_defeat_outside_a_fight_names_none(actor, chosen):  # noqa: F811
    chosen += [OPTION_BASE]
    result = play_run(actor, ScriptedHost(load_sts2("map_select"), [game_over()]), "Ironclad", "seed")
    assert result["killed_by"] is None and result["room_type"] is None


def test_a_run_adds_to_the_episode_counters():
    stats = RecordingStats()
    report_episode(stats, {"character": "Defect", "outcome": "defeat", "act": 3, "floor": 5, "steps": 900,
                           "reward": 40.5, "killed_by": "Cultist", "room_type": "Elite",
                           "floors_climbed": 40, "boss_acts": [1, 2]})

    assert stats.get("sts_episodes_total", character="Defect", outcome="defeat") == 1
    assert stats.get("sts_episode_floors_climbed_sum", character="Defect") == 40
    assert stats.get("sts_episodes_reached_boss_total", character="Defect", act="1") == 1
    assert stats.get("sts_episodes_reached_boss_total", character="Defect", act="2") == 1
    assert stats.get("sts_episodes_ended_in_act_total", act="3") == 1
    assert stats.get("sts_episode_act_floor_sum", act="3") == 5
    assert stats.get("sts_episode_reward_gain_sum", character="Defect") == 40.5
    assert stats.get("sts_episode_reward_loss_sum", character="Defect") == 0
    assert stats.get("sts_episode_steps_sum", character="Defect") == 900
    assert stats.get("sts_episodes_reached_act_total", character="Defect", act="2") == 1
    assert stats.get("sts_episodes_reached_act_total", character="Defect", act="3") == 1
    assert stats.get("sts_deaths_total", encounter="Cultist", room_type="Elite") == 1


def test_a_negative_reward_goes_to_the_loss_sum_so_no_counter_goes_down():
    stats = RecordingStats()
    report_episode(stats, {"character": "Defect", "outcome": "defeat", "act": 1, "floor": 2, "steps": 30,
                           "reward": -3.5, "killed_by": "Cultist", "room_type": "Monster"})

    assert stats.get("sts_episode_reward_gain_sum", character="Defect") == 0
    assert stats.get("sts_episode_reward_loss_sum", character="Defect") == 3.5
    assert all(value >= 0 for value in stats.counters.values())


def test_a_host_error_counts_as_a_run_but_adds_nothing_to_the_sums():
    stats = RecordingStats()
    report_episode(stats, {"character": "Silent", "outcome": "host_error", "steps": 12, "reward": 3.0})

    assert stats.get("sts_episodes_total", character="Silent", outcome="host_error") == 1
    assert len(stats.counters) == 1


def test_a_victory_isnt_a_death():
    stats = RecordingStats()
    report_episode(stats, {"character": "Regent", "outcome": "victory", "act": 3, "floor": 50,
                           "steps": 1500, "reward": 90.0})

    assert not any(name == "sts_deaths_total" for name, _ in stats.counters)


# Card rewards.

def reward_offer():
    state = copy.deepcopy(load_sts2("card_reward"))
    return state, [c["name"].rstrip("+") for c in state["cards"]]


def test_picking_a_reward_card_is_a_choice_among_the_cards_and_skip():
    state, names = reward_offer()
    picked = state["cards"][1]

    chosen, options = card_reward_choice(state, {"cmd": "action", "action": "select_card_reward",
                                                 "args": {"card_index": picked["index"]}})

    assert chosen == picked["name"].rstrip("+")
    assert options == [*names, SKIP]


def test_skipping_a_reward_chooses_skip():
    state, _ = reward_offer()

    chosen, _ = card_reward_choice(state, {"cmd": "action", "action": "skip_card_reward"})

    assert chosen == SKIP


def test_without_a_skip_button_skip_isnt_an_option():
    state, names = reward_offer()
    state["can_skip"] = False

    _, options = card_reward_choice(state, {"cmd": "action", "action": "select_card_reward",
                                            "args": {"card_index": state["cards"][0]["index"]}})

    assert options == names


def test_other_decisions_arent_card_reward_choices():
    assert card_reward_choice(load_sts2("shop"), {"cmd": "action", "action": "leave_room"}) is None


def test_a_run_records_each_card_reward_it_answers(actor, chosen):  # noqa: F811
    state, names = reward_offer()
    chosen += [OPTION_BASE]  # the first card
    result = play_run(actor, ScriptedHost(state, [game_over()]), "Defect", "seed")
    assert result["card_choices"] == [(names[0], [*names, SKIP])]


def test_a_runs_card_choices_are_reported_under_its_character():
    stats = RecordingStats()
    report_episode(stats, {"character": "Defect", "outcome": "defeat", "act": 1, "floor": 3, "steps": 20,
                           "reward": 1.0, "card_choices": [("Zap", ["Zap", "Dualcast", SKIP])]})

    assert stats.choices == [(CARD_REWARD, "Defect", "Zap", ["Zap", "Dualcast", SKIP])]


# Progress across acts.

def at(act, floor, decision="map_select", room_type=None):
    return {"decision": decision, "context": {"act": act, "floor": floor, "room_type": room_type}}


def test_floors_add_up_across_acts_because_each_act_starts_again_at_1():
    climb = ProgressTracker()
    for state in (at(1, 5), at(1, 17), at(2, 1), at(2, 6)):
        climb.see(state)
    assert climb.floors_climbed() == 23


def test_reaching_a_boss_fight_is_remembered_per_act():
    climb = ProgressTracker()
    climb.see(at(1, 17, "combat_play", "Boss"))
    climb.see(at(2, 3, "combat_play", "Monster"))
    assert climb.bosses == {1}


def test_floors_climbed_fill_a_cumulative_histogram():
    stats = RecordingStats()
    report_episode(stats, {"character": "Silent", "outcome": "defeat", "act": 1, "floor": 3, "steps": 30,
                           "reward": 2.0, "floors_climbed": 3})
    assert stats.get("sts_episode_floors_climbed_bucket", le="2") == 0
    assert stats.get("sts_episode_floors_climbed_bucket", le="3") == 1
    assert stats.get("sts_episode_floors_climbed_bucket", le="60") == 1
    assert stats.get("sts_episode_floors_climbed_bucket", le="+Inf") == 1


# Play habits.

def turn(energy, playable, potions=()):
    return {"decision": "combat_play", "energy": energy, "context": {"room_type": "Boss"},
            "player": {"potions": list(potions)}, "hand": [{"can_play": playable}]}


def test_ending_a_turn_with_energy_and_a_playable_card_counts_as_early():
    play = PlayTracker()
    end = {"action": "end_turn"}
    play.see(turn(2, True), end)  # left a card it could play
    play.see(turn(0, True), end)  # out of energy: nothing wasted
    play.see(turn(2, False), end)  # nothing it could play
    assert (play.turns, play.early) == (3, 1)


def test_potions_used_and_still_held_are_counted():
    play = PlayTracker()
    play.see(turn(3, True, potions=["Fire Potion", "Block Potion"]), {"action": "use_potion", "args": {}})
    play.see(turn(3, True, potions=["Block Potion"]), {"action": "end_turn"})
    assert play.result()["potions_used"] == {"Boss": 1}
    assert play.result()["potions_held"] == 1


def test_campfire_choices_are_named_by_option():
    play = PlayTracker()
    rest = {"decision": "rest_site", "options": [{"index": 0, "option_id": "HEAL"}, {"index": 1, "option_id": "SMITH"}]}
    play.see(rest, {"action": "choose_option", "args": {"option_index": 1}})
    assert play.result()["rest_choices"] == {"SMITH": 1}


def test_play_habits_are_reported_with_the_run():
    stats = RecordingStats()
    report_episode(stats, {"character": "Silent", "outcome": "defeat", "act": 1, "floor": 9, "steps": 300,
                           "reward": 5.0, "play": {"turns": 20, "turns_ended_early": 4, "potions_used": {"Elite": 2},
                                                   "rest_choices": {"HEAL": 1}, "potions_held": 2}})
    assert stats.get("sts_turns_ended_early_total", character="Silent") == 4
    assert stats.get("sts_potions_used_total", character="Silent", room_type="Elite") == 2
    assert stats.get("sts_rest_choices_total", character="Silent", option="HEAL") == 1
    assert stats.get("sts_potions_held_at_death_sum", character="Silent") == 2


def test_decisions_are_counted_by_screen_and_the_last_ones_kept():
    play = PlayTracker()
    for _ in range(PlayTracker.RECENT + 5):
        play.see({"decision": "shop"}, {"action": "buy_card", "args": {"card_index": 1}})
    play.see({"decision": "map_select"}, {"action": "select_map_node"})
    assert play.result()["decisions"] == {"shop": PlayTracker.RECENT + 5, "map_select": 1}
    recent = play.recent()
    assert len(recent) == PlayTracker.RECENT
    assert recent[-1] == "map_select: select_map_node" and recent[0] == "shop: buy_card {'card_index': 1}"
