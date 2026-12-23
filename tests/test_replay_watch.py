"""Playing a recording in the real game (replay_run.py watch): recorded commands
are found again by name in the game's numbering, and the replay stops where the
game stops matching the recording."""
import copy
import json
from types import SimpleNamespace

import pytest

import replay_run
from sts2.live import LiveGame
from sts2.replay import Unresolved, refs, resolve, where
from tests.test_sts2_live import combat_state


def payload(mod_state):
    return LiveGame(log=lambda message: None).to_payload(mod_state)


def two_worms():
    s = combat_state()
    worm = s["battle"]["enemies"][0]
    s["battle"]["enemies"] = [dict(worm, entity_id="JAW_WORM_0"), dict(worm, entity_id="JAW_WORM_1", hp=12)]
    return s


def swapped_hand(s):
    s = copy.deepcopy(s)
    hand = s["player"]["hand"]
    hand[0], hand[1] = dict(hand[1], index=0), dict(hand[0], index=1)
    return s


def test_refs_name_the_card_and_which_enemy_of_that_name():
    state = payload(two_worms())
    command = {"action": "play_card", "args": {"card_index": 0, "target_index": 1}}
    assert refs(state, command) == {"card": "Strike", "target": ["Jaw Worm", 1]}


def test_a_command_is_renumbered_when_the_hand_is_in_another_order():
    recorded = payload(two_worms())
    command = {"action": "play_card", "args": {"card_index": 0, "target_index": 1}}
    names = refs(recorded, command)
    assert resolve(command, names, recorded) == command
    assert resolve(command, names, payload(swapped_hand(two_worms())))["args"] == {"card_index": 1, "target_index": 1}


def test_an_upgraded_card_is_found_by_its_name_without_the_plus():
    recorded = {"cards": [{"index": 0, "name": "Dash"}, {"index": 1, "name": "Echoing Slash"}]}
    command = {"action": "select_card_reward", "args": {"card_index": 1}}
    names = refs(recorded, command)
    now = {"cards": [{"index": 0, "name": "Echoing Slash+"}, {"index": 1, "name": "Dash+"}]}
    assert resolve(command, names, now)["args"]["card_index"] == 0


def test_a_command_naming_something_missing_cant_be_resolved():
    command = {"action": "play_card", "args": {"card_index": 0}}
    with pytest.raises(Unresolved):
        resolve(command, {"card": "Bash", "target": None}, payload(combat_state()))


def test_a_multi_card_selection_doesnt_pick_the_same_card_twice():
    state = {"cards": [{"index": 0, "name": "Strike"}, {"index": 1, "name": "Defend"}, {"index": 2, "name": "Strike"}]}
    command = {"action": "select_cards", "args": {"indices": "0,2"}}
    names = refs(state, command)
    moved = {"cards": [{"index": 0, "name": "Defend"}, {"index": 1, "name": "Strike"}, {"index": 2, "name": "Strike"}]}
    assert resolve(command, names, moved)["args"]["indices"] == "1,2"


def test_an_unfilled_option_title_matches_the_one_option_that_fits():
    command = {"cmd": "action", "action": "choose_option", "args": {"option_index": 1}}
    names = {"option": "Accept the {Relic}"}
    options = [{"index": 0, "title": "Confront with Truth"}, {"index": 2, "title": "Accept the Forgotten Soul"}]
    assert resolve(command, names, {"options": options})["args"] == {"option_index": 2}
    with pytest.raises(Unresolved):
        resolve(command, names, {"options": options[:1]})
    with pytest.raises(Unresolved):   # two fit: don't guess
        resolve(command, names, {"options": options + [{"index": 3, "title": "Accept the Anchor"}]})


def test_an_event_option_is_found_by_its_title():
    recorded = {"options": [{"index": 0, "title": "Leave"}, {"index": 1, "title": "Fight"}]}
    command = {"action": "choose_option", "args": {"option_index": 1}}
    names = refs(recorded, command)
    now = {"options": [{"index": 0, "title": "Fight"}, {"index": 1, "title": "Leave"}]}
    assert resolve(command, names, now)["args"]["option_index"] == 0


class FakeGame(LiveGame):
    """Shows the given mod states in turn, moving on after each action."""
    screens = []

    def __init__(self, *args, **kwargs):
        super().__init__(log=lambda message: None, delay=0)
        self.screens, self.sent = list(FakeGame.screens), []

    def state(self):
        return self.screens[0]

    def post(self, body):
        self.sent.append(body)
        if body["action"] in ("play_card", "end_turn") and len(self.screens) > 1:
            self.screens.pop(0)
        return {"status": "ok"}


def watch(monkeypatch, tmp_path, screens, recording, keep_going=False, resume=False):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    (tmp_path / "r.json").write_text(json.dumps(recording))
    FakeGame.screens = screens
    games = []
    monkeypatch.setattr(replay_run, "LiveGame", lambda *a, **k: games.append(FakeGame()) or games[-1])
    args = SimpleNamespace(recording=str(tmp_path / "r.json"), url="", delay=0, patience=1, keep_going=keep_going, resume=resume,
                           old_host=False)
    replay_run.watch(args)
    return games[0].sent


def recording_of(first, commands):
    """A recording that starts on mod state first and sends commands, all accepted."""
    at = where(payload(first))
    entries = [{"send": c, "ok": ok, "text": c["action"], "refs": refs(payload(first), c), "at": at}
               for c, ok in commands]
    return {"character": "Ironclad", "seed": "S", "ascension": 0, "start": {"at": at}, "commands": entries}


def test_watch_plays_the_recorded_card_wherever_it_is_in_the_hand(monkeypatch, tmp_path):
    play = {"action": "play_card", "args": {"card_index": 0, "target_index": 1}}
    recording = recording_of(two_worms(), [(play, True)])
    after = copy.deepcopy(two_worms())
    after["player"]["hp"] = 60
    sent = watch(monkeypatch, tmp_path, [swapped_hand(two_worms()), after], recording)
    assert sent == [{"action": "play_card", "card_index": 1, "target": "JAW_WORM_1"}]


def test_watch_retries_an_action_the_game_isnt_ready_for(monkeypatch, tmp_path):
    end = {"action": "end_turn", "args": {}}
    recording = recording_of(combat_state(), [(end, True)])
    after = copy.deepcopy(combat_state())
    after["battle"]["round"] = 2
    replies = [{"status": "error", "error": "Event room is not open"}]
    post = FakeGame.post
    monkeypatch.setattr(FakeGame, "post", lambda self, body: replies.pop() if replies else post(self, body))
    assert watch(monkeypatch, tmp_path, [combat_state(), after], recording) == [{"action": "end_turn"}]


def test_watch_waits_for_the_recorded_option_to_appear(monkeypatch, tmp_path):
    pick = {"action": "play_card", "args": {"card_index": 0, "target_index": 0}}
    recording = recording_of(combat_state(), [(pick, True)])
    loading = copy.deepcopy(combat_state())
    loading["player"]["hand"] = []
    after = copy.deepcopy(combat_state())
    after["player"]["hp"] = 60
    screens = [loading, combat_state(), after]
    monkeypatch.setattr(FakeGame, "state", lambda self: screens.pop(0) if len(screens) > 2 else screens[0])
    assert watch(monkeypatch, tmp_path, [combat_state(), after], recording)[0]["card_index"] == 0


def test_watch_skips_commands_the_host_refused(monkeypatch, tmp_path):
    refused = {"action": "play_card", "args": {"card_index": 1}}
    end = {"action": "end_turn", "args": {}}
    recording = recording_of(combat_state(), [(refused, False), (end, True)])
    after = copy.deepcopy(combat_state())
    after["battle"]["round"] = 2
    assert watch(monkeypatch, tmp_path, [combat_state(), after], recording) == [{"action": "end_turn"}]


def test_watch_stops_when_the_game_isnt_where_the_recording_was(monkeypatch, tmp_path):
    end = {"action": "end_turn", "args": {}}
    recording = recording_of(combat_state(), [(end, True)])
    hurt = copy.deepcopy(combat_state())
    hurt["player"]["hp"] = 50
    with pytest.raises(SystemExit, match="hp 70 in the recording, 50 in the game"):
        watch(monkeypatch, tmp_path, [hurt], recording)


def test_watch_starts_the_run_on_the_recorded_seed(monkeypatch, tmp_path):
    screen = {"state_type": "menu", "menu_screen": "character_select",
              "options": [{"name": "IRONCLAD", "enabled": True}, {"name": "back", "enabled": True}]}
    game = LiveGame(log=lambda message: None)
    game.seed, clicked = "h4-b", []
    game.post = lambda body: clicked.append(body) or {"status": "ok"}
    game.handle_automatically(screen, "Ironclad")
    game.handle_automatically(screen, "Ironclad")
    assert clicked[-1] == {"action": "menu_select", "option": "embark", "seed": "h4-b"}


def test_a_game_that_refuses_the_seed_stops_the_replay():
    screen = {"state_type": "menu", "menu_screen": "character_select",
              "options": [{"name": "IRONCLAD", "enabled": True}]}
    game = LiveGame(log=lambda message: None)
    game.seed = "h4-b"
    game.post = lambda body: {"status": "ok"}
    game.handle_automatically(screen, "Ironclad")
    game.post = lambda body: {"status": "error", "error": "Seed should not be changed in standard mode!"}
    with pytest.raises(RuntimeError, match="seed h4-b"):
        game.handle_automatically(screen, "Ironclad")


def test_a_second_embark_while_the_run_loads_isnt_a_refused_seed():
    screen = {"state_type": "menu", "menu_screen": "character_select",
              "options": [{"name": "IRONCLAD", "enabled": True}]}
    game = LiveGame(log=lambda message: None)
    game.seed = "h4-b"
    game.post = lambda body: {"status": "ok"}
    game.handle_automatically(screen, "Ironclad")
    game.post = lambda body: {"status": "error", "error": "Embark button not available — select a character first"}
    game.handle_automatically(screen, "Ironclad")


def test_a_won_replay_goes_on_to_the_final_screen_and_stops_there(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    def scene(*titles):
        return {"state_type": "event", "event": {"options": [{"index": i, "title": t} for i, t in enumerate(titles)]}}

    class Ending:
        screens = [{"state_type": "rewards", "rewards": {"can_proceed": True}}, scene("Answer"), scene("Proceed"),
                   {"state_type": "game_over"}]
        sent = []

        def state(self):
            return self.screens[len(self.sent)]

        def post(self, body):
            self.sent.append(body)

    game = Ending()
    assert replay_run.finish(game)
    assert [body["action"] for body in game.sent] == ["proceed", "choose_event_option", "choose_event_option"]


def test_the_ending_never_picks_between_options(monkeypatch):
    clock = iter(range(1000))
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    sent = []
    options = [{"index": 0, "title": "A"}, {"index": 1, "title": "B"}]
    game = SimpleNamespace(state=lambda: {"state_type": "event", "event": {"options": options}}, post=sent.append)
    assert not replay_run.finish(game)
    assert sent == []
