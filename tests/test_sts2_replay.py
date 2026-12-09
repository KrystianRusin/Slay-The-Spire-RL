"""Recording a run as its commands, and replaying it (sts2/replay.py): a replay
that gets the same answers passes, and the first different answer is named."""
import copy

import pytest

from environment.run_env import play_run
from sts2.env import END_TURN, PLAY_BASE, TARGETS
from sts2.replay import Divergence, check, describe, replay
from tests.conftest import load_sts2
from tests.test_sts2_actor import ScriptedHost, actor, chosen, game_over  # noqa: F401 - fixtures

REFUSED = {"type": "error", "message": "not now"}


def recorded_run(actor, chosen):  # noqa: F811
    """A short scripted run: Strike at the beetle (refused), end turn, then a defeat."""
    combat = load_sts2("combat_play")
    chosen += [PLAY_BASE + 0 * TARGETS + 1, END_TURN]  # hand slot 0 (Strike), enemy 1
    replies = [REFUSED, game_over()]
    result = play_run(actor, ScriptedHost(combat, copy.deepcopy(replies)), "Ironclad", "the-seed")
    return result["recording"], combat, replies


def test_a_recording_holds_every_command_sent_and_the_run(actor, chosen):  # noqa: F811
    recording, _, _ = recorded_run(actor, chosen)
    assert (recording["character"], recording["seed"], recording["outcome"]) == ("Ironclad", "the-seed", "defeat")
    commands = recording["commands"]
    assert [c["send"]["action"] for c in commands] == ["play_card", "end_turn"]
    assert [c["ok"] for c in commands] == [False, True]  # the refused one is kept: the host saw it
    assert commands[0]["error"] == "not now"
    assert commands[0]["text"] == "play Strike -> Shrinker Beetle"
    assert commands[1]["at"]["decision"] == "game_over"
    assert commands[1]["text"] == "end turn"


def test_a_replay_with_the_same_answers_passes(actor, chosen):  # noqa: F811
    recording, combat, replies = recorded_run(actor, chosen)
    host = ScriptedHost(combat, replies)
    seen = []
    replay(recording, host, on_step=lambda step, entry, reply: seen.append(step))
    assert seen == [0, 1, 2]
    assert host.sent == [c["send"] for c in recording["commands"]]


def test_a_replay_stops_at_the_first_different_answer(actor, chosen):  # noqa: F811
    recording, combat, replies = recorded_run(actor, chosen)
    different = copy.deepcopy(replies)
    different[1]["player"]["hp"] = 1
    with pytest.raises(Divergence) as diverged:
        replay(recording, ScriptedHost(combat, different))
    assert diverged.value.step == 2
    assert "end turn" in str(diverged.value)


def test_a_replay_that_starts_differently_stops_at_once(actor, chosen):  # noqa: F811
    recording, combat, replies = recorded_run(actor, chosen)
    other_start = copy.deepcopy(combat)
    other_start["player"]["gold"] = 999
    with pytest.raises(Divergence) as diverged:
        replay(recording, ScriptedHost(other_start, replies))
    assert diverged.value.step == 0


def test_wording_isnt_compared_only_the_game_state():
    state = load_sts2("event_choice")
    reworded = copy.deepcopy(state)
    reworded["description"] = "Entrant number 512 steps forward."
    assert check(reworded) == check(state)
    reworded["player"]["hp"] -= 1
    assert check(reworded) != check(state)


def test_commands_are_described_in_words():
    combat = load_sts2("combat_play")
    card, enemy = combat["hand"][0], combat["enemies"][0]
    command = {"cmd": "action", "action": "play_card",
               "args": {"card_index": card["index"], "target_index": enemy["index"]}}
    assert describe(combat, command) == f"play {card['name']} -> {enemy['name']}"
    select = load_sts2("card_select")
    cards = select["cards"][:2]
    command = {"cmd": "action", "action": "select_cards",
               "args": {"indices": ",".join(str(c["index"]) for c in cards)}}
    assert describe(select, command) == "select " + ", ".join(c["name"] for c in cards)

