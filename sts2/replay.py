"""Record a run as the commands that played it, and play a recording back.

The host plays the game's own code from a seed, so a run is the seed plus the
commands sent to it, in order. A recording keeps both, and for every command:

  text    what it did, in words ("play Bash -> Jaw Worm", "pick Inflame")
  ok      whether the host carried it out (False: it refused, with an error)
  at      where the run was afterwards: screen, act, floor, HP, gold
  check   a short hash of the state the host answered with (see summary())

Played back on a fresh host, each command should get the same answer. The
first one that doesn't is where the replay diverged, and replay() says which.

    {"format": 1, "character": "Defect", "seed": "3-0a1b...", "ascension": 0,
     "start": {"at": {...}, "check": "..."},
     "commands": [{"send": {...}, "ok": true, "text": "...", "at": {...}, "check": "..."}, ...],
     ...the run's result: outcome, act, floor, reward, steps, policy_version}
"""
import hashlib
import json

FORMAT = 1


def _name(item):
    return (item or {}).get("name") or (item or {}).get("id") or "?"


def _names(items):
    return [_name(i) for i in items or []]


def summary(state):
    """What a state says about the run, for comparing two plays of it.

    The parts that matter for the game (screen, place, HP, gold, deck, relics,
    potions, hand, enemies, what's on offer), not its wording: descriptions
    can hold random flavour text that isn't part of the game's state.
    """
    player = state.get("player") or {}
    context = state.get("context") or {}
    options = state.get("options") or state.get("cards") or state.get("choices") or []
    return {
        "type": state.get("type"),
        "decision": state.get("decision"),
        "act": context.get("act") or state.get("act"),
        "floor": context.get("floor") or state.get("floor"),
        "victory": state.get("victory"),
        "hp": player.get("hp"), "max_hp": player.get("max_hp"), "gold": player.get("gold"),
        "block": player.get("block"), "energy": state.get("energy"),
        "deck": _names(player.get("deck")), "relics": _names(player.get("relics")),
        "potions": _names(player.get("potions")),
        "hand": _names(state.get("hand")),
        "enemies": [(_name(e), e.get("hp"), e.get("block")) for e in state.get("enemies") or []],
        "options": [o.get("title") or o.get("name") or o.get("type") or o.get("option_id")
                    for o in options if isinstance(o, dict)],
    }


def check(state):
    """A short hash of summary(state): equal for two states the game can't tell apart."""
    text = json.dumps(summary(state), sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def where(state):
    """A few words on where the run is: shown in the log and when a replay diverges."""
    player = state.get("player") or {}
    context = state.get("context") or {}
    return {"decision": state.get("decision") or state.get("type"),
            "act": context.get("act") or state.get("act"), "floor": context.get("floor") or state.get("floor"),
            "hp": player.get("hp"), "gold": player.get("gold")}


def describe(state, command):
    """What command does in state, in words."""
    name = command.get("action") or command.get("cmd")
    args = command.get("args") or {}

    def by_index(items, index):
        return next((i for i in items or [] if i.get("index") == index), None)

    def target():
        enemy = by_index(state.get("enemies"), args.get("target_index"))
        return f" -> {_name(enemy)}" if enemy else ""

    if name == "play_card":
        return f"play {_name(by_index(state.get('hand'), args.get('card_index')))}{target()}"
    if name == "use_potion":
        potion = by_index((state.get("player") or {}).get("potions"), args.get("potion_index"))
        return f"use {_name(potion)}{target()}"
    if name == "discard_potion":
        return f"discard {_name(by_index((state.get('player') or {}).get('potions'), args.get('potion_index')))}"
    if name in ("select_card_reward", "buy_card"):
        return f"{'pick' if name == 'select_card_reward' else 'buy'} " \
               f"{_name(by_index(state.get('cards'), args.get('card_index')))}"
    if name == "select_cards":
        picked = [int(i) for i in str(args.get("indices", "")).split(",") if i != ""]
        return "select " + ", ".join(_name(by_index(state.get("cards"), i)) for i in picked)
    if name == "choose_option":
        option = by_index(state.get("options"), args.get("option_index")) or {}
        return f"choose {option.get('title') or option.get('option_id') or args.get('option_index')}"
    if name == "select_map_node":
        node = next((c for c in state.get("choices") or []
                     if c.get("col") == args.get("col") and c.get("row") == args.get("row")), {})
        return f"go to {node.get('type', '?')} (col {args.get('col')}, row {args.get('row')})"
    if name == "select_bundle":
        bundle = by_index(state.get("bundles"), args.get("bundle_index")) or {}
        return "take bundle " + ", ".join(_names(bundle.get("cards")))
    if name == "buy_relic":
        return f"buy {_name(by_index(state.get('relics'), args.get('relic_index')))}"
    if name == "buy_potion":
        return f"buy {_name(by_index(state.get('potions'), args.get('potion_index')))}"
    return name.replace("_", " ")


class Recorder:
    """Builds a recording while a run is played: start() with the first state,
    sent() after every command the host answered."""

    def __init__(self, character, seed, ascension, first_state):
        self.recording = {"format": FORMAT, "character": character, "seed": seed, "ascension": ascension,
                          "start": {"at": where(first_state), "check": check(first_state)}, "commands": []}

    def sent(self, state, command, reply):
        """state: the state command was chosen in; reply: the host's answer."""
        ok = reply.get("type") != "error"
        entry = {"send": command, "ok": ok, "text": describe(state, command)}
        if ok:
            entry.update(at=where(reply), check=check(reply))
        else:
            entry["error"] = str(reply.get("message", ""))[:200]
        self.recording["commands"].append(entry)

    def finish(self, result):
        """The recording, with the run's result (outcome, act, floor, reward...) added."""
        keep = ("outcome", "act", "floor", "reward", "steps", "policy_version", "floors_climbed")
        return {**self.recording, **{k: result[k] for k in keep if k in result}}


class Divergence(Exception):
    """A replayed command got a different answer than in the recording."""

    def __init__(self, step, entry, reply):
        self.step, self.entry, self.reply = step, entry, reply
        expected = entry.get("at") if entry.get("ok", True) else f"refused ({entry.get('error')})"
        got = where(reply) if reply.get("type") != "error" else f"refused ({reply.get('message')})"
        super().__init__(f"step {step} ({entry.get('text')}): expected {expected}, got {got}")


def replay(recording, host, on_step=None):
    """Play recording on a fresh host. Raises Divergence at the first different answer.

    on_step(step, entry, reply), if given, is called after each command (step
    0 is the run's start, entry None). Returns the last reply.
    """
    reply = host.start_run(recording["character"], recording["seed"], recording.get("ascension", 0))
    start = recording["start"]
    if check(reply) != start["check"]:
        raise Divergence(0, {"text": "start the run", **start}, reply)
    if on_step:
        on_step(0, None, reply)
    for step, entry in enumerate(recording["commands"], 1):
        reply = host.send(entry["send"])
        ok = reply.get("type") != "error"
        if ok != entry["ok"] or (ok and check(reply) != entry["check"]):
            raise Divergence(step, entry, reply)
        if on_step:
            on_step(step, entry, reply)
    return reply
