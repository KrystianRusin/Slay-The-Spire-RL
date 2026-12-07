"""What an actor reports about its runs, for the training dashboard.

The coordinator only passes numbers on to Prometheus, so everything about the
game (characters, acts, which fight ended a run) is decided here. Metric names
start with sts_; each run's result adds to these counters:

  sts_episodes_total{character, outcome}         runs finished: victory, defeat, cut_off, host_error
  sts_episode_floors_climbed_sum{character}      floors climbed over the whole run, summed (divide by
                                                 runs for the mean). The game numbers floors from 1 again
                                                 in each act, so this adds up every act's floors.
  sts_episode_floors_climbed_bucket{le}          runs that climbed at most le floors (a Prometheus
                                                 histogram: percentiles, and a heatmap of where runs end)
  sts_episodes_reached_boss_total{character, act} runs that got to the boss fight of that act
  sts_episodes_ended_in_act_total{act}           runs that ended in that act, and
  sts_episode_act_floor_sum{act}                 the floor within it they ended on, summed
  sts_episode_reward_gain_sum{character}         rewards of runs that ended above 0, summed
  sts_episode_reward_loss_sum{character}         minus the rewards of runs that ended below 0, summed
  sts_episode_steps_sum{character}               decisions, summed
  sts_episodes_reached_act_total{character, act} runs that got to at least act 2, 3...
  sts_deaths_total{encounter, room_type}         defeats, by the fight they happened in

How it plays (PlayTracker), also per run:

  sts_turns_ended_total{character}               turns it ended, and of those
  sts_turns_ended_early_total{character}         the ones ended with energy left and a card it could play
  sts_potions_used_total{character, room_type}   potions drunk or thrown, by the room they were used in
  sts_potions_held_at_death_sum{character}       potions still in hand when it died, summed over defeats
  sts_rest_choices_total{character, option}      campfire choices: HEAL, SMITH (upgrade)...

Each card reward is also reported as a choice (the card picked, or Skip, from
those offered), ranked per character by the coordinator: sts_card_reward_score,
_offered and _picked{context=character, item=card}.

The sums leave out host_error runs (they didn't really end), so divide them by
the other outcomes' runs. A run's reward can be negative, but a Prometheus
counter can only go up, so it is split in two: mean reward = (gain - loss) / runs.
"""

import collections

from sts2.env import _card_name, progress

CARD_REWARD = "sts_card_reward"  # the ranking's name
SKIP = "Skip"  # skipping a card reward, ranked like a card

# Histogram buckets for floors climbed: one per floor, past act 3's end.
FLOOR_BUCKETS = range(1, 61)

# Mid-fight decisions that aren't a combat_play payload: choosing cards for an
# effect (exhaust, discard...). They don't end the fight.
MID_FIGHT_DECISIONS = {"card_select"}


class FightTracker:
    """Remembers the enemies of the fight in progress, so a defeat can name it.

    The game-over payload says nothing about the fight, so see() is shown every
    payload before it, and remembers each enemy that appeared since the fight began.
    """

    def __init__(self):
        self.enemies = set()
        self.room_type = None
        self.in_fight = False

    def see(self, state):
        decision = state.get("decision")
        if decision == "combat_play":
            if not self.in_fight:
                self.enemies = set()
                self.in_fight = True
            self.enemies.update(e["name"] for e in state.get("enemies") or [] if e.get("name"))
            self.room_type = (state.get("context") or {}).get("room_type")
        elif decision not in MID_FIGHT_DECISIONS:
            self.in_fight = False

    def encounter(self):
        """The fight in progress, e.g. "Cultist + Jaw Worm", or None outside a fight."""
        if not self.in_fight or not self.enemies:
            return None
        return " + ".join(sorted(self.enemies))


class ProgressTracker:
    """Follows a run through its acts: how many floors it climbed in all, and
    which acts' boss fights it reached. Shown every payload, the last included.
    """

    def __init__(self):
        self.last_floor = {}  # act -> the highest floor seen in it
        self.bosses = set()  # acts whose boss fight it reached

    def see(self, state):
        act, floor = progress(state)
        if act:
            self.last_floor[act] = max(self.last_floor.get(act, 0), floor)
        if state.get("decision") == "combat_play" and (state.get("context") or {}).get("room_type") == "Boss":
            self.bosses.add(act)

    def floors_climbed(self):
        return sum(self.last_floor.values())


class PlayTracker:
    """Counts habits worth watching, from each command it sent and the payload it answered."""

    RECENT = 30  # decisions kept, to show where a cut-off run was stuck

    def __init__(self):
        self.turns = 0
        self.decisions = {}  # screen type -> decisions made on it
        self.last = collections.deque(maxlen=self.RECENT)
        self.early = 0  # turns ended with energy left and a playable card
        self.potions = {}  # room type -> potions used there
        self.rest = {}  # campfire option -> times chosen
        self.potions_held = 0  # in the last payload that listed them

    def see(self, state, command):
        """state: the payload command answered; call once the game accepts it."""
        decision = state.get("decision") or "unknown"
        self.decisions[decision] = self.decisions.get(decision, 0) + 1
        args = (command or {}).get("args")
        self.last.append(f"{decision}: {(command or {}).get('action')}" + (f" {args}" if args else ""))
        player = state.get("player") or {}
        if "potions" in player:
            self.potions_held = len(player.get("potions") or [])
        action = (command or {}).get("action")
        if action == "end_turn":
            self.turns += 1
            playable = any(c.get("can_play") for c in state.get("hand") or [])
            if playable and (state.get("energy") or 0) > 0:
                self.early += 1
        elif action == "use_potion":
            room = (state.get("context") or {}).get("room_type") or "unknown"
            self.potions[room] = self.potions.get(room, 0) + 1
        elif action == "choose_option" and state.get("decision") == "rest_site":
            index = (command.get("args") or {}).get("option_index")
            option = next((o.get("option_id") for o in state.get("options") or [] if o.get("index") == index), None)
            if option:
                self.rest[option] = self.rest.get(option, 0) + 1

    def result(self):
        return {"turns": self.turns, "turns_ended_early": self.early, "potions_used": dict(self.potions),
                "rest_choices": dict(self.rest), "potions_held": self.potions_held,
                "decisions": dict(self.decisions)}

    def recent(self):
        """The last RECENT decisions, oldest first, as "screen: action {args}"."""
        return list(self.last)


def card_reward_choice(state, command):
    """(chosen, options) if command answers a card reward in state, else None.

    Skip is an option when the reward can be skipped, and is what's chosen when it is.
    """
    if state.get("decision") != "card_reward" or not command:
        return None
    cards = state.get("cards") or []
    options = [_card_name(c) for c in cards]
    if state.get("can_skip", True):
        options.append(SKIP)
    if command.get("action") == "skip_card_reward":
        chosen = SKIP
    elif command.get("action") == "select_card_reward":
        index = (command.get("args") or {}).get("card_index")
        chosen = next((_card_name(c) for c in cards if c.get("index") == index), None)
    else:
        return None
    # The same card offered twice (it happens) is one option.
    options = list(dict.fromkeys(options))
    return (chosen, options) if chosen in options else None


def report_episode(stats, result):
    """Add one run's result (play_run's dict, plus "killed_by"/"room_type" for a defeat) to stats."""
    character, outcome = result["character"], result["outcome"]
    for chosen, options in result.get("card_choices") or []:
        stats.choose(CARD_REWARD, character, chosen, options)
    who = {"character": character}
    stats.add("sts_episodes_total", {"character": character, "outcome": outcome})
    if outcome == "host_error":
        return
    climbed = result.get("floors_climbed") or 0
    stats.add("sts_episode_floors_climbed_sum", who, climbed)
    for bucket in [*(str(b) for b in FLOOR_BUCKETS if climbed <= b), "+Inf"]:
        stats.add("sts_episode_floors_climbed_bucket", {"le": bucket})
    for act in result.get("boss_acts") or []:
        stats.add("sts_episodes_reached_boss_total", {"character": character, "act": str(act)})
    if result.get("act"):
        stats.add("sts_episodes_ended_in_act_total", {"act": str(result["act"])})
        stats.add("sts_episode_act_floor_sum", {"act": str(result["act"])}, result.get("floor") or 0)
    reward = result.get("reward") or 0.0
    stats.add("sts_episode_reward_gain_sum", who, max(reward, 0.0))
    stats.add("sts_episode_reward_loss_sum", who, max(-reward, 0.0))
    stats.add("sts_episode_steps_sum", who, result.get("steps") or 0)
    for act in range(2, (result.get("act") or 1) + 1):
        stats.add("sts_episodes_reached_act_total", {"character": character, "act": str(act)})
    play = result.get("play") or {}
    stats.add("sts_turns_ended_total", who, play.get("turns", 0))
    stats.add("sts_turns_ended_early_total", who, play.get("turns_ended_early", 0))
    for room, used in (play.get("potions_used") or {}).items():
        stats.add("sts_potions_used_total", {"character": character, "room_type": room}, used)
    for option, chosen in (play.get("rest_choices") or {}).items():
        stats.add("sts_rest_choices_total", {"character": character, "option": option}, chosen)
    if outcome == "defeat":
        stats.add("sts_potions_held_at_death_sum", who, play.get("potions_held", 0))
        stats.add("sts_deaths_total", {"encounter": result.get("killed_by") or "outside a fight",
                                       "room_type": result.get("room_type") or "unknown"})
