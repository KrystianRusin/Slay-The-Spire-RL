# Slay the Spire 2 PPO Agent

A reinforcement learning agent that plays *Slay the Spire 2*, a deck-building
roguelike. One policy, trained with Maskable PPO, plays all five characters.

![The Defect beats the final boss, the Queen, then meets the Architect](docs/images/boss-fight.gif)

*The trained policy beating the final boss as the Defect with 11 HP left, then
the game's ending: a winning training run, replayed in the real game (1.6x
speed).*

[Watch the full run on YouTube](https://youtu.be/gD8v65gai9g) (29 minutes, with
sound).

Training is distributed. Many headless copies of the game run in parallel
Docker containers, and a Go coordinator connects them to a single learner.
The headless game runs the game's own logic without rendering. With 20 actors
on one 16-core desktop, the whole system trains at about 320-330 decisions/sec,
limited by the CPU the games use.

The coordinator keeps each round of experience until the learner has trained
on it and saved a checkpoint, so a learner crash doesn't lose any games. Once
trained, the policy can also play the real, rendered game through a mod, using
the same observation code as training.

The original *Slay the Spire* version is on the
[`legacy/sts-1`](../../tree/legacy/sts-1) branch.

## Results

![Share of training runs that beat the first boss, against runs played](docs/images/first-boss.svg)

The current run has played about 1.09 million games (306 million decisions)
since December 6, 2026. Most runs now beat the first boss, so later progress
shows better in how often it gets past the second boss and wins:

| Share of all runs | December 16-17 (12 hours, 15,600 runs) | December 21-22 (24 hours, 67,200 runs) |
|---|---|---|
| Beat the first boss (reached act 2) | 68% | 74% |
| Beat the second boss (reached act 3) | 14% | 20% |
| Won the run | 0.27% | 0.76% |

The comparison starts on December 16 because a bug in the headless game was
fixed that day: it had let some runs skip the second boss, which inflated the
act 3 and win numbers before then. All of these numbers come from before the
reward and shop fixes of December 22 ([below](#matching-the-real-game)).

Beating the first boss varies by character: Defect 90%, Ironclad 78%, Regent
73%, Silent 65%, Necrobinder 63%.

These are training numbers, at ascension 0 with actions sampled from the
policy, not a separate evaluation on fixed seeds. The earlier MLP policies
levelled off at about 25% on the first boss, even at 27M parameters. That isn't
a controlled comparison: rewards and tuning changed too, and this run has
trained for much longer.

## Architecture

```
  actors (x N, Python)                coordinator (Go)               learner (Python, GPU)
 ┌─────────────────────┐  rollouts   ┌──────────────────┐  round    ┌──────────────┐
 │ headless STS2       │────────────>│ rounds: one      │──────────>│ PPO update   │
 │   + current policy  │             │ rollout / actor  │<── ack ───│ checkpoint   │
 │     (local mode)    │<────────────│ latest weights   │<──────────│ publish      │
 └─────────────────────┘   weights   └──────────────────┘  weights  └──────────────┘
     │            ^                           │
     │ game state │ action                    │ weights
     v            │                           │
 ┌─────────────────────┐                      │
 │ inference server    │<─────────────────────┘
 │ (optional, GPU)     │
 └─────────────────────┘
```

| Part | Where | What it does |
|---|---|---|
| Headless game | `docker/sts2/` | [Our fork](https://github.com/KrystianRusin/sts2-cli) of [sts2-cli](https://github.com/wuhao21/sts2-cli) (MIT) loads the game's `sts2.dll` with the Godot engine stubbed out and talks JSON over stdin/stdout. Built from your own install; no game files ship in any image. |
| Actors | `run_actor.py`, `environment/` | Play runs with the current weights and submit each rollout to the coordinator. |
| Coordinator | `coordinator/` | Go gRPC server. Holds each round until the learner acks it, and hands out the latest weights. Actors and the learner never talk to each other directly. |
| Inference server | `run_inference.py`, `rpc/inference.py` | Optional. Runs the policy on the GPU for all actors, batching their decisions. |
| Learner | `run_learner.py`, `model/` | Streams a round, trains, checkpoints, publishes the new weights, then acks the round. |
| Environment | `sts2/` | Observations, the action space, rewards and the network. |
| Replays | `replay_run.py` | Records runs, and plays them back on the headless game or in the real one. |
| Live play | `play_live.py` | Drives the real game through the [STS2MCP](https://github.com/Gennadiyev/STS2MCP) mod (MIT). |

### Where the policy runs

By default each actor runs the policy itself, on the CPU. With
`ACTOR_INFERENCE=server`, actors send each decision to the inference server
instead. Measured with full rounds on a 16-core desktop with an RTX 3070:

| Actors | Local | Inference server | Memory per actor, local / server |
|---|---|---|---|
| 10 | 275 decisions/sec | 221 decisions/sec | 594 / 314 MB |
| 16 | 304 decisions/sec | 298 decisions/sec | 599 / 308 MB |
| 20 | 319 decisions/sec | 332 decisions/sec | 588 / 302 MB |

The server halves actor memory but barely changes throughput: past 16 actors
the games themselves use up the CPU either way.

## The environment

The observation is a set of fixed-size tables: the player, hand, enemies with
their intents and powers, powers, orbs, potions, relics, deck, and the options
of the current decision. Character-specific mechanics get their own features.

The network is a 4.1M-parameter transformer (4 layers, 8 heads, width 256).
Every card, enemy, relic, potion, power and option is a token, built from
learned embeddings of its ids plus its numbers, and every token attends to the
others. Each action is then scored from the tokens it involves: playing a card
at an enemy is scored from that card, that enemy and the overall state. The
same weights score every slot, so what it learns about one hand slot applies
to the rest. The vocabularies are generated from the game's text tables by
`scripts/generate_sts2_vocab.py`.

Actions are one masked discrete space of 148: play card *h* at target *t*,
use or discard a potion, choose option *k*, end turn, skip or confirm. The
mask comes from the game state, and the game refuses only about 1 action in
3,000.

The reward pays for progress (floors, acts, fights won, enemy HP removed,
enemies killed, a win). HP counts the same both ways, lost or healed. Dying
and each action cost a little.

### Matching the real game

The policy only learns the real game if the headless one follows the same
rules, so a run is recorded as its seed plus every decision, and can be played
back in the real game. Before each decision the replay checks the screen, act,
floor, HP and gold, and stops at the first difference. The run in the GIF
played all 614 of its decisions in the real game, through to the win.

Problems found in the headless game, by replays and by watching training, and
fixed in the fork:

| Problem | Effect on training |
|---|---|
| Some events crashed but kept offering their options | 3.3% of runs looped until the step limit, using 40% of the training data |
| Crashes in some boss and elite fights, often as the enemy died | 3.5% of runs timed out, down to 0.05% after the fix |
| Runs could get past the second boss without fighting it | Act 3 and win rates looked better than they were |
| Shop potions had fixed prices, which skipped random rolls | Later shops sold different items than in the real game |
| Stolen cards, second card rewards and card removals weren't given after fights | Decks differed from the real game's |

## Running it

You need Docker and *Slay the Spire 2* on Steam (the Linux build, pinned to
the version in `docker/sts2/game-version.sh`; set Steam to update it only on
launch).

```bash
# One-time: build the headless game from your install.
# Set STS2_GAME_DIR if the game isn't in Flatpak Steam's default library.
mkdir -p run/sts2-host run/sts2-random run/sts2-actors run/sts2-learner run/coordinator/rounds
docker compose run --rm --build sts2-build

# Train (about one actor per two cores; resumes from the latest checkpoint)
NUM_ACTORS=8 docker compose up -d --build learner actor
docker compose logs -f learner

# The same, with decisions batched on the GPU by the inference server
ACTOR_INFERENCE=server NUM_ACTORS=20 docker compose up -d --build inference learner actor

# Or train in a frozen, separate stack that keeps running while you develop
NUM_ACTORS=8 scripts/train.sh start      # also: status, logs, update, stop

# Dashboard (Grafana, starts with the actors): http://localhost:3000
# (the scripts/train.sh stack's is on http://localhost:3001)

# Watch the trained policy play the real game (mod setup in the runbook)
docker compose run --rm live

# Or replay a recorded run in the real game
python3 replay_run.py watch run/train/hall_of_fame/Defect/<file>.json
```

[docs/runbook.md](docs/runbook.md) covers the tests, what healthy logs look
like, fault tests, throughput measurement and the mod setup.
