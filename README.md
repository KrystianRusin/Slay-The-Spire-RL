# Slay the Spire 2 PPO Agent

A reinforcement learning agent that plays *Slay the Spire 2*, a deck-building
roguelike. One policy, trained with Maskable PPO, plays all five characters.

Training is distributed. Many headless copies of the game run in parallel
Docker containers, and a Go coordinator connects them to a single learner.
The headless game runs the game's own logic without rendering, at about 170
decisions/sec per instance. With 24 instances on one 16-core desktop, the
whole system trains at about 420 steps/sec, limited by CPU.

The coordinator keeps each round of experience until the learner has trained
on it and saved a checkpoint, so a learner crash doesn't lose any games. Once
trained, the policy can also play the real, rendered game through a mod, using
the same observation code as training.

The original *Slay the Spire* version is on the
[`legacy/sts-1`](../../tree/legacy/sts-1) branch.

## Architecture

```
  actors (x N, Python)                coordinator (Go)               learner (Python)
 ┌─────────────────────┐  rollouts   ┌──────────────────┐  round    ┌──────────────┐
 │ headless STS2       │────────────>│ rounds: one      │──────────>│ PPO update   │
 │   + current policy  │             │ rollout / actor  │<── ack ───│ checkpoint   │
 │                     │<────────────│ latest weights   │<──────────│ publish      │
 └─────────────────────┘   weights   └──────────────────┘  weights  └──────────────┘
```

| Part | Where | What it does |
|---|---|---|
| Headless game | `docker/sts2/` | [sts2-cli](https://github.com/wuhao21/sts2-cli) (MIT) loads the game's `sts2.dll` with the Godot engine stubbed out and talks JSON over stdin/stdout. Built from your own install; no game files ship in any image. |
| Actors | `run_actor.py`, `environment/` | Play runs with the current weights and submit each rollout to the coordinator. |
| Coordinator | `coordinator/` | Go gRPC server. Holds each round until the learner acks it, and hands out the latest weights. Actors and the learner only ever talk to it. |
| Learner | `run_learner.py`, `model/` | Streams a round, trains, checkpoints, publishes the new weights, then acks the round. |
| Environment | `sts2/` | Observations, the action space, rewards and the network. |
| Live play | `play_live.py` | Drives the real game through the [STS2MCP](https://github.com/Gennadiyev/STS2MCP) mod (MIT). |

## The environment

The observation is a set of fixed-size tables: the player, hand, enemies with
their intents and powers, powers, orbs, potions, relics, deck, and the options
of the current decision. Character-specific mechanics get their own features.

In the network, each id (card, relic, monster...) has a learned embedding
shared everywhere it appears. Ordered groups like the hand, enemies and
options keep their slots, because actions point at slots; sets like the deck
and relics are pooled. Policy and value heads of 256x256 sit on top. The
vocabularies are generated from the game's text tables by
`scripts/generate_sts2_vocab.py`.

Actions are one masked discrete space of 148: play card *h* at target *t*,
use or discard a potion, choose option *k*, end turn, skip or confirm. The
mask comes from the game state, and the game refuses only about 1 action in
3,000.

The reward pays for progress (floors, acts, fights won, enemy HP removed,
enemies killed, a win). HP counts the same both ways, lost or healed. Dying
and each action cost a little.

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

# Or train in a frozen, separate stack that keeps running while you develop
NUM_ACTORS=8 scripts/train.sh start      # also: status, logs, update, stop

# Dashboard (Grafana, starts with the actors): http://localhost:3000
# (the scripts/train.sh stack's is on http://localhost:3001)

# Watch the trained policy play the real game (mod setup in the runbook)
docker compose run --rm live
```

[docs/runbook.md](docs/runbook.md) covers the tests, what healthy logs look
like, fault tests, throughput measurement and the mod setup.
