# Heroes RL

## Current work on VCMI with the Horn of the Abyss port

On 16 December 2026 the user selected headless VCMI with the
[community HotA port](https://github.com/vcmi-mods/horn-of-the-abyss).
Development of a standalone simulation engine has stopped. The original HotA
client is reserved for a future transfer study. The research interface keeps
player observations, actions and compact replay data independent of the UI.

The current goal is 1,000 completed Nullkiller2 games per hour on one
Apple M4 Max. Both players use King difficulty on full random L maps with
underground and water. Preserve both players' decisions and what each
could see before acting. Verify that these examples can be recovered
from the records for later training.

Measurements and optimization of the old neural policies are paused.
Training requires separate authorization. Only after a new policy has
learned from these Nullkiller2 games will we measure it against itself
at a target of 5,000 completed games per hour. Neither rate is verified.
See the [current milestones](docs/hota-roadmap.md). The older small-map
campaign and the training commands below remain inactive.

## Earlier VCMI experiments

Should a hero attack an enemy town today or wait a turn for reinforcements? Waiting gives the defender time to recruit, too. The value of that decision may only become clear days later, when the town changes hands. Heroes RL explores how a policy can learn to make those choices by playing *Heroes of Might and Magic III* against itself.

![A Heroes III battle beside terminal windows showing self-play and policy training.](docs/media/heroes-self-play.webp)

## Learning through self-play

A fresh policy starts with randomly initialized weights. Two copies of the same network play Red and Blue in the VCMI engine. Each sees its own side of the map and remembers what it has seen across turns. The policy chooses where to move, when to recruit, what to build and when to attack. VCMI’s BattleAI resolves the tactical battles.

We design the reward and let the policy work out how to earn it. A win earns a positive reward, a loss earns a penalty, and both sides receive a penalty if neither wins within 365 days. Each bot also has a budget of 327,680 decisions per game. The policy pays a small cost each time it chooses to open a window, including a town or hero screen. Closing is free. Repeated empty visits to the same window carry an extra penalty. The reward leaves the choice of army, route and timing to the policy.

After each batch of games, Proximal Policy Optimization (PPO) uses the rewards to estimate how to adjust the network’s weights. Choices that led to better outcomes than expected tend to become more likely in similar situations. Both sides use the updated policy in the next batch, so a successful opening can eventually face an opponent that knows how to answer it.

## What strategies can emerge?

Hiring a second hero to scout costs gold that could have bought troops for the first. Under fog of war, when is the extra information worth fielding a smaller army? By letting the policy try different answers across many games, we can look for openings, army compositions and attack timings that even experienced players might overlook.

We test a new policy against a frozen earlier version on fresh seeds, playing each seed from both colors. The engine records the actions and changes in town ownership, so we can trace a win back to the turns that set it up. [Research journal](docs/research-log.md) · [Architecture](docs/architecture.md) · [Scenario and action restrictions](docs/temporary-restrictions.md)

## Running the earlier VCMI experiment

The default training map is 36×36 with four neutral gold mines. The bot can open the artifact panel only when equipment is enabled. These commands inspect the selected checkpoint and collect 100 usable games for one PPO update. The launcher resumes the most recent local checkpoint. An empty default state starts from the published checkpoint 2025.

```sh
./train.command check
./train.command 100
```

For a new checkout, the training guide covers building the patched engine, supplying your own game data, and starting from the published checkpoint or random weights. [Training guide](docs/training.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
