# Heroes RL

Should a hero attack an enemy town today or wait a turn for reinforcements? Waiting gives the defender time to recruit, too. The value of that decision may only become clear days later, when the town changes hands. Heroes RL explores how a policy can learn to make those choices by playing *Heroes of Might and Magic III* against itself.

![A Heroes III battle beside terminal windows showing self-play and policy training.](docs/media/heroes-self-play.webp)

## Learning through self-play

A fresh policy starts with randomly initialized weights. Two copies of the same network play Red and Blue in the VCMI engine. Each sees its own side of the map and remembers what it has seen across turns. The policy chooses where to move, when to recruit, what to build and when to attack. VCMI’s BattleAI resolves the tactical battles.

We design the reward and let the policy work out how to earn it. A win earns a positive reward, a loss earns a penalty, and both sides receive a penalty if neither wins within 365 days. Each bot also has a budget of 327,680 decisions per game. A smaller penalty discourages repeatedly opening and closing an unchanged window. Opening a town to recruit is free. The reward leaves the choice of army, route and timing to the policy.

After each batch of games, Proximal Policy Optimization (PPO) uses the rewards to estimate how to adjust the network’s weights. Choices that led to better outcomes than expected tend to become more likely in similar situations. Both sides use the updated policy in the next batch, so a successful opening can eventually face an opponent that knows how to answer it.

## What strategies can emerge?

Hiring a second hero to scout costs gold that could have bought troops for the first. Under fog of war, when is the extra information worth fielding a smaller army? By letting the policy try different answers across many games, we can look for openings, army compositions and attack timings that even experienced players might overlook.

We test a new policy against a frozen earlier version on fresh seeds, playing each seed from both colors. The engine records the actions and changes in town ownership, so we can trace a win back to the turns that set it up. [Research journal](docs/research-log.md) · [Architecture](docs/architecture.md) · [Scenario and action restrictions](docs/temporary-restrictions.md)

## The goal: beat Nullkiller

The project aims for a policy that beats VCMI's own adventure AI, Nullkiller, at Pawn difficulty in a one-against-one game on a Small (36×36) map, with BattleAI fighting every battle. Nullkiller runs with one fix of ours (engine patch 0036): unpatched, it could repeat its end of turn into its next turn, lose that turn and hang the game (journal, 2026-11-29). Nullkiller is a benchmark, never a training opponent: training stays self-play. The one exception was an experiment the user requested on 2026-11-28. Its two arms trained against Nullkiller for 10 updates on maps of their own, one of them also imitating Nullkiller's army assembly, and the benchmark maps stayed unseen. Neither arm beat Nullkiller, and imitation did not beat plain PPO (journal, 2026-11-29). At useful checkpoints, such as the end of each curriculum step, the frozen policy plays Nullkiller without PPO on 24 maps from VCMI's random map generator at its normal settings, which training never sees. It plays each map once from each starting side. We report its wins, its losses, the games cut off at the 365-day or decision limit, and the games in which it took a town from Nullkiller. The policy starts with the same resources as Nullkiller, because the engine counts both seats as AI players. A human at Pawn would start with more. [Benchmark tool](tools/experiments/nullkiller.py)

## Status

No policy trained by self-play beats Nullkiller yet. From 2026-12-03 to 2026-12-05 a campaign of nine training stages continued an earlier run from its update 2096. It tried rewards for the army's size and daily growth, for the economy and for gathering, a value head that trains the shared network, credit and a discount by game day, and a larger learning rate. The 34 policies that completed 12 or 24 updates each played Nullkiller on a fixed plan of 118 fresh generated maps, once from each side. None won more than one of the 236 games, and each lost at least 205. The rewards on the army changed the first two weeks: the best policy had no hero left at day 7 in 5 games, where update 2096 had none in 61, and had at least Nullkiller's army at day 14 in 78 games, against 40. The policies still recruited in at most 150 games and kept attacking neutral stacks twice their strength. One policy measured for it held a sawmill and an ore pit by day 7 in 8 of 233 games, Nullkiller in 223. An update also moved the policy very little: the median KL per update was 0.0007, against a target of 0.02. The campaign was closed on 2026-12-05, before the project moves to another platform. On 2026-12-06 one further stage, run on the user's instruction, made six passes over each batch instead of two: an update still moved the policy little farther (median KL 0.0009), it helped on none of the benchmark's primary measures by its registered rule, and it was closed. The campaign's bonuses, guard rules and update settings are options of `python -m heroes train`; `./train.command` runs with the defaults, which use none of them. [Research journal](docs/research-log.md): the entry of 2026-12-05 on the campaign's close summarizes every stage, the open problems and where the checkpoints are, and the entry of 2026-12-06 on reuse1 gives that stage's result. On 2026-12-12 the user reopened the campaign. Its stage big1 pays each seat for its share of the two armies' total, a zero-sum standing between the seats, and trains in four segments with a registered rule between them. A new guard rule, `--tour`, walks each town's windows for the policy, so that it is asked fewer decisions, most of which change the game. Two stages trained it, with four stack moves a day, beside big1: tour1 on big1's rule-G arms and tourstand1 on its standing arms. At update 2132 none of the eight policies of big1-1, tour1-1 and tourstand1-1 won any of its 236 games against Nullkiller. By the registered rules the standing neither helped nor harmed. The walk made Nullkiller's wins before day 14 rarer but lowered the games at or above parity at day 28, and self-play under it turned passive: its arms decided 1 to 5% of their games, against 22 to 26% without it. All three lines continue to update 2144 (big1-2, tourstand1-2, then tour1-2). A fourth stage, kl1, tests the closing entry's untried remedy for its first open problem: a step size that follows the measured KL (`--kl-band`, `--kl-factor`), on big1's rule-G arms and draws. The journal's entries of 2026-12-12 give each stage's registration and readings.

## Run it

The default training map is 36×36 with four neutral gold mines. The bot can open the artifact panel only when equipment is enabled. These commands inspect the selected checkpoint and collect 100 usable games for one PPO update. The launcher resumes the most recent local checkpoint. An empty default state starts from the published checkpoint 2025.

```sh
./train.command check
./train.command 100
```

For a new checkout, the training guide covers building the patched engine, supplying your own game data, and starting from the published checkpoint or random weights. [Training guide](docs/training.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
