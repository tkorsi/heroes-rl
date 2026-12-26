# Heroes RL on VCMI with the Horn of the Abyss port

**Decision, 16 December 2026 at 15:23 Kyiv** — Use headless VCMI with the
[community port](https://github.com/vcmi-mods/horn-of-the-abyss) as the
research environment. The standalone C++ engine, the Wine controller and
the earlier small-map 10× queue are parked. No screen capture, rendering or
input emulation during research games. Keep compact records for a future
viewer. A client for the original HotA remains a later transfer project.

**Priority change, 16 December 2026 at 18:42 Kyiv** — Focus only on
Nullkiller2 throughput and two-sided demonstrations. Measurements and
optimization of the old SGa and SGb policies have stopped. Keep their
partial records. Training is pending separate user authorization.

**02:33 Kyiv checkpoint, Dec 17** — Serial AI yielded 31 and 31 games
against 32 and 29 by default, below the 65-game adoption threshold.
Strict AI-free replay passed for 115 of 123 recordings across 103 distinct
maps. Full action coverage and the speed target remain open.

**26 December 2026** — The user prioritized 100 completed games in a cold
hour on the original template mix as a first step. The 1,000 goal remains
longer term. The 0052 replay check passed ten repeats on five maps.
Conservative adventure coverage was 366,730/375,115 on those maps and
554,331/582,126 on five fresh maps. This is not training admission.

## Targets on one Apple M4 Max

| Run | Valid finished games in one hour | Average interval across all workers |
| --- | ---: | ---: |
| A · Active · Nullkiller2 vs Nullkiller2 at King | 1,000 | 3.60 s |
| B · Deferred · Self-play by a policy trained on A demonstrations | 5,000 | 0.72 s |

Measure A independently. Revisit B only after the new policy has been
trained on the collected games. The interval between completions across
workers can be much shorter than the duration of an individual game.

## Research interface

VCMI owns the complete state and applies the rules. Keep the following
operations as an interface over the existing engine. Each neural policy
receives only the facts its player may know. Record the teacher's choices
with the corresponding player-visible state and mark any missing labels.

| Operation | Contract |
| --- | --- |
| `reset(seed, config)` | Create independent state with identified rules, map and random streams. |
| `observe(state, side)` | Return a structured player view with fog of war and remembered information. |
| `legal_actions(state, side)` | Enumerate available choices without revealing hidden objects or opponents. |
| `apply(state, action)` | Check the acting side and the action. Apply a valid action exactly once. Reject invalid actions without changing state or advancing the random stream. |
| `result(state)` | Distinguish an ongoing match, a natural outcome, an administrative cutoff and a failure. |
| `state_hash(state)` | Compare the same logical state across runs using a stable representation. Keep this check private to the simulator. |

Use compact C-compatible structures and direct function calls. Keep encoding,
file I/O and any future visualization outside individual decision calls where
possible. Include the cost of writing required records in throughput.

## Milestones

| Step | Work | Evidence required to advance |
| --- | --- | --- |
| 1 | Load the port in VCMI | Pin engine, patches, dependencies and mod versions. Verify the enabled modules in each worker profile and identify port-specific content in the running engine. Record any differences from original HotA. |
| 2 | Validate full L support | Confirm 108×108 on each level. Check distinct surface and underground tiles with the same x and y, transitions between levels, fog of war, water, spells, artifacts, factions and map options. Verify that early experiment restrictions are inactive. |
| 3 | Complete A on a fresh map | Verify Nullkiller2 controls all eight players at King (difficulty 4 in this checkout). Record effective difficulty, visibility, resource bonuses, tactical controller, map identity, days, battle count, outcome and elapsed time. |
| 4 | Verify demonstrations | Save the initial state or reproducible configuration, seeds, versions, ordered actions, controller, outcome and hashes. Replay without the AIs. Pair each decision with its player's view immediately before acting, recorded directly or reconstructed deterministically. Check fog and legal choices. Quantify usable and missing labels by player, with BattleAI and other delegated actions separate. |
| 5 | Profile and optimize A | Separate generation, initialization, Nullkiller2 decisions, transitions, battles and recording. Compare performance on matched workloads while preserving AI strength and full game rules. |
| 6 | Verify A | Repeat one-hour measurements on fresh maps with recording enabled. Verify results and report demonstration coverage separately. Report readiness to the user and wait for training authorization. |
| 7 | Learn from the recorded games, deferred | Only after explicit authorization, train a new policy on validated decisions. The first candidate subset is each game's sole winner. Record the dataset, training run and checkpoint identity. Reserve unseen maps for evaluation. |
| 8 | Measure B, deferred | Only after step 7, verify the new checkpoint controls both sides with real inference. Check visibility, legal actions, battle ownership and a full replay before repeated hour-long measurements. Report BattleAI and other delegated actions separately. |

## Active workload and evaluation split (26 December 2026)

**First milestone reached.** One cold hour on the M4 Max with the mobile
plan and 16 workers produced 180 natural finishes on 180 fresh layouts.
Of 201 starts, five reached the individual 20-minute limit and 16 were
still running at the cutoff. Time includes generation and recording.
The hundredth game finished in 30 min 35 s. The first strict AI-free
replay sweep passed 178 of the 180, including 175 verified before the
hour ended. The 1,000-game target remains open.

The subsequent offline sweep passed **180/180** unchanged recordings.
Patch 0061 invalidates cached speeds when a battle-wide bonus disappears.
Patch 0062 makes simultaneous obstacle removals follow ID order. The
reader checks each packet, rolling chain, state boundary, command sender,
request and paired sequence. It reproduced all 1,440 player results.

179 recordings replay directly. For 14028 only, add
`--legacy-removals legacy-14028.jsonl` to the replay command. Its
pre-fix Dispel followed allocation order. The private file contains
one JSON line with the starting digest (`start`), outgoing packet count
before the removal (`out`) and the original ordered obstacle IDs (`ids`).
Only a permutation of those same removals is accepted. All comparisons
remain active. Without the file this recording still diverges. Two new
recordings on the affected maps each passed three plain replays without
the file. They are outside the original 180.

The user selected eight independent players on Ring only. Each match
starts with a fresh 108×108 surface layout, normal water checked on the
terrain, random factions and monsters. Use the explicit template
`--template heroes:Ring --size 108 --levels 1 --players 8 --faction random
--water normal --monsters random` with vcmimapgen. This selects the 16 zones
and 24 links for eight players in VCMI's Ring. The installed port does not
register Ring in its ordinary pool. No change to that pool is required.
This is a VCMI adaptation. Original HotA generator parity is untested.
Set `HEROES_NK2_FFA=1` on the headless test-map client to keep playing
after Red loses. Verify eight distinct teams, eight King players, BattleAI,
fog, the active port, distinct layouts, eight input streams and a natural
result for every seat. Match the winner in the client log to the sole
victory across **all** terminal events in the recording. An elimination
can also produce a game-end boundary during play.

The surface generator selected nine of the twelve loaded factions across
1,440 starting seats. Dungeon, Inferno and Necropolis prefer underground
placement and had no starts under these settings.

Retain all commands for replay. Select the winner's validated adventure
decisions by player ID only after replaying the complete match. Separate
combat, automatic responses and unsupported commands. Never give the
policy the result or hidden information. Track coverage by seat and
faction because a favorable start can influence which player wins.

**Winner commands on the 180 completed Ring games**

Of 2,416,669 inputs from winners, 372,946 were battle commands and 180
were technical. The remaining 2,043,543 adventure commands are the
denominator throughout this table. Each row narrows the previous one.

| Check | Commands | Share |
| --- | ---: | ---: |
| The player's interface offered the recorded command and arguments | 1,983,034 | 97.04% |
| Exclude incomplete route prefixes | 1,964,321 | 96.12% |
| Require server acceptance, visibility and ownership | 1,964,309 | 96.12% |
| Exclude all segmented moves, paired teleport inputs and window closures | 1,876,765 | 91.84% |

All 180 winners contribute candidates. The index refers to original
input numbers and uses the player's view before each action. It excludes
all 485 rejected or blocked winner inputs, including 12 moves the
interface offered. The largest coverage gaps are transit flags that
differ from the planner and destinations with no route known to it.

This validates individual commands for further preparation. It does
not measure decision quality. A movement step can belong to a longer
plan. The export records a view digest. Before training, reconstruct
the complete visible state for every owned hero and the legal action
mask, including how many choices each prompt offered. Keep outcomes,
later route information and diagnostic fields out of the model inputs.

**Permanent evaluation holdout.** Keep `Brave New World.h3m` (standard
scenario, excluding Allies) only in private storage under
`vcmi-hota/evaluation-only/`. Require SHA-256
`26cf53fc3f63def74f31136658ffb05864c31b1a09e54f49050bc8c4867dac97`.
Exclude this scenario, its variants and derived records from demonstration
generation, training, parameter selection and throughput measurements.
Use it for a separate evaluation of frozen AI versions. Preserve the
scenario's own start slots and report outcomes by seat.

## Earlier mixed-map match conditions

Target random maps, 1v1, L (108 by 108 on each of two levels),
with underground, water, all factions available, artifacts, spells, full
town and hero mechanics and battles. Record the template, map hash, seed
when exposed, colors, factions, start bonuses and effective options. Distinguish
fresh layouts of a known template from previously unseen templates. Check
that the template supports the requested combination. Preserve native
random faction selection and report its distribution by starting level.
Check actual water tiles across both levels and report dry layouts
separately. Include time spent on rejected layouts. Report conflicting
settings explicitly, including tournament rules that change starting resources.

The [VCMI FAQ](https://vcmi.eu/faq/) identifies Nullkiller as the adventure
AI. Verify the loaded player modules at runtime. The original game's AI and
the previous learner vs Pawn Nullkiller trials are outside both benchmarks.
Keep the [port](https://vcmi.eu/Mod%20Repository/Expansion/Horn%20of%20the%20Abyss/)
in isolated local runtime data. Preserve the user's original game and saves.

## Measurement and review

* Time each run from the start of map generation. Include startup, actions,
  battles, retries and writing the result, plus inference in the future B run.
  Count only unique games that start and reach a verified terminal outcome
  within the window. Exclude carryover from warm-up. Report started,
  finished, still running, failed, timed out and duplicate counts separately.
* Report partial scenarios and provisional policies separately from either
  target. Report usable two-sided demonstration records separately from finished games.
  For B include network size, weights, decisions per game and inference times.
  Label partial control and network fallbacks. Never infer playing strength
  from throughput.
* Keep raw data under the private Heroes artifacts directory. For each run
  record Kyiv time, source and runtime identities, command, exact settings,
  worker count, duration, validation results, bottleneck and next test.
  Preserve failed attempts. A short run gives an estimate only.
* For paired diagnostics verify identical terrain, objects and starting
  state. Equal seeds can produce different maps. Save each replay check
  separately so a later attempt cannot overwrite evidence of a divergence.

Local offline profiling and benchmark runs for A are authorized. Training,
paid compute and online play remain out of scope. Keep game files, saves,
private traces and weights out of version control.

## Optional mobile plan

Patch 0057 enables a separate strategy for King Nullkiller2 with
`HEROES_NK2_STRATEGY=mobile` in an experiment profile. Unset it for default
planning. Check each player's `Experiment AI strategy` line at runtime. The mobile
plan aims to concentrate recruitment on two roaming heroes, favors exploring
over repeated pickups and can pursue enemy towns beyond the current week.
It searches three turns for main heroes and one for scouts, retaining the
normal weekly opening search and the full fallback when local work runs out.
The King economy, fog, battle controller and game rules are unchanged.
Report this plan separately. Its strength relative to the default is unknown.
