# Training Heroes RL

The default trainer uses CPU actors and an Apple silicon GPU for recurrent PPO. The reference PPO implementation uses PyTorch. Both backends play through the same patched VCMI engine.

## Set up a new checkout

Use CPython 3.13 on Apple silicon. From the repository root, install the pinned learner dependencies in a virtual environment and choose a directory outside the checkout for game data, runtimes and training state.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r dependencies/learner-mlx.lock
export HEROES_PYTHON="$PWD/.venv/bin/python"
export HEROES_ARTIFACTS="$HOME/.local/share/heroes-rl"
mkdir -p "$HEROES_ARTIFACTS"
```

Supply a compatible Heroes III installation so that its original `Data` folder is available at `$HEROES_ARTIFACTS/game-data/Data`. Follow the [VCMI build instructions](architecture.md#engine) through the CMake build. For the artifact directory chosen above, run the freeze step there:

```sh
python3 tools/freeze_runtime.py "$HEROES_ARTIFACTS/runtime/local-v8-native-selfplay-v1"
```

The default MLX update by whole games uses a native C++ actor on Apple silicon, under every interaction guard (`heroes.game.guard`). The learner builds its extension on first use with the installed C++ compiler. Set `HEROES_PYTHON_SEATS=1` to select the Python actor instead, the reference the native one is tested against, for training, `tools/experiments/match.py` and `tools/perf/one_game.py`; the older `HEROES_NATIVE_SEAT=0` does the same.

To use a different prepared runtime, set `HEROES_VCMI` to its patched `vcmiclient` executable. For the Torch reference backend, install [the base learner lock](../dependencies/learner.lock) and pass `--backend torch` to both the check and train commands.

## Resume training

The default map is 36×36 with four neutral gold mines. The default state starts from the [published checkpoint](../checkpoints/update-002025.pt) on the first run. The trainer verifies the saved weight digest when loading. Subsequent runs resume the most recent checkpoint in that state. The default directories are `training-codex-2025-fast` for the Codex checkout and `training-2025-fast` for other checkouts, under `HEROES_ARTIFACTS`. The fast trainer starts its own history from 2025, in a separate directory from any runs started with the earlier default.

```sh
./train.command check
./train.command 100
```

For a separate run, create a state directory with its own copy of checkpoint 2025:

```sh
state=$(mktemp -d "$HEROES_ARTIFACTS/state-2025.XXXXXX")
echo "$state"
mkdir "$state/checkpoints"
cp checkpoints/update-002025.pt "$state/checkpoints/"
printf '%s\n' '{"checkpoint":"checkpoints/update-002025.pt"}' > "$state/latest.json"
./train.command check --state "$state"
./train.command 100 --state "$state"
```

To train a randomly initialized network in a separate empty state instead:

```sh
./train.command 20 --fresh --state "$(mktemp -d "$HEROES_ARTIFACTS/fresh.XXXXXX")"
```

## Choose a batch

`./train.command` prompts for a positive game count. With an initialized default state, `./train.command 20` collects 20 usable games and performs one PPO update. Pass `--state DIR` to select a particular run. Concurrent runs need distinct state directories. Ctrl-C stops the run; the next launch resumes from the last saved update. Memory use for a single batch of 1,000 full-length games is unmeasured.

| Option | Effect |
| --- | --- |
| `--games-per-update 5` | Update after each five usable games. |
| `--workers N` | Cap concurrent games. The default is 24, limited to the batch size. |
| `--keep-game-files` | Retain engine logs and replay ledgers for inspection. Full ledgers can grow by roughly 130 KB per decision. |
| `--both-seats` | Also learn from the opponent in decisive games. Both seats already contribute on 365-day draws. |
| `--stack-moves N`, `--windows N`, `--decisions N` | Change action budgets. Record these when comparing policies. |
| `--useful-windows` | Leave out steps that lead nowhere: open a building in the hall only while it can be built, look through a tavern's heroes only while one can be hired, and do not reopen a stack without an upgrade, a hall with nothing to build or a tavern without a hire until the visible world changes. Nothing that could be built, hired, recruited, upgraded or moved is excluded, but the policy samples other games. Record it when comparing policies, and evaluate with the same guard (`nullkiller.py --guard`). |
| `--reorders N` | At most N swaps or splits between two slots of one army per game day; moving stacks between armies and merging are not counted. Same remarks as `--useful-windows`. |
| `--mirror-blue` | Show blue the map mirrored left to right, so both seats see the mirror-symmetric training map from red's side and one skill serves both. Needs an engine whose ExplorerRL plugin can mirror (`EXPLORER_RL_MIRROR_`); a run on an older engine is refused before any game. |
| `--seat-relative` | Instead of `--mirror-blue`: in each game, show a seat the map mirrored left to right when its main town stands right of the map's middle, so every seat sees its own start on the left whichever side the map gives it. For maps whose sides do not mirror each other, such as those of VCMI's random map generator; on a map with red's town on the left and blue's on the right it is `--mirror-blue`. Needs the same engine and a `.vmap`. |
| `--win-discount G` | A win on game day T is worth G to the power T − 1; a loss or a 365-day draw stays −1. The winner prefers an earlier win, and the loser gains nothing by holding out. |
| `--day-discount G` | Discount every reward by G per game day. The losing seat then gains by delaying its loss, which lengthened self-play games in the 2026-11-27 experiments. |
| `--defeat-penalty W` | Self-play only: each of the first four battles a trained seat's hero starts against a neutral stack and loses costs W, at the seat's first decision of a later day, so a game costs at most 4W. It is read from the seat's own events; the opponent, town ownership and the stack's strength play no part. Each game's log line then holds `defeats`: per seat, the battles lost, how many were penalized and the penalties' sum. |
| `--stack-sizes` | Show the policy each visible neutral stack's size band, the "few" to "legion" its hover text names to any player (temporary restriction "No neutral stack size"). The band reaches the network in bits of the object row no subtype uses, so no parameter is added; start from a checkpoint whose weights for those bits are zero, made with `tools/experiments/stack_size_parent.py`, so that it first plays as it did. Needs an engine whose ExplorerRL plugin can show stack sizes (`EXPLORER_RL_STACK_SIZE`); an older engine is refused before any game. Evaluate such a policy with `nullkiller.py --stack-sizes`. |
| `--threat-levels` | Show the policy each visible neutral stack's threat level against the seat's strongest hero, the "effortless" to "impossible" that VCMI's popup shows a player with its interface enhancements (`CGCreature::getPopupText`, on by default in VCMI). The level reaches the network in bits of the object row no kind uses, so no parameter is added; start from a parent whose weights for those bits are zero, made with `tools/experiments/threat_parent.py`, so that it first plays as it did. Needs an engine whose ExplorerRL plugin can show threat levels (`EXPLORER_RL_THREAT`, runtime `claude-nk-threat-v1` and later); an older engine is refused before any game. Evaluate such a policy with `nullkiller.py --threat-levels`; `stage.py` adds it for an arm trained with it. |
| `--adam-update-limit L` | MLX update by whole games: hold each tensor's Adam step to about the rate when its gradient grows far above the history Adam keeps of it. A tensor's rate is divided by the root mean square of its gradient over the root of its second moment, over L, when that exceeds L (StableAdamW's update clipping; L = 1 as published). Each update record then carries `adam_caps`. Off by default (journal, 2026-12-12, "kl2"). |
| `--step-kl-stop S` | MLX update by whole games: end an update before any step whose own games show a mean KL above S from the policy that played them, inside an epoch too; `--target-kl` acts only between epochs. The update record then says `stopped`, and with `--kl-band` the next rate follows the stopping KL. Off by default. |

The default MLX update makes one pass over the batch with ten trajectories per optimizer step and an Adam learning rate of 0.001. Use `--windows-per-minibatch` and `--windows-per-game` for the window-based update. Both seats use the same frozen weights. By default the learner color alternates between games. Runs record engine and policy seeds, outcomes, samples, optimizer steps, model-weight hashes and phase timings in `log.jsonl`. Use `--starts FILE` for a weighted mix of starting positions or layouts and `--seed N` to reproduce seed selection. The launcher lists further options with `./train.command 20 --help`.

## Read a training result

A verified win scores +1 and a loss scores −1. When neither side wins within 365 days, both seats score −1 and the game counts once as a cutoff. Crashes and inconsistent endings are replaced. Opening and immediately closing the same unchanged window twice in succession costs the trained seat 0.0001 on the second opening, capped at 0.2 per game. Opening a town to recruit or build is free.

Measure collection time and PPO time separately. Game length and the number of decisions can vary by checkpoint and seed. [Performance tools](../tools/perf/README.md) · [Research journal](research-log.md)

## Run arms side by side

A PPO update needs the GPU and little else; a batch of games needs the processors. Run alone, a training run uses one and then the other. `tools/experiments/pipeline.py` runs several arms round-robin and starts each arm's next 100-game run as soon as the run before it has handed out its last game, so one arm updates while the next plays. Every arm still waits for its own update before it plays again, so each run stays on-policy and plays the games it would have played alone.

```sh
cd SOURCE                       # a frozen copy of the tree: nothing is built or edited during a timed run
HEROES_SEGMENT_WINDOWS=512 sh tools/experiments/launchd_run.sh LABEL LOG \
    .venv/bin/python tools/experiments/pipeline.py ROOT --arms A B C --first 1 --last 6 \
    --seed-base 2026130300 --parent-updates 2096 --start-on handed --slots 24 --update-qos \
    --common "SETTINGS OF EVERY ARM" --arm A="A'S OWN SETTINGS"
```

Each arm's state is `ROOT/arms/ARM`, at `--parent-updates` before round 1; round r plays seed `--seed-base` + r in every arm. `ROOT/pipeline.jsonl` records every start, batch and exit, `ROOT/logs/ARM.log` each trainer's output, and a file `ROOT/STOP` ends the driver after the runs in flight.

| Option | Effect |
| --- | --- |
| `--start-on handed` | Start the next run when the run before has handed its last game to an actor, so its idle processors are used. Needs `--slots`. `collected` waits for the batch, `exit` for the update (the old schedule). |
| `--slots N` | All runs together play at most N games at once (`HEROES_PLAY_SLOTS`). |
| `--update-qos` | The update's threads go ahead of the other runs' games (`HEROES_UPDATE_QOS`). Without it an update beside a full batch took twice its time alone. |

Start it through `tools/experiments/launchd_run.sh`, not from an assistant's session. A session's processes run in a lower priority band, where `--update-qos` has no effect, and with macOS's allocator for small objects switched off (`MallocNanoZone=0`), which costs the actors about 14% more processor time.

Measured on 2026-12-01 with long1's settings (journal, runs p0 to p2): a run alone spent about 53.6 s per million decisions (4.1 updates an hour at 16.4 million decisions each). Three arms side by side reached about 30 s per million at a steady pace, 1.8 times, and two arms about 1.75 times. The processors set that pace: every core is busy, and more than 24 games in play add nothing. Three arms kept at least 50 GB of 128 GB free.

With the guard rules `--reorders 2 --useful-windows` in every arm's settings, three arms made 16.3 updates an hour (2026-12-03, run px), 3.99 times the 4.09 of a single run under the standard guard. The rules leave out window and stack steps that cannot change the game, which were about four fifths of the policy's decisions at update 2096; two frozen policies played Nullkiller no worse under them. They are another training condition all the same: a batch has about a third of the decisions, and an update moves the policy further at the same learning rate. `--updates-at-once 2` lets two updates share the GPU.

## Benchmark against Nullkiller

The project's goal is to beat Nullkiller, VCMI's adventure AI, at Pawn difficulty on a Small map. This command plays a frozen checkpoint against it without PPO:

```sh
.venv/bin/python tools/experiments/nullkiller.py --policy NAME=CHECKPOINT.pt --maps MAP_FOLDER \
    --seed 20261191 --seat-relative --out RESULT_FOLDER
```

It plays every `.vmap` in the folder twice, once from each starting side. Each map gets one engine seed and one policy sampling seed, used in both of its games and by every policy given with another `--policy`. The policy plays one seat; the engine's built-in Nullkiller plays the other at difficulty 0 (Pawn), with cheats off, so it does not see through the fog. BattleAI fights every battle. Nullkiller also draws on randomness of its own, so its games cannot be replayed exactly from their seeds. `summary.json` gives each checkpoint's wins, losses, cutoffs and failures by starting side. It also counts the games in which the checkpoint took Nullkiller's starting town, took back its own, or took another town Nullkiller held. Telling these apart needs the record that `rmg.py` writes beside each map, which names every player's town gate. A failed game keeps its engine logs. With two checkpoints it also counts the games in which one did better than the other. `games.jsonl` has a row per game and `plan.json` the SHA-256 of the engine files, maps and checkpoints. The benchmark maps come from `tools/experiments/rmg.py --supported` with seeds training never uses. The research journal names the set in use.

`--turned NAME` is a diagnostic, not a benchmark result. It shows that checkpoint each map turned so that Nullkiller's start lies to the right of its own. The turn is chosen from the map record's town gates, which the policy itself does not know. A turn can swap the axes, so it needs an engine whose ExplorerRL plugin can turn a seat's view (`EXPLORER_RL_VIEW_`); an older engine is refused before any game.

`--trace` and `--battles` are diagnostics too. `--trace` writes `traces.jsonl`, one line per game, read from the frames the seat receives anyway: where its heroes went, the Nullkiller heroes in view, and its visits, battles and lost heroes. `--battles`, given with `--trace`, also has the engine record every battle of the seat, and adds the record to the trace lines. Each battle gets both sides' stacks, heroes and strength figures, and both players' whole armies. The record also measures both players' whole armies at the start of days 7, 14 and 28, at the first turn start of each of those days. The engine reads these through the fog of war and never shows them to the policy, so the games and their rows are the same without the option. It needs an engine whose ExplorerRL plugin can record battles (`EXPLORER_RL_BATTLE_RECORD`); an older engine is refused before any game. `tools/experiments/battle_report.py` reads the strengths at the battles that ended the policy's advances, and where each game stood on those three days. A game that had already ended counts by its result, and one with no measurement counts as missing.

For development, run the existing tests in the learner environment. They exercise the socket protocol, actor, learner and checkpoint code against a scripted engine.

```sh
.venv/bin/python -m pip install pytest
.venv/bin/python -m pytest
```
