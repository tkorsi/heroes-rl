# How it works

The [README](../README.md) says how to run training. This guide follows one
game from the engine to a weight update and names the code at each step.

```text
heroes/train.py          restore → [ collect 100 games → update → save ] …
   └ Pool                up to 24 actor processes (heroes/train.py: worker)
       └ actor.play      one game, both seats, one or two training trajectories
           ├ engine/     vcmiclient process, two sockets, typed frames
           ├ model/      frames → GRU state → action distribution, value
           └ game/       what may be offered, done and sampled
   └ learner/            targets, loss windows, MLX update
   └ checkpoint.py       one file per update
```

## The game as the policy sees it

VCMI runs headless with both players controlled by the **ExplorerRL** plugin
([engine/ExplorerRL](../engine/ExplorerRL/)). Whenever a player may act on the
adventure map, the plugin sends what that player can see and waits for an
answer. Each player has its own TCP connection to the Python side; messages are
one JSON object per line.

[`heroes/engine/protocol.py`](../heroes/engine/protocol.py) turns the messages
of one seat into **frames**, appended to that seat's `PlayerHistory`
([`heroes/game/contract.py`](../heroes/game/contract.py)):

| Frame | Meaning |
| --- | --- |
| `view`, `event` | something became visible: the map, a battle result, a notice |
| `decision` | the player must act; carries the observation and the offers |
| `submitted` | the action the policy answered with |
| `consumed`, `issued`, `acknowledged` | the engine took the action and ran its commands |
| `context`, `context_opened`, `context_invalidated` | a window opened or closed |
| `result` | how the action ended |
| `superseded` | the engine withdrew a decision or closed an action another way |
| `terminal` | the game ended for this player: win or loss |

`PlayerHistory.append` checks every frame against the order the engine must
follow and refuses anything else, so a protocol bug fails the game instead of
reaching training. The contract also carries the profiles of earlier, smaller
interfaces (history v2 to v7); the engine and the checkpoints use the newest,
`adventure-capabilities-v1` with history v8.

An **observation** is the visible map (terrain, roads, objects), the player's
heroes and towns, resources and the open window. **Offers** say which actions
are legal now. An **action** is typed: `move_to` a tile, `open_town`,
`recruit` a count, `choose_dialog`, `end_turn` and so on.

The engine sends an observation once, in a `view`, whenever what the player
sees has changed. A decision is always about the observation of the player's
latest view, so the launcher tells the engine not to repeat it
(`EXPLORER_RL_DECISION_OBSERVATION=0`) and the decision frame gets the view's
observation, the same Python object. The policy and the recipe compiler
recognise it by identity and do its work once. An engine that still repeats the
observation is read as before and gives equal frames.

Most views change a window and leave the map as it was. The plugin collects
tiles and objects as plain numbers and compares those, so finding that nothing
changed builds no JSON, and the launcher tells it to send a view's tiles and
objects only when they differ from the player's previous view
(`EXPLORER_RL_REPEATED_MAP=0`); the reader gives such a view the previous
view's tuples. A hero's step changes two tiles and is a view for every player
who sees it, so a view that changed the map while the same tiles stayed
visible carries its objects and only the tiles that differ
(`EXPLORER_RL_TILE_CHANGES=1`), and the reader puts them into the previous
tiles. The line itself is written straight from the plugin's JSON tree,
without the tabs and spaces of VCMI's writer. The rest of an observation is treated the same way in Python:
[`contract._decoded_once`](../heroes/game/contract.py) decodes an army, a
stack, a hero, a town or a panel once per exact raw value and hands out the
same frozen object, the policy keeps the semantic tree of such a value
(`_Kept` in [`policy.py`](../heroes/model/policy.py)), encodes it once per
version of the weights, and the recipe compiler walks it once per game. All of
it is reuse of equal work: a seeded game gives the same digest with and
without it, and [`tests/test_policy_reuse.py`](../tests/test_policy_reuse.py)
compares every state, value, action, probability and cache entry with a pass
that reuses nothing.

## One game

[`heroes/engine/process.py`](../heroes/engine/process.py) starts a fresh
`vcmiclient` per game in its own folder, with its own profile directory, a copy
of the map and a random engine seed.

[`heroes/engine/env.py`](../heroes/engine/env.py) is the two-seat environment:

```python
state = env.reset(folder, game_number, seed)      # the first Request
while isinstance(state, Request):
    state = env.step(action)                      # the next Request, or the End
```

A `Request` belongs to one seat and carries that seat's new frames, ending with
the decision to answer. The game ends in one of three ways:

| End | When | Trained on |
| --- | --- | --- |
| `completed` | The engine finished. Both seats got complementary win and loss terminals, the engine log agrees with the sockets and the process exited cleanly. | yes, with reward +1 or −1 |
| `truncated` | A decision arrived past the 365-day training deadline without a winner. | both seats, with reward −1 each |
| `truncated` | A seat reached its action limit, or a diagnostic applied a shorter day limit. | yes, with a bootstrap value |
| `failed` | Anything else: a crash, a protocol error, an engine that reports its own failure. | no |

[`heroes/actor.py`](../heroes/actor.py) plays the game. Both seats use the same
weights but each has its own recurrent state and random generator (`Seat`).
One seat is the **learner**. When the game ends, `build_trajectory` joins what
the learner's policy recorded while playing (action, log-probability, value)
with the frames:

- A decision is trained on once its action was resolved, by a `result` or, for
  the very last action of a finished game, by the terminal.
- Natural endings score the last action of each trained seat. A 365-day draw
  scores each seat's last resolved action −1, including a seat that never got
  another decision. Both trajectories must be usable for the draw to enter PPO.
  The final bootstrap value is zero in both cases.
- A technical cutoff ends at the last action whose following decision the policy
  saw. That decision's value stands in for the rest of the game.
- PPO charges −0.000001 on each trained decision that voluntarily opens a hero,
  town, panel, building, stack or capability window once the engine confirms it
  opened. Closing a window and receiving a mandatory dialog are free.
- The actor marks repeated empty visits in each seat's confirmed action history.
  A visit begins with a voluntary open and ends with an immediate close. Two
  consecutive visits on the same day must show the same window for the same
  target and return to the same parent view and visible game state. The final
  close confirms the repeat. PPO adds −0.0001 to the second opening. Each
  seat can be charged for its first 2,000 repeats per game. Both PPO backends
  use these per-decision rewards in the advantage and value targets.

## Many games at once

[`heroes/train.py`](../heroes/train.py) keeps `--workers` actor processes, each
with its own pipe to the trainer. An actor loads the newest checkpoint, plays
the games it is handed one at a time and sends back each finished `Game`. A
game's number is written to `log.jsonl` before the game starts, so a number is
never used twice, even after a run that was killed.

An actor that dies closes its pipe: the trainer replaces it at once and counts
its game as failed. An actor stops when the trainer is gone and takes its
engine with it. `lock` in the state folder keeps a second run out.

## The policy

[`heroes/model/policy.py`](../heroes/model/policy.py). `ContextualEncoder`
turns each frame into a semantic tree; `ContextualActorCritic` encodes it:

- text and numbers become leaf vectors (a byte-level GRU, a small MLP);
- a node pools its children and combines them with its tag; ordered
  sequences use a second GRU;
- an observation's map goes through a small CNN, its heroes, towns and window
  through the tree encoder;
- one `GRUCell` (64 units) carries recurrent state across frames.

At a decision, `ContextualDistribution` samples an action step by step: the
kind first, then what it applies to, then a tile or a quantity. The
log-probability of an action is the sum over those steps. Engine handles and
revision numbers are never features; they only select which visible entity a
step refers to.

Each seat also tracks optional windows it opened and immediately closed in
the same visible state. A learned scalar biases an already inspected target
and a navigation kind whose available targets are all marked. The actor and
learner use the same decision-time bits. A v6 checkpoint gains this scalar
at zero and resumes with its existing Adam moments and shuffle state.

The **interaction guard** ([`heroes/game/guard.py`](../heroes/game/guard.py))
removes actions that are legal but lead nowhere, such as reopening the same
window or swapping stacks back and forth. It restricts what is sampled; it is
not a reward and not a game rule. See the
[restriction register](temporary-restrictions.md).

While acting, the model reuses encodings it has already computed: of trees,
of the map it encoded last (most decisions are taken in a window while the map
stays as it is) and of the observation it encoded last. That memo is dropped as
soon as any weight changes.

## The update

The default MLX trainer collects the requested number of games, then runs
one pass over their trajectories. Each optimizer step takes all loss windows
from ten trajectories and computes the recurrent state with the current
weights. See the [training guide](training.md#choose-a-batch) for launcher
defaults and options.

### Window-based reference

[`heroes/learner/ppo.py`](../heroes/learner/ppo.py) prepares a batch:
undiscounted GAE with λ = 1, advantages normalized over the batch, and
**loss windows** of 16 consecutive trained decisions. A minibatch is two
windows. For each window the update recomputes the recurrent state from the
first frame of the game up to the window with the current weights and without
gradients, then differentiates through the window. Hidden states from play are
never reused.

That replay is what an update spends most of its time on, and it grows with the
square of the length of a game. One setting changes how often it happens;
`Batch.minibatches` in `ppo.py` holds its rule, and both backends follow it.

`windows_per_game` above 1 shuffles each game's windows, cuts them into groups
of that size and builds a minibatch from whole groups. One replay of a game, to
the latest of its windows in the step, then serves the whole group. Every state
is still computed with the current weights, so this is the same update on
larger minibatches from as few games as before, in fewer steps. Fewer steps at
the same learning rate move the weights less: Adam's steps on this problem are
mostly noise, and the distance grows with the learning rate times the square
root of the number of steps. `learning_rate` is therefore set with it: 8 times
fewer steps take the square root of 8 times the rate, 8.5e-4 with 16 windows.

A state is never kept from one optimizer step to the next. Two ways of doing
that were built and measured on real games, and both are gone: keeping states
for many steps changed the gradient beyond use, and keeping them for only 8
small steps kept each gradient close but let the policy drift 3 to 5 times
further in a whole update, because a state computed before earlier steps hides
how far the policy has already moved on that game. The journal entries of
2026-11-19 have the numbers.

The plan of a minibatch depends on no weight, and an epoch's schedule is known
when it starts, so a helper thread builds the next plans while the GPU runs the
current step.

| Setting | Value |
| --- | --- |
| clip ratio, value clip | 0.2, 0.2 |
| value coefficient | 0.5 |
| gradient norm | 0.5 |
| epochs | 1 |
| optimizer | Adam, 3e-4 |
| entropy bonus | none |
| windows per minibatch, per game | 2, 1 |
| recurrent state before a window | replayed with the current weights at every step |

`ppo.update` is the plain autograd reference, correct and slow. Production uses
[`heroes/learner/mlx/`](../heroes/learner/mlx/): each actor compiles its game
into a weight-independent **recipe** (`learner/recipes.py`: which trees every
frame reads, which choices each trained action took), the learner turns recipes
into batched plans (`learner/plan.py`, `mlx/plans.py`) and runs them with
custom Metal kernels for the GRUs, the tree encoder and the sparse map CNN.
Weights and Adam state are copied into MLX for the update and copied back only
when every step succeeded.

## Checkpoints

[`heroes/checkpoint.py`](../heroes/checkpoint.py). A checkpoint is one
`torch.save` file: model configuration, weights and their SHA-256, Adam state,
the generator that shuffles minibatches, and the counters. Files are written to
a temporary name and renamed; `latest.json` is switched last. A state folder
that holds checkpoints but no `latest.json` is refused, not started over.

The previous pipeline wrote a `policy.pt` and a `resume.pt` per update.
`find_legacy` locates the newest pair and `import_legacy` reads it. This
happens once, when the state folder is empty.

## Engine

| Path | Responsibility |
| --- | --- |
| [engine/ExplorerRL](../engine/ExplorerRL/) | visible-state adapter, typed actions, socket transport |
| [engine/patches](../engine/patches/) | changes to pinned upstream VCMI 1.7.5 |
| [engine/ExperimentReplay](../engine/ExperimentReplay/) | the engine-side replay recorder and the replay worker. The engine's end-of-game shutdown is built on the recorder, so it stays switched on, but with `VCMI_EXPERIMENT_LEDGER=0` it writes no ledger; training reads none of it. `--keep-game-files` turns the ledger back on, and `vcmireplay` verifies such a game, see below |
| [engine/NativeSession](../engine/NativeSession/) | an earlier reusable-host experiment; not used |
| [maps/](../maps/) | the default 36×36 scenario with four neutral corner gold mines |

`vcmi/` is a generated checkout, ignored by Git. The canonical engine changes
are the patches and the folders above; never leave work only in the checkout.

```sh
python3 tools/prepare_vcmi.py           # fetch VCMI and apply patches and overlays
python3 tools/prepare_vcmi.py --check   # verify the checkout matches them exactly

cmake -S vcmi -B vcmi/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/homebrew -DENABLE_GOLDMASTER=ON \
  -DENABLE_STRICT_COMPILATION=OFF -DENABLE_EXPLORER_RL=ON \
  -DENABLE_LAUNCHER=OFF -DENABLE_EDITOR=OFF -DENABLE_DISCORD=OFF \
  -DENABLE_MMAI=OFF -DENABLE_NULLKILLER2_AI=OFF -DENABLE_TRANSLATIONS=OFF
cmake --build vcmi/build --parallel 2 \
  --target vcmiclient vcmiserver ExplorerRL Nullkiller BattleAI vcmireplay
test -d vcmi/build/bin/config || ln -s ../../config vcmi/build/bin/config
test -d vcmi/build/bin/Mods || ln -s ../../Mods vcmi/build/bin/Mods
```

A build finds its library through the path of the build folder. To use it for
training, copy it into a runtime folder that stands on its own:

```sh
python3 tools/freeze_runtime.py ~/Projects/Heroes-artifacts/runtime/local-v8-native-selfplay-v1
```

The runtime is put together beside its final place and renamed into it when
the last file is ready, so a freeze that fails leaves nothing behind and the
same command works again. An existing runtime is refused, never changed.

### Verifying a kept game

A game kept with `--keep-game-files` has its replay ledger in
`engine/contextual-replay.jsonl`. `vcmireplay` plays the recorded inputs again
and compares every record the adapter regenerates with the ledger. Training
games carry each observation once (`EXPLORER_RL_DECISION_OBSERVATION=0`) and
games of an engine built before that switch carry it again in every decision.
The verifier reads which of the two a capture has from its first recorded
decision and regenerates that form, whatever its own environment says, so both
kinds verify from any shell; everything else is compared exactly as before.
It reads the form of the views the same way: a capture with a view that
carries no tiles was made with `EXPLORER_RL_REPEATED_MAP=0`, and one with a
view that lists `tile_changes` with `EXPLORER_RL_TILE_CHANGES=1`.

`tools/check_replay.py` shows this on a real game. It plays one short game with
the ledger, replays it three times, and passes only if the capture verifies
from a clean environment, verifies with the other form set in the environment,
and is rejected once one recorded answer of the policy is replaced by another.
Rejected means that the verifier's report names a difference at a record after
the changed answer; a verifier that crashed, wrote no report or stopped for
another reason fails the check, and the folder with its output is kept.
It starts the engine, so the user launches it:

```sh
P=~/Projects/Heroes-artifacts/python/mlx-v1/venv/bin/python
S=~/Projects/Heroes-artifacts/replay-check   # a state folder of its own: latest.json and the checkpoint it names
R=vcmi/build/bin/vcmireplay                   # the verifier under test
$P tools/check_replay.py $S --replay $R                                   # the engine training uses: compact decisions
$P tools/check_replay.py $S --replay $R \
    --vcmi ~/Projects/Heroes-artifacts/runtime/local-v8-sleep-resume-v1/bin/vcmiclient   # an engine from before the switch
```

Each call takes about five seconds with the default three days and prints one
JSON line. The `vcmireplay` inside `local-v8-play-switches-v1` was frozen
before the verifier learned this and rejects compact captures at their first
decision; the ones inside `local-v8-changed-map-v1` and
`local-v8-tile-changes-v1` read every form.

`prepare_vcmi.py` does not update a checkout it prepared earlier. After a
change to a file under `engine/`, copy that file to its place in `vcmi/` (the
places are in `dependencies/vcmi.json`), confirm with `--check`, and build the
target that owns it: `cmake --build vcmi/build --target vcmireplay`.

The Python side expects the client at `HEROES_VCMI`, by default
`~/Projects/Heroes-artifacts/runtime/local-v8-native-selfplay-v1/bin/vcmiclient`,
and the original game's `Data` folder under `~/Projects/Heroes-artifacts/game-data`.
The launcher uses compact observations and disables the replay ledger for
training. Use `--keep-game-files` to retain the ledger.
Python dependencies are pinned in [dependencies/](../dependencies/):
Torch 2.9.1, NumPy 2.3.5, orjson 3.11.5 and MLX 0.31.1 on CPython 3.13.

## Earlier work

Before November 2026 the loop was a much larger system of launch plans,
receipts, replay verification and several learner backends. It is described in
[project history](project-history.md), the [research notes](research/) and the
two engine notes ([shutdown](native-headless-shutdown.md),
[reusable session](native-engine-session.md)). Paths those documents cite under
`experiments/`, `tools/`, `validation/`, `reports/` and `apps/` exist in Git
history up to commit `5efe811`.
