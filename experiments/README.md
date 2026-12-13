# Stage specifications

One JSON file per stage of the experiment tree (journal, 2026-12-03, "Back to the goal ..."). A file says what a
stage trains and how it is read: the parent checkpoint, the arms and their settings, the seeds, the evaluations and
the contrasts. `tools/experiments/stage.py prepare experiments/NAME.json` turns it into a frozen source, the arms and
a job script under the private artifacts folder, and prints the commands that start it; it starts nothing itself.
The module's docstring describes every field.

The question, the criteria fixed before the first game, and the results of each stage are in the research journal,
under the stage's name.

| File | Stage | Journal entry |
| --- | --- | --- |
| `signal1.json` | A1: a value head that trains the trunk, and credit by game day | 2026-12-03, "The tree is to be carried out; A1 ..." |
| `dayscheck.json` | A check, not an experiment of the tree: A1's first round replayed from the source with the bonus plan, on the runtime that writes a day line every day | 2026-12-03, "The every-day line in the real engine ..." |
| `plancheck.json` | A check, not an experiment of the tree: growth1's two bonus plans paid in the real engine, twelve games | 2026-12-03, "growth1 ..." |
| `plancheck2.json` | The same check after the winner's completion was made to follow the arm's credit by game day: one arm for each cell of growth1, the same twelve games | 2026-12-03, "`plancheck` observed ..." |
| `plancheck3.json` | The same twelve games for the update's gradient clip: the value head clipped apart from the policy (`--clip-apart`), the trunk setting, and both | 2026-12-04, "The gradient clip ..." |
| `growth1.json` | A bonus on the army the heroes carry, in the first month (F) and through the game (G), with and without credit by game day, every arm with `--clip-apart`; started if A1 does not adopt the trunk setting | 2026-12-03, "growth1 ...", and 2026-12-04, "The gradient clip ..." |
| `growth1t.json` | The same stage with `--value-trunk 1` in every arm and one gradient norm over all, as A1's arms with the trunk; started instead if A1 adopts the trunk setting | 2026-12-03, "growth1 ...", and 2026-12-04, "The gradient clip ..." |
| `growth1b.json` | Every cell of A1's base arms and of growth1 trained on from update 2108, each arm from its own state; prepared whole or in part (`stage.py prepare --arms ... --name ...`) by the rule fixed before growth1's result | 2026-12-04, "After growth1 ..." |
| `growthcheck.json` | A check, not an experiment of the tree: the daily bonus for army growth paid in the real engine, one arm from A1's Ba, twelve games with their engine folders kept | 2026-12-04, "A bonus for army growth paid every day ..." |
| `daily1.json` | The daily bonus for army growth on A1's whole-army arms, trained from update 2108 on growth1b's seeds, so that the chain's stage holds the controls; prepared whole or in part by the rule fixed before its first game | 2026-12-04, "A bonus for army growth paid every day ..." |
| `econcheck.json` | A check, not an experiment of the tree: the runtime that records each player's economy and the daily bonus for the economy's growth in the real engine, on growthcheck's seeds, twelve games with their engine folders kept | 2026-12-04, "A bonus for the economy's growth ..." |
| `econ1.json` | The daily bonus for the economy's growth (income and the growth of the built dwellings) on top of daily1's arms, on daily1's seeds, so that daily1 holds the controls | 2026-12-04, "A bonus for the economy's growth ..." |
| `disc1.json` | A discount of 0.95 per game day on the arms of long2-1's B cell and of econ1, from update 2108 on their seeds, so that those stages hold the controls | 2026-12-05, "A discount per game day ..." |
| `step1.json` | A learning rate of 1e-2 instead of 3e-3 on long2-1's four arms, from update 2108 on their seeds; stopped after two or three updates when the campaign was finalized | 2026-12-05, "A larger step for the update ..." |
| `gather1.json` | A bonus of 0.05 for each pile, chest or mine on long2-1's four arms, from update 2108 on their seeds; stopped after four or five updates when the campaign was finalized | 2026-12-05, "The policy's heroes barely move ..." |
| `reuse1.json` | Six epochs instead of two on long2-1's four arms, from update 2108 on their seeds; run on 2026-12-06 at the user's instruction and closed by its rule | 2026-12-05, "More passes over each batch ...", and 2026-12-06, "reuse1 ..." |
| `big1-1.json` | A zero-sum standing (`--standing-bonus 2`: each seat's share of the two whole armies, paid as it changes and settled by the outcome) on long2-1's rule-G arms, from update 2120, beside the same arms trained on unchanged as controls; the first of four segments of 12 rounds, the others made by `stage.py extend` | 2026-12-12, "The campaign reopened; big1 ..." |
| `tourcheck.json` | A check, not an experiment of the tree: long2-1's Ga at 2120 with big1-1's Ga settings, on twelve draws with and without the guard's tour rule (`--tour`), the walk's engine folders kept | 2026-12-12, "Coarser actions (X2): the guard's tour rule, and tourcheck ..." |
| `tour1-1.json` | Coarser actions on the rule-G arms: long2-1's Ga and Gb at 2120 with `--tour --stack-moves 4`, on big1-1's job draws, whose Ga and Gb are the controls in that stage | 2026-12-12, "tourcheck observed ...; tour1 registered ..." |
| `tourstand1-1.json` | The walk with the standing: long2-1's Ga and Gb at 2120 with big1-1's SGa and SGb settings and `--tour --stack-moves 4`, on the same draws, completing a two-by-two with big1-1's and tour1-1's arms | 2026-12-12, "tourstand1: the walk with the standing ..." |
| `kl1-1.json` | A step size that follows the measured KL (`--kl-band 0.002,0.006 --kl-factor 1.25`) on big1-1's Ga and Gb at 2132, on big1-2's job draws, whose Ga and Gb are the controls in that stage | 2026-12-12, "kl1: a step size that follows the measured KL ..." |
| `kl2-1.json` | kl1-1's step size that follows the measured KL without the runaway: each tensor's Adam step held against its second moment (`--adam-update-limit 1`) and an update ended inside an epoch by a step's own KL above 0.03 (`--step-kl-stop 0.03`), on big1-1's Ga and Gb at 2132 and big1-2's job draws, whose Ga and Gb are the controls in that stage | 2026-12-12, "kl2: the step size that follows the KL, without the runaway ..." |
| `threat1-1.json` | Neutral stacks' threat levels shown to the policy (`--threat-levels`, runtime `claude-nk-threat-v1`) on big1-1's Ga and Gb at 2132 with their threat inputs zeroed (`tools/experiments/threat_parent.py`), on big1-2's job draws, whose Ga and Gb are the controls in that stage | 2026-12-12, "threat1: neutral stacks' threat levels shown to the policy ..." |
| `stkl1-1.json` | kl2's update (`--kl-band 0.002,0.006 --kl-factor 1.25 --adam-update-limit 1 --step-kl-stop 0.03`) on the walk with the standing: tourstand1-3's STa and STb at 2156, on tourstand1-4's job draws, whose STa and STb are the controls in that stage | 2026-12-13, "stkl1: kl2's update on the walk with the standing ..." |
| `targetcheck.json` | A check, not an experiment of the tree: tourstand1-4's STa at 2168 with tourstand1's STa settings, on twelve draws with and without the guard's targets rule (`--targets`), the targets arm's engine folders kept | 2026-12-13, "targets1: coarser moves ..." |
| `targets1-1.json` | Coarser moves on the walk with the standing: tourstand1-4's STa and STb at 2168 with `--targets`, on the job draws of tourstand1's next segment (tourstand1-5), whose STa and STb are the controls in that stage; benchmarked with the rule | 2026-12-13, "targets1: coarser moves ..." |
| `exploit1-1.json` | An exploiter on the walk with the standing: tourstand1-4's STa and STb at 2168, each trained against its own parent there held frozen (`--frozen-opponent`), on its own seat alone with 10 games a minibatch, on the job draws of tourstand1's next segment (tourstand1-5), whose STa and STb are the controls in that stage | 2026-12-13, "exploit1: the walk with the standing trained against its frozen parent ..." |
| `restless1-1.json` | Restless heroes with a defender on the walk with the targets rule: targets1-1's TTa and TTb at 2180 with the restless rule's second form (`--restless 2`), on the job draws of targets1's next segment (targets1-2), whose TTa and TTb are the controls in that stage; benchmarked with the rule | 2026-12-13, "The restless rule's second form, with a defender ..." |
| `fights1-1.json` | No hopeless fights, with restless heroes and a defender, on the walk with the targets rule: targets1-1's TTa and TTb at 2180 with the restless rule's second form and the guard's fights rule at level 8 (`--restless 2 --fights 8`), on runtime `claude-nk-fights-v2`, which sends each hero's threat levels with each decision, and on the job draws of targets1's next segment (targets1-2), whose TTa and TTb are the controls in that stage, as restless1-1's RTa and RTb are for the fights rule alone; benchmarked with both rules | 2026-12-13, "fights: a hero is not sent into a fight it cannot win ..." |

`signal1` was prepared by hand before `stage.py` existed; its file records the same configuration.

A stage that trains a prepared stage's arms on has no file here: `stage.py extend STAGE NAME` derives it from that
stage's `spec.json`, and the new stage's `spec.json` says in `extends` what it goes on from. The long run's first
stage, `long2-1`, was prepared from `growth1b.json` with four of its arms (Ba, Bb, Ga, Gb), and `daily1c`, daily1's
missing controls, with two others (La, Lb). The long run's later stages would have been made by `extend`; none was.

The campaign that ran these stages was finalized on 2026-12-05, before the project moves to another platform. The
journal's entry of that day, "The campaign of 2026-12-03 to 2026-12-05, closed ...", summarizes every stage's
outcome. The campaign was reopened on 2026-12-12 at the user's instruction, with big1.
