#!/bin/sh
# A line trained on in segments (journal, 2026-12-14, "stand2 and walk2 ..."): when segment k's training job has
# ended with 0 and its readout passed every update, prepare segment k+1 with stage.py extend (from the registration's
# commit), add it to chain/active.txt and start it; the follow-up of segment k benchmarks it meanwhile. It stops
# when a training job ends otherwise, when a readout finds a problem, when chain/LINE.stop exists, or once segment
# LAST has been started. Safe to run again from its beginning: it prepares and starts only what does not exist.
# Usage: line_chain.sh LINE LAST COMMIT
set -u
LINE=$1; LAST=$2; COMMIT=$3
CUR=${LINE_CHAIN_CUR:-/Users/orsi/Projects/Heroes-artifacts/claude-curriculum}
PY=${LINE_CHAIN_PY:-/Users/orsi/Projects/Heroes-artifacts/python/mlx-v1/venv/bin/python}
REPO=${LINE_CHAIN_REPO:-/Users/orsi/Projects/Heroes-claude}
note() { echo "$(date '+%F %T') $*"; }
note "the chain of $LINE to segment $LAST started (commit $COMMIT)"
k=1
while [ "$k" -lt "$LAST" ]; do
  S=$CUR/stages/$LINE-$k; N=$LINE-$((k + 1))
  until grep -q "^LAUNCHD-RUN-EXIT " "$S/job.log" 2>/dev/null && grep -q "training readout: " "$S/after.log" 2>/dev/null; do
    if [ -e "$CUR/chain/$LINE.stop" ]; then note "chain/$LINE.stop exists; the chain ends before $N"; exit 0; fi
    sleep 60
  done
  if ! grep -qx "LAUNCHD-RUN-EXIT 0" "$S/job.log"; then
    note "$LINE-$k: the training job ended with $(grep '^LAUNCHD-RUN-EXIT ' "$S/job.log" | tail -1); the chain ends"; exit 1; fi
  if ! grep -q "training readout: exit 0; validity: every update passed" "$S/after.log"; then
    note "$LINE-$k: $(grep 'training readout: ' "$S/after.log" | tail -1); the chain ends"; exit 1; fi
  if [ -e "$CUR/chain/$LINE.stop" ]; then note "chain/$LINE.stop exists; the chain ends before $N"; exit 0; fi
  note "$LINE-$k trained [$(grep 'training readout: ' "$S/after.log" | tail -1 | cut -c21-)]"
  if [ ! -f "$CUR/stages/$N/spec.json" ]; then
    (cd "$REPO" && "$PY" "$CUR/src-$LINE-1/tools/experiments/stage.py" extend "$S" "$N" --commit "$COMMIT") || {
      note "stage.py extend $LINE-$k $N failed; the chain ends"; exit 1; }
  fi
  grep -qx "$N" "$CUR/chain/active.txt" || echo "$N" >> "$CUR/chain/active.txt"
  if [ ! -e "$CUR/stages/$N/job.log" ] && [ ! -e "$CUR/stages/$N/after.status" ]; then
    note "starting $N"
    (cd "$CUR/src-$N" && "$PY" tools/experiments/stage.py resume "$CUR/stages/$N" < /dev/null) || {
      note "stage.py resume $N failed; the chain ends"; exit 1; }
  else
    note "$N was started before; the resume agent brings back what does not run"
  fi
  k=$((k + 1))
done
note "the chain of $LINE ended: segment $LAST was started"
