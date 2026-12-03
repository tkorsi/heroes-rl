#!/bin/sh
# Run a command as a one-shot launchd job of the logged-in user, at the priority of a Terminal launch.
#
#   tools/experiments/launchd_run.sh LABEL LOGFILE COMMAND [ARGUMENT...]
#
# Why: a process started from an assistant's session (Claude, Codex) runs in a lower priority band than the user's
# own. Runs that have the machine to themselves lose nothing there, but inside that band a thread's
# quality-of-service class has no effect, so an update cannot be put ahead of another run's games
# (heroes/priority.py; journal, 2026-12-01). A launchd job has no such limit.
#
# The command runs from the current folder with the current PYTHONPATH and HEROES_* variables; its output goes to
# LOGFILE, which ends with "LAUNCHD-RUN-EXIT <status>". This script returns at once: the job runs on its own. It
# starts whatever COMMAND starts, so the launch rule of AGENTS.md applies to the caller.
#
# A job that has ended stays listed until it is removed or started again under the same label. Remove it by its
# exact label, `launchctl bootout gui/$(id -u)/local.heroes.LABEL`, and never by a pattern over `launchctl list`:
# other launch agents on the machine can carry "heroes" in their labels (journal, 2026-12-03).
set -eu
LABEL=local.heroes.$1; LOG=$2; shift 2
FOLDER=${HEROES_ARTIFACTS:-$HOME/Projects/Heroes-artifacts}/launchd
mkdir -p "$FOLDER"
JOB=$FOLDER/$LABEL.sh; PLIST=$FOLDER/$LABEL.plist
quote() { printf "'%s' " "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"; }
{
  echo '#!/bin/sh'
  echo "cd $(quote "$PWD")"
  env | grep -E '^(PYTHONPATH|HEROES_[A-Z_]+)=' | while IFS= read -r line; do
    echo "export ${line%%=*}=$(quote "${line#*=}")"
  done
  for argument in "$@"; do quote "$argument"; done
  echo
  echo 'echo "LAUNCHD-RUN-EXIT $?"'
} > "$JOB"
chmod +x "$JOB"
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>$LABEL</string>
<key>ProgramArguments</key><array><string>/bin/sh</string><string>$JOB</string></array>
<key>StandardOutPath</key><string>$LOG</string>
<key>StandardErrorPath</key><string>$LOG</string>
<key>RunAtLoad</key><true/>
<key>ProcessType</key><string>Interactive</string>
<key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
</dict></plist>
PL
: > "$LOG"
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "started $LABEL; log $LOG"
