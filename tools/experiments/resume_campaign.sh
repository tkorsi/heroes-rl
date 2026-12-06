#!/bin/sh
# After a restart of the machine: start again the campaign's jobs that neither ended nor are running.
#
#   tools/experiments/resume_campaign.sh [--dry]     do it now (--dry: say what would be done, start nothing)
#   tools/experiments/resume_campaign.sh --install   a launch agent of the logged-in user that does it at every login
#   tools/experiments/resume_campaign.sh --remove    take that launch agent away
#
# Why: a job started through launchd_run.sh does not come back after a restart (journal, 2026-12-04: a loss of
# power at night cost ten idle hours). What is to be running is campaign state, kept outside the repository in
# $HEROES_ARTIFACTS/claude-curriculum/chain (default ~/Projects/Heroes-artifacts):
#
#   active.txt       names of stages under claude-curriculum/stages, one a line. Each goes to `stage.py resume`
#                    beside this script, which starts again the stage's training job and its follow-up where they
#                    neither ended nor run.
#   active_jobs.txt  labels (without "local.heroes.") of other jobs started through launchd_run.sh, one a line: a
#                    chain that waits for one stage and starts the next. Such a job is started again from the
#                    launcher's own files for it, with its log continued, when that log has no line that begins
#                    with LAUNCHD-RUN-EXIT and the job does not run. (A job may quote another job's last line in a
#                    note of its own; only a line that begins with the mark is the launcher's.) It must be safe to
#                    run from its beginning again.
#
# Empty lines and lines that begin with "#" are skipped, and so are a name without a prepared stage and a label
# without the launcher's files. A job that ended by itself or is running is left alone. To keep a job that was
# stopped on purpose from being started again, remove its line.
#
# On battery power nothing is started: it waits for mains power, looking once a minute for HEROES_RESUME_WAIT
# seconds (default 43200, twelve hours), and gives up then. HEROES_RESUME_ON_BATTERY=1 starts on battery too.
# Notes go to chain/resume.log, and each stage's own to its resume.status.
#
# The launch agent is ~/Library/LaunchAgents/local.heroes.resume-campaign.plist. It runs this very file at every
# login, and once when it is installed, so install it from a copy that stays where it is (a tools snapshot), not
# from a working tree that changes. Its output goes to chain/resume_agent.log. Remove it with --remove, which names
# it by its exact label.
#
# This starts training and evaluation games, so the launch rule of AGENTS.md applies to whoever runs or installs it.
set -u
LABEL=local.heroes.resume-campaign
ARTIFACTS=${HEROES_ARTIFACTS:-$HOME/Projects/Heroes-artifacts}
STATE=${HEROES_RESUME_STATE:-$ARTIFACTS/claude-curriculum/chain}
STAGES=$(dirname "$STATE")/stages
PYTHON=${HEROES_PYTHON:-$ARTIFACTS/python/mlx-v1/venv/bin/python}
WAIT=${HEROES_RESUME_WAIT:-43200}
HERE=$(cd "$(dirname "$0")" && pwd)
PLIST=$HOME/Library/LaunchAgents/$LABEL.plist
DOMAIN=gui/$(id -u)

case "${1:-}" in
  --install)
    case "$HERE$STATE$ARTIFACTS" in *[\&\<\>]*) echo "a path with &, < or > cannot go into the agent's file"; exit 1 ;; esac
    mkdir -p "$HOME/Library/LaunchAgents" "$STATE"
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>$LABEL</string>
<key>ProgramArguments</key><array><string>/bin/sh</string><string>$HERE/resume_campaign.sh</string></array>
<key>StandardOutPath</key><string>$STATE/resume_agent.log</string>
<key>StandardErrorPath</key><string>$STATE/resume_agent.log</string>
<key>RunAtLoad</key><true/>
<key>EnvironmentVariables</key><dict>
<key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
<key>HEROES_ARTIFACTS</key><string>$ARTIFACTS</string>
<key>HEROES_RESUME_STATE</key><string>$STATE</string>
</dict>
</dict></plist>
PL
    launchctl bootstrap "$DOMAIN" "$PLIST" || { echo "the launch agent could not be loaded: $PLIST"; exit 1; }
    echo "installed $LABEL: $HERE/resume_campaign.sh runs at every login, and once now; output in $STATE/resume_agent.log"
    exit 0 ;;
  --remove)
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "removed $LABEL"
    exit 0 ;;
  --dry) DRY=1 ;;
  '') DRY=0 ;;
  *) echo "usage: resume_campaign.sh [--dry | --install | --remove]"; exit 2 ;;
esac

mkdir -p "$STATE"
note() { echo "$(date '+%F %T') $*" | tee -a "$STATE/resume.log"; }
running() {
  launchctl list | awk -F'\t' -v label="local.heroes.$1" '$3 == label && $1 != "-" { found = 1 } END { exit !found }'
}
on_battery() { pmset -g batt 2>/dev/null | head -1 | grep -q "Battery Power"; }

if on_battery && [ "${HEROES_RESUME_ON_BATTERY:-0}" != 1 ]; then
  if [ "$DRY" = 1 ]; then
    note "dry run: on battery power; it would wait for mains power before starting anything"
  else
    note "on battery power: nothing is started; waiting for mains power"
    waited=0
    while on_battery; do
      if [ "$waited" -ge "$WAIT" ]; then note "still on battery after $waited seconds: nothing started"; exit 0; fi
      sleep 60
      waited=$((waited + 60))
    done
    note "mains power after $waited seconds"
  fi
fi

status=0
if [ -f "$STATE/active.txt" ]; then
  while IFS= read -r name || [ -n "$name" ]; do
    case "$name" in ''|'#'*) continue ;; esac
    if [ ! -f "$STAGES/$name/spec.json" ]; then note "stage $name: not prepared; skipped"; continue; fi
    if [ "$DRY" = 1 ]; then
      out=$("$PYTHON" "$HERE/stage.py" resume "$STAGES/$name" --dry 2>&1 < /dev/null) || status=1
    else
      out=$("$PYTHON" "$HERE/stage.py" resume "$STAGES/$name" 2>&1 < /dev/null) || status=1
    fi
    printf '%s\n' "$out" | tee -a "$STATE/resume.log"
  done < "$STATE/active.txt"
fi
if [ -f "$STATE/active_jobs.txt" ]; then
  while IFS= read -r label || [ -n "$label" ]; do
    case "$label" in ''|'#'*) continue ;; esac
    plist=$ARTIFACTS/launchd/local.heroes.$label.plist
    if [ ! -f "$plist" ]; then note "job $label: no launcher files; skipped"; continue; fi
    log=$(/usr/libexec/PlistBuddy -c 'Print :StandardOutPath' "$plist" 2>/dev/null)
    if [ -z "$log" ]; then note "job $label: its launcher file names no log; skipped"; status=1; continue; fi
    if grep -q "^LAUNCHD-RUN-EXIT " "$log" 2>/dev/null; then
      note "job $label: ended by itself ($(grep "^LAUNCHD-RUN-EXIT " "$log" | tail -1))"
    elif running "$label"; then
      note "job $label: running"
    elif [ "$DRY" = 1 ]; then
      note "dry run: would start local.heroes.$label again (log $log)"
    else
      launchctl bootout "$DOMAIN/local.heroes.$label" 2>/dev/null || true
      if launchctl bootstrap "$DOMAIN" "$plist" < /dev/null 2>/dev/null \
          || { sleep 2; launchctl bootstrap "$DOMAIN" "$plist" < /dev/null; }; then
        note "job $label: started again (log $log)"
      else
        note "job $label: could not be started"
        status=1
      fi
    fi
  done < "$STATE/active_jobs.txt"
fi
exit $status
