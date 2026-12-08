#!/usr/bin/env bash
# Serial merge queue: for each PR in order, sync it with main, let CI run on
# the combined code, and squash-merge only when the required checks are green.
# Usage: scripts/merge-queue.sh <owner/repo> <pr>[@<reviewed-sha>] ...
# With @sha, a PR whose head moved since review (other than our own sync) is skipped.
# Auto-merge is only ever enabled while the PR is in the queue; every non-merged
# exit disables it again.
set -u
repo=$1; shift
log() { echo "[$(date +%H:%M)] $*"; }
view() { gh pr view "$1" -R "$repo" --json state,mergeStateStatus,headRefOid --jq '"\(.state) \(.mergeStateStatus) \(.headRefOid)"'; }
bail() { gh pr merge "$1" -R "$repo" --disable-auto >/dev/null 2>&1; log "#$1 $2, skipped"; }

for item in "$@"; do
  n=${item%@*}; want=""; [[ $item == *@* ]] && want=${item#*@}
  log "#$n enter queue"
  ok=""
  for _ in $(seq 1 90); do   # up to ~90 min per PR
    read -r state mss head < <(view "$n")
    if [[ -n $want && $head != $want* ]]; then bail "$n" "new commits since review ($head)"; continue 2; fi
    case "$state/$mss" in
      MERGED/*) log "#$n MERGED"; ok=1; break ;;
      CLOSED/*) bail "$n" "closed"; continue 2 ;;
      */DIRTY)  bail "$n" "CONFLICT with main (needs rebase)"; continue 2 ;;
      */BEHIND)
        if gh pr update-branch "$n" -R "$repo" >/dev/null 2>&1; then
          sleep 15; want=$(view "$n" | cut -d' ' -f3); log "#$n synced with main, CI re-running"
        fi ;;
      */CLEAN)
        gh pr merge "$n" -R "$repo" --squash --delete-branch >/dev/null 2>&1 && { log "#$n MERGED"; ok=1; break; } ;;
      *)  # BLOCKED / UNSTABLE / UNKNOWN: checks still running
        gh pr merge "$n" -R "$repo" --auto --squash --delete-branch >/dev/null 2>&1 ;;
    esac
    if gh pr checks "$n" -R "$repo" --required --json bucket --jq '.[].bucket' 2>/dev/null | grep -q '^fail$'; then
      bail "$n" "required CI FAILED on combined code"; continue 2
    fi
    sleep 60
  done
  [[ -z $ok ]] && bail "$n" "timed out"
done
log "queue done"
