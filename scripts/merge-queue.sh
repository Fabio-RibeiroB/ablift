#!/usr/bin/env bash
# Serial merge queue: for each PR in order, sync it with main, let CI run on
# the combined code, and squash-merge only when the required checks are green.
# Run from a clone of <owner/repo>.
# Usage: scripts/merge-queue.sh <owner/repo> <pr>[@<reviewed-sha>] ...
# With @sha, a PR is skipped if its own changed lines differ from the reviewed
# commit's; a rebase by the author or our own sync with main is fine.
# Auto-merge is only ever enabled while the PR is in the queue; every non-merged
# exit disables it again.
set -u
repo=$1; shift
log() { echo "[$(date +%H:%M)] $*"; }
view() { gh pr view "$1" -R "$repo" --json state,mergeStateStatus,headRefOid --jq '"\(.state) \(.mergeStateStatus) \(.headRefOid)"'; }
# The PR's own added and removed lines, order-independent, so a rebase that
# only moves context keeps the same fingerprint.
fingerprint() {
  git diff "$(git merge-base origin/main "$1")" "$1" | grep -E '^[-+]' | grep -vE '^(\+\+\+|---) ' | sort | sha1sum
}
git_sync() {
  local branch dir rc
  branch=$(gh pr view "$1" -R "$repo" --json headRefName --jq .headRefName)
  dir=$(mktemp -d) || return 1
  git fetch -q origin main "$branch" &&
    git worktree add -q --detach "$dir" "origin/$branch" &&
    git -C "$dir" merge -q --no-edit origin/main &&
    git -C "$dir" push -q origin "HEAD:$branch"
  rc=$?
  git worktree remove --force "$dir" >/dev/null 2>&1
  return $rc
}
bail() { gh pr merge "$1" -R "$repo" --disable-auto >/dev/null 2>&1; log "#$1 $2, skipped"; }

for item in "$@"; do
  n=${item%@*}; want=""; [[ $item == *@* ]] && want=${item#*@}
  log "#$n enter queue"
  ok=""
  for _ in $(seq 1 90); do   # up to ~90 min per PR
    read -r state mss head < <(view "$n")
    if [[ -n $want && $head != $want* ]]; then
      # A rebase onto a moved main keeps the PR's own changed lines; only skip
      # when those lines differ from the reviewed version.
      git fetch -q origin main "+refs/pull/$n/head:refs/mq/$n" 2>/dev/null
      if [[ $(fingerprint "$want") == $(fingerprint "refs/mq/$n") ]]; then
        log "#$n rebased by author, same changes as reviewed"; want=$head
      else
        bail "$n" "changes differ from review ($head)"; continue 2
      fi
    fi
    case "$state/$mss" in
      MERGED/*) log "#$n MERGED"; ok=1; break ;;
      CLOSED/*) bail "$n" "closed"; continue 2 ;;
      */DIRTY)  bail "$n" "CONFLICT with main (needs rebase)"; continue 2 ;;
      */BEHIND)
        # update-branch needs the token's `workflow` scope when the PR edits
        # .github/workflows; fall back to a local merge pushed over git then.
        if gh pr update-branch "$n" -R "$repo" >/dev/null 2>&1 || git_sync "$n"; then
          sleep 15; want=$(view "$n" | cut -d' ' -f3); log "#$n synced with main, CI re-running"
        else
          bail "$n" "could not sync with main"; continue 2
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
