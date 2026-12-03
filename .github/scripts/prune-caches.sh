#!/usr/bin/env bash

# Deletes the main-branch Actions cache entries the gate of this run no longer
# uses. A rust-cache key is `<family>-<toolchain hash>-<manifest hash>`, and
# every job that restores one prints it under `Cache Key:`, so the keys this
# run used are read from its own job logs. In a family this run used, every
# other entry goes, but only once the used key is on main (a revert that hit an
# older generation keeps it). When the gate succeeded, every caching job ran,
# so a family no job used has been retired, and its entries go too.
#
# Needs GH_TOKEN (actions: write), REPO, RUN_ID, RUN_ATTEMPT and GATE_RESULT
# (the result of the gate's reusable-workflow job).

set -euo pipefail

: "${REPO:?}" "${RUN_ID:?}" "${RUN_ATTEMPT:?}" "${GATE_RESULT:?}"

declare -A used=()
jobs=$(gh api --paginate "repos/$REPO/actions/runs/$RUN_ID/attempts/$RUN_ATTEMPT/jobs?per_page=100" \
  --jq '.jobs[] | select(.name | startswith("run-ci / ")) | .id')
for job in $jobs; do
  # curl, not `gh api`: gh refuses to print logs with terminal escapes.
  if ! log=$(curl -fsSL -H "Authorization: Bearer $GH_TOKEN" \
    "https://api.github.com/repos/$REPO/actions/jobs/$job/logs"); then
    echo "no log for job $job"
    continue
  fi
  key=$(grep -A1 'Cache Key:' <<< "$log" | grep -oE 'v0-rust-[A-Za-z0-9_.-]+' | head -1 || true)
  if [ -n "$key" ]; then
    used[${key%-*-*}]=$key
  fi
done

if [ "${#used[@]}" -eq 0 ]; then
  echo "::error::no job of run $RUN_ID logged a cache key; deleting nothing"
  exit 1
fi
for family in "${!used[@]}"; do
  echo "used: ${used[$family]}"
done

entries=$(gh api --paginate "repos/$REPO/actions/caches?ref=refs/heads/main&per_page=100" \
  --jq '.actions_caches[] | "\(.id) \(.key)"')
declare -A present=()
while read -r id key; do
  if [ -n "$id" ]; then
    present[$key]=1
  fi
done <<< "$entries"

while read -r id key; do
  [ -n "$id" ] || continue
  family=${key%-*-*}
  current=${used[$family]:-}
  if [ -n "$current" ]; then
    if [ "$key" = "$current" ] || [ -z "${present[$current]:-}" ]; then
      continue
    fi
    echo "deleting $key (this gate used $current)"
  elif [ "$GATE_RESULT" = success ]; then
    echo "deleting $key (no job of the gate uses $family)"
  else
    continue
  fi
  # Eviction may have removed the entry since the listing; any other failure,
  # such as a missing permission, fails the job.
  if ! gh api -X DELETE "repos/$REPO/actions/caches/$id"; then
    if gh api "repos/$REPO/actions/caches?ref=refs/heads/main&key=$key" \
      --jq '.actions_caches[].id' | grep -qx "$id"; then
      exit 1
    fi
    echo "already gone: $key"
  fi
done <<< "$entries"
