#!/usr/bin/env bash
# Calibration Gate Mutant Harness for M1–M12 (CI Wave 2).
#
# Applies each single-line mutant in a manifest one at a time, runs its
# targeted `cargo nextest` command, asserts the mutant is KILLED, restores the
# mutated file via `git checkout -- <file>`, and fails CI unless all expected
# mutants (default 12/12) are killed with zero survivors and zero harness/build
# errors.
#
# Manifest formats supported:
#   - TSV (default: scripts/m1_mutants.manifest.tsv):
#       5 tab-separated columns per non-empty, non-# line:
#       id<TAB>file<TAB>pattern<TAB>replacement<TAB>targeted_nextest_cmd
#   - JSON (*.json):
#       array of objects with keys:
#       id, file, pattern, replacement, targeted_nextest_cmd

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

MANIFEST="scripts/m1_mutants.manifest.tsv"
EXPECTED=12
DRY_RUN=0
ALLOW_DIRTY=0
ACCEPT_NONZERO=0
ONLY_ID=""
KEEP_LOGS=""

usage() {
  cat <<'EOF'
Usage: scripts/calibrate_m1_mutants.sh [options] [manifest_path]

Options:
  --manifest <path>    Path to TSV or JSON mutant manifest
                       (default: scripts/m1_mutants.manifest.tsv)
  --expected <N>       Exact number of killed mutants required (default: 12)
  --only <id>          Run only the single mutant matching <id> (sets --expected 1)
  --dry-run            Validate manifest, target files, and unique pattern matches
                       without running cargo nextest
  --keep-logs <dir>    Directory to store per-mutant command output logs
  --allow-dirty        Allow running when manifest target files have local edits
  --accept-nonzero     Treat any non-zero exit code as KILLED (by default only
                       cargo-nextest exit code 100 counts as KILLED, so compile
                       errors (101) and empty filters (104) cannot fake kills)
  -h, --help           Show this help text
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --manifest)
      MANIFEST="${2:?missing value for --manifest}"
      shift 2
      ;;
    --expected)
      EXPECTED="${2:?missing value for --expected}"
      shift 2
      ;;
    --only)
      ONLY_ID="${2:?missing value for --only}"
      EXPECTED=1
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --keep-logs)
      KEEP_LOGS="${2:?missing value for --keep-logs}"
      shift 2
      ;;
    --allow-dirty)
      ALLOW_DIRTY=1
      shift
      ;;
    --accept-nonzero)
      ACCEPT_NONZERO=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      MANIFEST="$1"
      shift
      ;;
  esac
done

if [[ ! -f "$MANIFEST" ]]; then
  echo "error: manifest not found: $MANIFEST" >&2
  exit 2
fi

if [[ -n "$KEEP_LOGS" ]]; then
  mkdir -p "$KEEP_LOGS"
fi

ACTIVE_FILE=""
cleanup() {
  if [[ -n "$ACTIVE_FILE" ]]; then
    echo "[cleanup] restoring $ACTIVE_FILE" >&2
    git checkout -- "$ACTIVE_FILE" || true
    ACTIVE_FILE=""
  fi
}
trap cleanup EXIT INT TERM

# Parse manifest (TSV or JSON) into NUL-delimited 5-tuples via python3 so
# tabs, spaces, quotes, and regex metacharacters in patterns/commands survive intact.
PARSED_FILE="$(mktemp)"
trap 'rm -f "$PARSED_FILE"; cleanup' EXIT INT TERM

python3 - "$MANIFEST" "$ONLY_ID" "$PARSED_FILE" <<'PY'
import json
import pathlib
import sys

manifest_path = pathlib.Path(sys.argv[1])
only_id = sys.argv[2]
out_path = pathlib.Path(sys.argv[3])

rows = []
if manifest_path.suffix == ".json":
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        sys.exit("error: JSON manifest must be an array of mutant objects")
    for idx, item in enumerate(data, 1):
        for key in ("id", "file", "pattern", "replacement", "targeted_nextest_cmd"):
            if key not in item or not isinstance(item[key], str):
                sys.exit(f"error: JSON manifest item {idx} missing string key {key!r}")
        rows.append((
            item["id"],
            item["file"],
            item["pattern"],
            item["replacement"],
            item["targeted_nextest_cmd"],
        ))
else:
    for lineno, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = raw.split("\t")
        if len(parts) != 5:
            sys.exit(
                f"error: {manifest_path}:{lineno}: expected 5 tab-separated columns "
                f"(id, file, pattern, replacement, targeted_nextest_cmd), got {len(parts)}"
            )
        rows.append(tuple(parts))

if only_id:
    rows = [r for r in rows if r[0] == only_id]
    if not rows:
        sys.exit(f"error: mutant id {only_id!r} not found in {manifest_path}")

seen = set()
with out_path.open("wb") as fh:
    for row in rows:
        mid = row[0]
        if mid in seen:
            sys.exit(f"error: duplicate mutant id {mid!r} in {manifest_path}")
        seen.add(mid)
        for field in row:
            fh.write(field.encode("utf-8"))
            fh.write(b"\x00")
PY

# Load NUL-delimited fields into bash arrays.
IDS=()
FILES=()
PATTERNS=()
REPLACEMENTS=()
CMDS=()

while IFS= read -r -d '' mid \
   && IFS= read -r -d '' mfile \
   && IFS= read -r -d '' mpat \
   && IFS= read -r -d '' mrep \
   && IFS= read -r -d '' mcmd; do
  IDS+=("$mid")
  FILES+=("$mfile")
  PATTERNS+=("$mpat")
  REPLACEMENTS+=("$mrep")
  CMDS+=("$mcmd")
done < "$PARSED_FILE"

TOTAL="${#IDS[@]}"
if [[ "$TOTAL" -eq 0 ]]; then
  echo "error: manifest contains zero mutants: $MANIFEST" >&2
  exit 2
fi

if [[ "$DRY_RUN" -eq 0 && "$ALLOW_DIRTY" -eq 0 ]]; then
  for mfile in "${FILES[@]}"; do
    if [[ ! -f "$mfile" ]]; then
      echo "error: target file does not exist: $mfile" >&2
      exit 2
    fi
    if ! git diff --quiet -- "$mfile"; then
      echo "error: refusing to mutate dirty file (pass --allow-dirty to override): $mfile" >&2
      exit 2
    fi
  done
fi

apply_mutant() {
  local target_file="$1"
  local pattern="$2"
  local replacement="$3"
  local dry="$4"
  python3 - "$target_file" "$pattern" "$replacement" "$dry" <<'PY'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
pattern = sys.argv[2]
replacement = sys.argv[3]
dry = sys.argv[4] == "1"

if not path.is_file():
    sys.exit(f"target file not found: {path}")
if not pattern:
    sys.exit("empty pattern is forbidden")
if pattern == replacement:
    sys.exit("pattern and replacement are identical (no-op mutant)")

text = path.read_text(encoding="utf-8")
count = text.count(pattern)
if count == 0:
    sys.exit(f"pattern not found in {path}: {pattern!r}")
if count > 1:
    sys.exit(f"pattern matched {count} times in {path} (must match exactly once): {pattern!r}")

if not dry:
    mutated = text.replace(pattern, replacement, 1)
    path.write_text(mutated, encoding="utf-8")
PY
}

KILLED=0
SURVIVED=0
ERRORS=0
RESULTS=()

echo "=== M1 Calibration Gate Mutant Runner ==="
echo "Manifest : $MANIFEST ($TOTAL mutants, required kills: $EXPECTED)"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Mode     : DRY-RUN (validating unique single-line matches only)"
fi
echo ""

for i in "${!IDS[@]}"; do
  mid="${IDS[$i]}"
  mfile="${FILES[$i]}"
  mpat="${PATTERNS[$i]}"
  mrep="${REPLACEMENTS[$i]}"
  mcmd="${CMDS[$i]}"

  if [[ "$DRY_RUN" -eq 1 ]]; then
    if err_msg="$(apply_mutant "$mfile" "$mpat" "$mrep" 1 2>&1)"; then
      echo "[VALID]    $mid  ($mfile)"
      KILLED=$((KILLED + 1))
      RESULTS+=("VALID|$mid|$mfile|ok")
    else
      echo "[INVALID]  $mid  ($mfile): $err_msg"
      ERRORS=$((ERRORS + 1))
      RESULTS+=("INVALID|$mid|$mfile|$err_msg")
    fi
    continue
  fi

  echo "--- [$mid] mutating $mfile ---"
  if ! err_msg="$(apply_mutant "$mfile" "$mpat" "$mrep" 0 2>&1)"; then
    echo "[ERROR]    $mid: failed to apply mutant: $err_msg"
    ERRORS=$((ERRORS + 1))
    RESULTS+=("ERROR|$mid|$mfile|$err_msg")
    continue
  fi
  ACTIVE_FILE="$mfile"

  log_path=""
  if [[ -n "$KEEP_LOGS" ]]; then
    log_path="$KEEP_LOGS/${mid}.log"
  else
    log_path="$(mktemp)"
  fi

  set +e
  bash -c "$mcmd" >"$log_path" 2>&1
  rc=$?
  set -e

  git checkout -- "$mfile"
  ACTIVE_FILE=""

  if [[ "$rc" -eq 0 ]]; then
    echo "[SURVIVED] $mid  (exit 0 — test suite failed to kill mutant!)"
    tail -n 20 "$log_path" >&2 || true
    SURVIVED=$((SURVIVED + 1))
    RESULTS+=("SURVIVED|$mid|$mfile|exit 0")
  elif [[ "$rc" -eq 100 ]] || [[ "$ACCEPT_NONZERO" -eq 1 && "$rc" -ne 0 ]]; then
    echo "[KILLED]   $mid  (exit $rc)"
    KILLED=$((KILLED + 1))
    RESULTS+=("KILLED|$mid|$mfile|exit $rc")
  elif [[ "$rc" -eq 104 ]]; then
    echo "[ERROR]    $mid  (exit 104 — nextest matched ZERO tests; refusing false kill)"
    tail -n 20 "$log_path" >&2 || true
    ERRORS=$((ERRORS + 1))
    RESULTS+=("ERROR|$mid|$mfile|no tests matched (exit 104)")
  else
    echo "[ERROR]    $mid  (exit $rc — compile/harness error, NOT a valid test kill)"
    tail -n 30 "$log_path" >&2 || true
    ERRORS=$((ERRORS + 1))
    RESULTS+=("ERROR|$mid|$mfile|build/harness error (exit $rc)")
  fi

  if [[ -z "$KEEP_LOGS" ]]; then
    rm -f "$log_path"
  fi
done

echo ""
echo "=== Calibration Gate Summary ==="
printf "%-10s %-6s %-48s %s\n" "STATUS" "ID" "FILE" "DETAIL"
for row in "${RESULTS[@]}"; do
  IFS='|' read -r st mid mfile detail <<< "$row"
  printf "%-10s %-6s %-48s %s\n" "$st" "$mid" "$mfile" "$detail"
done
echo ""

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry-run valid: $KILLED / $TOTAL (errors: $ERRORS)"
  if [[ "$ERRORS" -ne 0 || "$KILLED" -ne "$EXPECTED" ]]; then
    exit 1
  fi
  exit 0
fi

echo "Killed: $KILLED / $EXPECTED (survived: $SURVIVED, errors: $ERRORS, total: $TOTAL)"
if [[ "$KILLED" -ne "$EXPECTED" || "$SURVIVED" -ne 0 || "$ERRORS" -ne 0 || "$TOTAL" -ne "$EXPECTED" ]]; then
  echo "FAIL: Calibration gate requires $EXPECTED/$EXPECTED mutants KILLED with 0 survivors and 0 errors." >&2
  exit 1
fi
echo "PASS: Calibration gate achieved $KILLED/$EXPECTED killed mutants."
