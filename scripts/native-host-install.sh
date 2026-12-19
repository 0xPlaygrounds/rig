#!/usr/bin/env bash
# Install a headless Native Rig host (launcher + headless agent build + host key)
# without TUI, graphics, or audio dependencies (unless --attach is passed).
#
# Supports both default installs (~/.rig, ~/.cargo/bin) and isolated side-by-side
# installs (e.g. --source ~/native-rig/src --home ~/native-rig/home --bin-dir ~/native-rig/bin --out-dir ~/native-rig/out).
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DEFAULT_SOURCE=$(cd -- "$SCRIPT_DIR/.." && pwd)

RIG_SOURCE=${RIG_SOURCE:-$DEFAULT_SOURCE}
RIG_HOME=${RIG_HOME:-$HOME/.rig}
RIG_BIN_DIR=${RIG_BIN_DIR:-$HOME/.cargo/bin}
RIG_OUT_DIR=${RIG_OUT_DIR:-}
RIG_JOBS=${CARGO_BUILD_JOBS:-}
ALIAS=${RIG_HOST_ALIAS:-}
WITH_ATTACH=0
FORCE_SETTINGS=0
START_GATEWAY=0
DETACHED=0
PROJECTS=()

usage() {
  cat <<'EOF'
Usage: scripts/native-host-install.sh [OPTIONS]

Build and install a headless Native Rig host on a Linux VM or Coder pod.

Options:
  --source DIR        Path to the Rig git checkout (default: repo root or $RIG_SOURCE)
  --home DIR          RIG_HOME directory (default: $RIG_HOME or ~/.rig)
  --bin-dir DIR       Directory to install the `rig` launcher (default: $RIG_BIN_DIR or ~/.cargo/bin)
  --out-dir DIR       Keep Cargo target/ and tmp/ under DIR (recommended for side-by-side installs)
  --jobs N            Parallel cargo build jobs (default: $CARGO_BUILD_JOBS or cargo default)
  --alias NAME        Suggested alias for the laptop pairing line (default: short hostname)
  --attach            Also enable rig_attach::AttachPlugin (local terminal attach; adds ratatui)
  --project DIR       Allowed project directory for remote `:new` (repeatable)
  --start             Start the detached gateway (`rig host start`) after installation
  --detached          Pass `--detached` to `rig host start` (skip systemd --user probe)
  --force-settings    Overwrite an existing $RIG_HOME/settings.toml
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source)
      RIG_SOURCE=${2:?--source requires a directory}
      shift 2
      ;;
    --home)
      RIG_HOME=${2:?--home requires a directory}
      shift 2
      ;;
    --bin-dir)
      RIG_BIN_DIR=${2:?--bin-dir requires a directory}
      shift 2
      ;;
    --out-dir)
      RIG_OUT_DIR=${2:?--out-dir requires a directory}
      shift 2
      ;;
    --jobs)
      RIG_JOBS=${2:?--jobs requires a number}
      shift 2
      ;;
    --alias)
      ALIAS=${2:?--alias requires a name}
      shift 2
      ;;
    --attach)
      WITH_ATTACH=1
      shift
      ;;
    --project)
      PROJECTS+=("${2:?--project requires a directory}")
      shift 2
      ;;
    --start)
      START_GATEWAY=1
      shift
      ;;
    --detached)
      DETACHED=1
      shift
      ;;
    --force-settings)
      FORCE_SETTINGS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -d "$HOME/.cargo/bin" ]]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo not found on PATH (install rustup or add ~/.cargo/bin to PATH)" >&2
  exit 1
fi

if [[ ! -f "$RIG_SOURCE/crates/rig-harness/Cargo.toml" ]]; then
  echo "error: $RIG_SOURCE is not a Rig checkout (missing crates/rig-harness/Cargo.toml)" >&2
  exit 1
fi

RIG_SOURCE=$(cd -- "$RIG_SOURCE" && pwd)
mkdir -p "$RIG_HOME" "$RIG_BIN_DIR"
chmod 700 "$RIG_HOME"
RIG_HOME=$(cd -- "$RIG_HOME" && pwd)
RIG_BIN_DIR=$(cd -- "$RIG_BIN_DIR" && pwd)

if [[ -n "$RIG_OUT_DIR" ]]; then
  mkdir -p "$RIG_OUT_DIR/target" "$RIG_OUT_DIR/agent-target" "$RIG_OUT_DIR/tmp"
  RIG_OUT_DIR=$(cd -- "$RIG_OUT_DIR" && pwd)
  LAUNCHER_TARGET_DIR="$RIG_OUT_DIR/target"
  LAUNCHER_TMPDIR="$RIG_OUT_DIR/tmp"
  # Point $RIG_HOME/target at $RIG_OUT_DIR/agent-target so future `rig` calls
  # reuse the warm agent build cache without needing CARGO_TARGET_DIR set.
  if [[ ! -e "$RIG_HOME/target" && ! -L "$RIG_HOME/target" ]]; then
    ln -s "$RIG_OUT_DIR/agent-target" "$RIG_HOME/target"
  fi
else
  LAUNCHER_TARGET_DIR=${CARGO_TARGET_DIR:-$RIG_SOURCE/target}
  LAUNCHER_TMPDIR=${TMPDIR:-}
fi

if [[ -n "$RIG_JOBS" ]]; then
  export CARGO_BUILD_JOBS="$RIG_JOBS"
fi

export RIG_SOURCE
export RIG_HOME

RIG_BIN="$RIG_BIN_DIR/rig"

echo "==> Building rig launcher in $RIG_SOURCE"
(
  cd "$RIG_SOURCE"
  if [[ -n "$LAUNCHER_TMPDIR" ]]; then
    CARGO_TARGET_DIR="$LAUNCHER_TARGET_DIR" TMPDIR="$LAUNCHER_TMPDIR" \
      cargo build --locked --bin rig --no-default-features --features cli
  else
    CARGO_TARGET_DIR="$LAUNCHER_TARGET_DIR" \
      cargo build --locked --bin rig --no-default-features --features cli
  fi
)

TMP_BIN="$RIG_BIN_DIR/.rig.install.$$"
cp "$LAUNCHER_TARGET_DIR/debug/rig" "$TMP_BIN"
chmod 755 "$TMP_BIN"
mv -f "$TMP_BIN" "$RIG_BIN"
echo "==> Installed launcher: $RIG_BIN"

SETTINGS="$RIG_HOME/settings.toml"
if [[ ! -e "$SETTINGS" || "$FORCE_SETTINGS" -eq 1 ]]; then
  {
    printf '# Headless Native Rig host profile (no TUI, graphics, or audio dependencies).\n'
    printf '[plugins]\n'
    printf 'disable = ["rig_tui::TuiPlugin"]\n'
    printf 'enable = [\n'
    printf '  "rig_owner::OwnerPlugin",\n'
    printf '  "rig_native_host::HostPlugin",\n'
    printf '  "rig_bridge::BridgePlugin",\n'
    printf '  "rig_basics::subagents::SubagentsPlugin",\n'
    if [[ "$WITH_ATTACH" -eq 1 ]]; then
      printf '  "rig_attach::AttachPlugin",\n'
    fi
    printf ']\n'
  } > "$SETTINGS"
  echo "==> Wrote headless host settings: $SETTINGS"
else
  echo "==> Keeping existing settings: $SETTINGS (pass --force-settings to overwrite)"
fi

echo "==> Building headless Rig agent (RIG_HOME=$RIG_HOME)"
env -u CARGO_TARGET_DIR "$RIG_BIN" build

HOST_KEY=$(env -u CARGO_TARGET_DIR "$RIG_BIN" host init)

if [[ -z "$ALIAS" ]]; then
  RAW_HOST=$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo "remote")
  ALIAS=$(printf '%s' "$RAW_HOST" | tr -cd 'A-Za-z0-9_-' | cut -c1-32)
  if [[ -z "$ALIAS" || "$ALIAS" == "local" ]]; then
    ALIAS="remote"
  fi
fi

# Build a shell prefix for commands on this host (empty for default ~/.rig + PATH install).
HOST_CMD="$RIG_BIN"
DEFAULT_HOME="$HOME/.rig"
if [[ "$RIG_HOME" != "$DEFAULT_HOME" ]]; then
  HOST_CMD="RIG_HOME=$(printf '%q' "$RIG_HOME") RIG_SOURCE=$(printf '%q' "$RIG_SOURCE") $(printf '%q' "$RIG_BIN")"
elif [[ ":$PATH:" == *":$RIG_BIN_DIR:"* ]]; then
  HOST_CMD="rig"
else
  HOST_CMD="$(printf '%q' "$RIG_BIN")"
fi

START_ARGS=()
if [[ "$DETACHED" -eq 1 ]]; then
  START_ARGS+=(--detached)
fi
for p in "${PROJECTS[@]}"; do
  mkdir -p "$p"
  START_ARGS+=(--project "$p")
done

if [[ "$START_GATEWAY" -eq 1 ]]; then
  echo "==> Starting detached host gateway"
  env -u CARGO_TARGET_DIR "$RIG_BIN" host start "${START_ARGS[@]}"
fi

PROJECT_HINT=""
if [[ ${#PROJECTS[@]} -gt 0 ]]; then
  for p in "${PROJECTS[@]}"; do
    PROJECT_HINT+=" --project $(printf '%q' "$p")"
  done
else
  PROJECT_HINT=" --project /path/to/your/workspace"
fi

echo
echo "Native Rig host ready."
echo "  host key: $HOST_KEY"
echo "  rig home: $RIG_HOME"
echo "  launcher: $RIG_BIN"
echo
echo "1. On your laptop, run:"
echo "     rig host pair $ALIAS $HOST_KEY"
echo
echo "2. Paste the \`rig host allow ...\` line it prints back on this host:"
if [[ "$HOST_CMD" != "rig" ]]; then
  echo "     $HOST_CMD host allow <LAPTOP_KEY> laptop"
else
  echo "     rig host allow <LAPTOP_KEY> laptop"
fi
echo
if [[ "$START_GATEWAY" -eq 0 ]]; then
  echo "3. Start the detached gateway (survives SSH logout):"
  echo "     $HOST_CMD host start$PROJECT_HINT"
  echo
  echo "   Check status or stop later:"
else
  echo "3. Check status or stop later:"
fi
echo "     $HOST_CMD host status"
echo "     $HOST_CMD host stop"
