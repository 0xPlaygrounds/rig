#!/bin/sh
set -eu

: "${WORK:?WORK must be set}"
: "${TARGET:?TARGET must be set}"

if ! command -v curl >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then
  if [ -f /etc/debian_version ]; then
    apt-get update
    apt-get install -y --no-install-recommends curl ca-certificates python3
  elif [ -f /etc/alpine-release ]; then
    apk add --no-cache curl python3
  fi
fi

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1"
  else
    shasum -a 256 "$1"
  fi
}

clean_path=""
old_ifs=$IFS
IFS=:
for dir in $PATH; do
  [ -n "$dir" ] || continue
  if [ -x "$dir/cargo" ] || [ -x "$dir/rustc" ]; then
    continue
  fi
  clean_path="${clean_path:+${clean_path}:}${dir}"
done
IFS=$old_ifs
export PATH="$clean_path"
unset RIG_SOURCE || true

! command -v cargo >/dev/null 2>&1
! command -v rustc >/dev/null 2>&1

VERSION=$(tr -d '\r\n' < "$WORK/VERSION")
NEXT_VERSION="99.0.0"

mkdir -p "$WORK/srv/v${VERSION}" "$WORK/srv/v${NEXT_VERSION}" "$WORK/next-stage"
cp "$WORK/rig-${TARGET}.tar.gz" "$WORK/srv/v${VERSION}/rig-${TARGET}.tar.gz"
cp "$WORK/install.sh" "$WORK/srv/v${VERSION}/install.sh"
(
  cd "$WORK/srv/v${VERSION}"
  sha256_file "rig-${TARGET}.tar.gz" > SHA256SUMS
)

tar -xzf "$WORK/rig-${TARGET}.tar.gz" -C "$WORK/next-stage"
mv "$WORK/next-stage/libexec/rig/agent-${VERSION}" "$WORK/next-stage/libexec/rig/agent-${NEXT_VERSION}"
cat <<'EOF' > "$WORK/next-stage/bin/rig"
#!/bin/sh
case "${1:-}" in
  --version|-V) echo "rig 99.0.0" ;;
  build) exit 0 ;;
  *) exit 0 ;;
esac
EOF
chmod 0755 "$WORK/next-stage/bin/rig"
tar -C "$WORK/next-stage" -czf "$WORK/srv/v${NEXT_VERSION}/rig-${TARGET}.tar.gz" \
  bin/rig "libexec/rig/agent-${NEXT_VERSION}" LICENSE
cp "$WORK/install.sh" "$WORK/srv/v${NEXT_VERSION}/install.sh"
(
  cd "$WORK/srv/v${NEXT_VERSION}"
  sha256_file "rig-${TARGET}.tar.gz" > SHA256SUMS
)

printf 'v%s\n' "$VERSION" > "$WORK/srv/latest_tag"

python3 - "$WORK/srv" <<'PY' &
import http.server, os, sys

root = sys.argv[1]

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/releases/latest":
            with open(os.path.join(root, "latest_tag"), "r", encoding="utf-8") as fh:
                tag = fh.read().strip()
            port = self.server.server_port
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{port}/releases/tag/{tag}")
            self.end_headers()
            return
        if path.startswith("/releases/tag/"):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok\n")
            return
        latest_dl = "/releases/latest/download/"
        if path.startswith(latest_dl):
            asset = path[len(latest_dl):]
            with open(os.path.join(root, "latest_tag"), "r", encoding="utf-8") as fh:
                tag = fh.read().strip()
            port = self.server.server_port
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{port}/releases/download/{tag}/{asset}")
            self.end_headers()
            return
        prefix = "/releases/download/"
        if path.startswith(prefix):
            rel = path[len(prefix):]
            parts = rel.split("/", 1)
            if len(parts) == 2 and ".." not in parts[0] and ".." not in parts[1]:
                file_path = os.path.join(root, parts[0], parts[1])
                if os.path.isfile(file_path):
                    self.send_response(200)
                    self.end_headers()
                    with open(file_path, "rb") as fh:
                        self.wfile.write(fh.read())
                    return
        self.send_response(404)
        self.end_headers()

srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
with open(os.path.join(root, "port"), "w", encoding="utf-8") as fh:
    fh.write(str(srv.server_port))
srv.serve_forever()
PY
srv_pid=$!
trap 'kill "$srv_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' HUP TERM

tries=0
while [ ! -s "$WORK/srv/port" ]; do
  tries=$((tries + 1))
  [ "$tries" -lt 100 ] || { echo "http server did not start" >&2; exit 1; }
  sleep 0.1
done
port=$(cat "$WORK/srv/port")

export RIG_RELEASE_URL="http://127.0.0.1:${port}/releases"
export HOME="$WORK/home"
export RIG_HOME="$WORK/rig-home"
export SHELL="${SMOKE_SHELL:-/bin/zsh}"
smoke_rc="${SMOKE_RC:-.zshrc}"
mkdir -p "$HOME" "$RIG_HOME" "$WORK/proj"

curl -fsSL "${RIG_RELEASE_URL}/latest/download/install.sh" | sh -s -- --root "$WORK/prefix"
grep -F "$WORK/prefix/bin" "$HOME/$smoke_rc" >/dev/null
export PATH="$WORK/prefix/bin:$PATH"

ver_out=$(rig --version)
case "$ver_out" in
  "rig ${VERSION}"*) ;;
  *) echo "unexpected --version output: $ver_out" >&2; exit 1 ;;
esac

(cd "$WORK/proj" && rig build)
help_out=$(cd "$WORK/proj" && rig help)
printf '%s\n' "$help_out" | grep -q 'Usage: rig'

rig plugin enable rig_mcp_client::McpPlugin
(cd "$WORK/proj" && rig build)
(cd "$WORK/proj" && rig -p "/mcp")
[ ! -d "$RIG_HOME/target" ]

rig plugin disable rig_basics::telemetry::usage::UsagePlugin
(cd "$WORK/proj" && rig build)
normal_help=$(cd "$WORK/proj" && rig -p "/help" 2>&1)
! printf '%s\n' "$normal_help" | grep -q '/usage'
safe_help=$(cd "$WORK/proj" && rig --safe -p "/help" 2>&1)
printf '%s\n' "$safe_help" | grep -q '/usage'
rig plugin enable rig_basics::telemetry::usage::UsagePlugin

rig plugin enable rig_inspect::InspectPlugin
set +e
inspect_out=$(cd "$WORK/proj" && rig build 2>&1)
inspect_rc=$?
set -e
printf '%s\n' "$inspect_out"
[ "$inspect_rc" -ne 0 ]
printf '%s\n' "$inspect_out" | grep -qiE 'rust|rustup\.rs'
printf '%s\n' "$inspect_out" | grep -q 'rig_inspect::InspectPlugin'
python3 - "$WORK/proj" <<'PY'
import fcntl, os, pty, select, signal, struct, subprocess, sys, termios, time

proj = sys.argv[1]
master, slave = pty.openpty()
fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))

def setup_tty():
    os.setsid()
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)

env = os.environ.copy()
env.setdefault("TERM", "xterm-256color")
proc = subprocess.Popen(
    ["rig"],
    cwd=proj,
    stdin=slave,
    stdout=slave,
    stderr=slave,
    env=env,
    preexec_fn=setup_tty,
)
os.close(slave)

buf = []
deadline = time.time() + 15
found = False
while time.time() < deadline:
    r, _, _ = select.select([master], [], [], 0.1)
    if r:
        try:
            chunk = os.read(master, 4096).decode("utf-8", errors="replace")
        except OSError:
            break
        if chunk:
            buf.append(chunk)
    joined = "".join(buf)
    if "starting the previous build" in joined and "Ctrl+D quits" in joined:
        found = True
        break
    if proc.poll() is not None and not r:
        break

os.close(master)
try:
    os.killpg(proc.pid, signal.SIGTERM)
except ProcessLookupError:
    pass
try:
    proc.wait(timeout=10)
except subprocess.TimeoutExpired:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()
assert found, f"did not fall back to previous build (rc={proc.returncode}): {''.join(buf)}"
PY
rig plugin disable rig_inspect::InspectPlugin

rig plugin enable rig_acp::AcpPlugin
(cd "$WORK/proj" && rig build)
python3 - "$WORK/proj" <<'PY'
import json, subprocess, sys

proj = sys.argv[1]
proc = subprocess.Popen(
    ["rig", "acp"],
    cwd=proj,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)
init_req = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": 1,
        "info": {"name": "smoke", "version": "1"},
        "capabilities": {},
    },
}
proc.stdin.write(json.dumps(init_req) + "\n")
proc.stdin.flush()

init_resp = None
for line in proc.stdout:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        continue
    if msg.get("id") == 1:
        init_resp = msg
        break

assert init_resp is not None, f"no initialize response; stderr={proc.stderr.read()}"
assert init_resp.get("result", {}).get("protocolVersion") == 1, init_resp

new_req = {
    "jsonrpc": "2.0",
    "id": 2,
    "method": "session/new",
    "params": {"cwd": proj, "mcpServers": []},
}
proc.stdin.write(json.dumps(new_req) + "\n")
proc.stdin.flush()

new_resp = None
for line in proc.stdout:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        continue
    if msg.get("id") == 2:
        new_resp = msg
        break

assert new_resp is not None, f"no session/new response; stderr={proc.stderr.read()}"
assert isinstance(new_resp.get("result", {}).get("sessionId"), str), new_resp

proc.stdin.close()
rc = proc.wait(timeout=15)
stderr = proc.stderr.read()
assert rc == 0, f"rig acp exited {rc}: {stderr}"
PY

rig update
post_update_help=$(cd "$WORK/proj" && rig -p "/help" 2>&1)
printf '%s\n' "$post_update_help" | grep -q '/help'

printf 'v%s\n' "$NEXT_VERSION" > "$WORK/srv/latest_tag"
rig update
[ "$(rig --version)" = "rig ${NEXT_VERSION}" ]
[ -x "$WORK/prefix/libexec/rig/agent-${NEXT_VERSION}" ]
[ ! -e "$WORK/prefix/libexec/rig/agent-${VERSION}" ]
