#!/bin/sh
set -eu
cd "$(dirname "$0")/www"
exec python3 - "${PORT:-8080}" <<'PY'
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
import sys

HOST_CSP = (
    "default-src 'none'; "
    "script-src 'self' 'wasm-unsafe-eval'; "
    "connect-src 'self'; "
    "style-src 'self'; "
    "frame-src 'self'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'none'"
)
SANDBOX_FRAME_CSP = "frame-ancestors 'self'"
SANDBOX_FILE = os.path.realpath("sandbox.html")

class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript",
    }

    def end_headers(self):
        # The policy follows the file served, not how the URL spells it: only
        # the sandbox document is framed with its own policy, and every other
        # response, whatever path reached it, gets the host's.
        served = os.path.realpath(self.translate_path(self.path))
        if served == SANDBOX_FILE:
            self.send_header("Content-Security-Policy", SANDBOX_FRAME_CSP)
        else:
            self.send_header("Content-Security-Policy", HOST_CSP)
        super().end_headers()

with ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler) as server:
    print(f"Serving at http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()
PY
