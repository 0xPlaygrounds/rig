#!/bin/sh
set -eu
cd "$(dirname "$0")/www"
exec python3 - "${PORT:-8080}" <<'PY'
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import sys

class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript",
    }

with ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler) as server:
    print(f"Serving at http://127.0.0.1:{server.server_port}", flush=True)
    server.serve_forever()
PY
