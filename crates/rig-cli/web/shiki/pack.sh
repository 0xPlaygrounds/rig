#!/bin/sh
# Makes ../shiki.pack from painter.js and the versions in package-lock.json. Needs npm and the net, and runs no script of any package.
# The pack is a line of JSON with the name and the length of each file, and then the files, each compressed.
set -eu
cd "$(dirname "$0")"
made=$(mktemp -d); trap 'rm -rf "$made" node_modules' EXIT
if [ -e package-lock.json ]; then npm ci --ignore-scripts --no-audit --no-fund; else npm install --ignore-scripts --no-audit --no-fund; fi
"$(ls node_modules/@esbuild/*/bin/esbuild | head -1)" painter.js --bundle --splitting --format=esm --minify --legal-comments=none --outdir="$made" --chunk-names='lang-[name]-[hash]' --log-level=warning
python3 - "$made" ../shiki.pack <<'PACK'
import gzip, json, sys
from pathlib import Path
files = [(it.name, gzip.compress(it.read_bytes(), 9, mtime=0)) for it in sorted(Path(sys.argv[1]).iterdir())]
of = ('shiki', '@shikijs/vscode-textmate', 'oniguruma-to-es', 'oniguruma-parser', 'regex')
terms = b'\n'.join(path.read_bytes() for it in of if (path := Path('node_modules', it, 'LICENSE')).exists())
files.append(('LICENSE', gzip.compress(terms, 9, mtime=0)))
Path(sys.argv[2]).write_bytes(json.dumps([[name, len(body)] for name, body in files]).encode() + b'\n' + b''.join(body for _, body in files))
PACK
ls -l ../shiki.pack
