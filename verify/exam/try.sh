# Which earlier patches still apply, unchanged, to the exam revision. Args: product tree, output list.
set -eu
v=$(cd "$(dirname "$0")/.." && pwd)
cd "$1"
for p in "$v"/held/h*.patch "$v"/next/[jk]*.patch; do
  k=$(basename "$p" .patch)
  if git apply --check "$p" 2>/dev/null; then echo "$k same"; else echo "$k stale"; fi
done
