set -euo pipefail
shard=$1; x=$PWD/verify/exam
export FREEZE=ab107e720a193771ba6e073a3d722b0e9cd66753
source verify/history/setup.sh
git add -A
agent() { cargo test --locked -p rig-harness --lib --no-run --message-format=json 2>"$EVIDENCE/build.log" | jq -r 'select(.executable!=null and .target.name=="rig_harness")|.executable' | tail -1; }
build() {
    cargo build --locked -p rig -p rig-workspaces --no-default-features --features rig/cli --bins 2>"$EVIDENCE/build.log" || return 1
    local a; a=$(agent); test -x "$a" || return 1; cp "$a" target/debug/agent
}
build; mkdir "$RUNNER_TEMP/clean"; cp target/debug/{rig,rig-hold,agent} "$RUNNER_TEMP/clean/"
export DISK=$(mktemp -d /tmp/d.XXXXXXXX)
sudo mount -t tmpfs -o "size=8m,nr_inodes=1024,mode=0700,uid=$(id -u),gid=$(id -g),nodev,nosuid" tmpfs "$DISK"
python3 -u "$x/exam.py" clean all "$RUNNER_TEMP/clean" "$EVIDENCE/clean.json"
awk -F'\t' -v s="$shard" 'NR%6==s' "$x/draw.tsv" > "$EVIDENCE/order"
while IFS=$'\t' read -r k rest; do
    git apply "$x/$k.patch"
    if build </dev/null; then
        timeout -k 10s 25m python3 -u "$x/exam.py" fault "$k" "$RUNNER_TEMP/clean" "$EVIDENCE/model.jsonl" "$EVIDENCE/clean.json" </dev/null || echo "$k" >> "$EVIDENCE/stopped"
    else echo "$k" >> "$EVIDENCE/unbuilt"; cp "$EVIDENCE/build.log" "$EVIDENCE/$k-build.log"; fi
    git apply -R "$x/$k.patch"; git diff --exit-code
done < "$EVIDENCE/order"
