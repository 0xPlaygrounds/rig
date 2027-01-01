set -euo pipefail
shard=$1; x=$PWD/verify/last
export FREEZE=ef7f61408b3506c41577b38cc027df584cd1a809 WINDOWS=1
export FIRST=1200000
source verify/history/setup.sh
git add -A
agent() { cargo test --locked -p rig-harness --lib --no-run --message-format=json 2>"$EVIDENCE/build.log" | jq -r 'select(.executable!=null and .target.name=="rig_harness")|.executable' | tail -1; }
build() {
    cargo build --locked -p rig -p rig-workspaces --no-default-features --features rig/cli --bins 2>"$EVIDENCE/build.log" || return 1
    cargo build --locked -p rig-computer-use --example life 2>>"$EVIDENCE/build.log" || return 1
    cp target/debug/examples/life target/debug/life
    local a; a=$(agent); test -x "$a" || return 1; cp "$a" target/debug/agent
}
build; mkdir "$RUNNER_TEMP/clean"; cp target/debug/{rig,rig-hold,agent,life} "$RUNNER_TEMP/clean/"
source "$FIXTURE/sway.sh"
export DISK=$(mktemp -d /tmp/d.XXXXXXXX)
sudo mount -t tmpfs -o "size=8m,nr_inodes=1024,mode=0700,uid=$(id -u),gid=$(id -g),nodev,nosuid" tmpfs "$DISK"
python3 -u "$x/../exam/exam.py" clean all "$RUNNER_TEMP/clean" "$EVIDENCE/clean.json"
awk -F'\t' -v s="$shard" '$1~/^W(17|23|24|25)$/ && NR%2==s' "$x/draw.tsv" > "$EVIDENCE/order"
while IFS=$'\t' read -r k rest; do
    git apply "$x/$k.patch"
    if build </dev/null; then
        timeout -k 10s 45m python3 -u "$x/../exam/exam.py" fault "$k" "$RUNNER_TEMP/clean" "$EVIDENCE/model.jsonl" "$EVIDENCE/clean.json" </dev/null || echo "$k" >> "$EVIDENCE/stopped"
    else echo "$k" >> "$EVIDENCE/unbuilt"; cp "$EVIDENCE/build.log" "$EVIDENCE/$k-build.log"; fi
    git apply -R "$x/$k.patch"; git diff --exit-code
done < "$EVIDENCE/order"
