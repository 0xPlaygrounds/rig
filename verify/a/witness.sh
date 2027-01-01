# CI only: run new witnesses separately from the frozen stage-one detection result.
set -euo pipefail
export RUSTFLAGS='' CARGO_PROFILE_TEST_DEBUG=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=1
mkdir -p evidence
append() {
    printf '\n' >> "$1"
    cat "verify/a/candidates/$2.rs" >> "$1"
}
case "$1" in
    owner)
        for name in history removal list; do append plugins/rig-node/src/tests.rs "$name"; done
        append plugins/rig-node/src/tests/ordinary.rs ordinary
        cases='a5:two_removals b7:the_log_alone c1:equal_positions c4:a_tool_without c5:an_open_turn f3:a_promised_message_alone f4:an_unasked_message_out f5:the_log_alone'
        ;;
    client)
        append crates/rig-nodes/src/page/tests.rs page
        append plugins/rig-node/src/tab/tests.rs tab
        cases='d3:replay d4:replay a6:removal_before_a_retry d5:a_refused_tab_retry d6:takeover_closes'
        ;;
    launcher)
        append crates/rig-cli/src/run/tests.rs run
        append crates/rig-cli/src/node/tests.rs node
        cases='f2:resuming_holds f7:stopping_without_an_activity'
        ;;
esac
printf 'sha=%s cases=%s\n' "$GITHUB_SHA" "$cases" | tee evidence/plan
bad=0
observe() {
    local trial=$1 rc=0 log=evidence/$id-$1.log
    timeout -k 10s 20m "${command[@]}" >"$log" 2>&1 || rc=$?
    printf '%s\t%s\t%s\n' "$id" "$trial" "$rc" | tee -a evidence/results.tsv
    if [[ $filter != replay ]] && ! grep -q '^running 1 test$' "$log"; then
        tail -50 "$log"; bad=1; return 1
    fi
    if [[ $trial == control ]]; then
        if (( rc )); then tail -40 "$log"; bad=1; return 1; fi
    elif [[ $rc != 1 && $rc != 101 ]]; then
        tail -25 "$log"; bad=1
    else
        grep -E 'panicked|assertion|left:|right:|AssertionError' "$log" | head -10 || :
    fi
}
for item in $cases; do
    id=${item%:*}; filter=${item#*:}; package=rig-node
    case $id in
        a6|d5) package=rig-nodes ;;
        f2|f7) package=rig-cli ;;
    esac
    command=(cargo test --locked --lib -p "$package" "$filter")
    if [[ $filter == replay ]]; then command=(node verify/a/candidates/replay.mjs); fi
    observe control || continue
    git apply "verify/a/$id.patch"
    for trial in 1 2 3; do observe "$trial" || break; done
    git apply -R "verify/a/$id.patch"
done
exit "$bad"
