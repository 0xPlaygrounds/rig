# Matched owner reader trial, frozen before execution

Question: does moving reads off the owner pay for publication during an active turn? This measures the owner boundary only, not Iroh, rendering, device latency or production throughput. Keep the simpler front unless matching correctness and a repeatable end-to-end advantage justify the projection. No winner from idle read latency alone.

## Inputs and controls

Base `35516be34`, projected owner `5a3274ce363750f7801534712b297e9864a07523`. Use corrected common session code only after its public suite passes. Record the exact trial SHA, both owner hashes, toolchain, runner, build lock digest and order. Review any change to an owner before refreshing its pin. No private scenarios or user data. Both arms use the same test binary sources except for owner and clock, same locked dev profile, same machine. Run only in a disposable Linux PR CI checkout. No CI or publication authorized by this plan.

- Native pair: retain both schedules. Active reads wake and advance the front. Projected reads use its watch view.
- Neutral pair: both owners tick on a common 5 ms period while active, skipping missed periods. Reads never add ticks or postpone a deadline. Mutations retain immediate ticks in both. Compare arms within each schedule, and compare schedules within each arm. Report actual ticks, not an assumption of identical service.
- Seed the sidecar with 250 synthetic prompt/answer pairs of 256 bytes per entry. Validate with the real transcript decoder. This measures read history, not the cost of 250 model turns. One actual kernel turn asks for approval and holds a synthetic write open until release. Keep one grant in every cell to isolate client fan-out from grant fan-out. No remote services.
- Use 0, 1 or 8 additional clients, each requesting at 50 Hz for 1.5 s, staggered evenly. Every fifth pull is a snapshot, the rest contiguous deltas from the last applied sequence. One outstanding request per client. Skip and count missed slots, never burst to catch up. Approve at 250 ms and release at 1 s. No polling observer in the zero-reader control. A final untimed snapshot checks every cell.
- Three independent blocks. Shuffle the six (clock, readers) cells inside each block and randomize the order of each paired arm with seed 35516. Fresh test process for each of 36 cells. Repeat the entire experiment with seed 35517 on a fresh runner for independent reproduction. Do not treat individual pulls as independent trials.

## Evidence and stopping

Record read latency by kind from scheduled slot and from actual request, missed slots, approval acknowledgement, release to observed answer per client, ticks, publications and logical published event text bytes. Include process CPU and peak RSS (including setup and teardown) per invocation. Report the raw sample counts, per-run median and p95 by kind, paired arm differences and worst cell. Compare 1 and 8 against the matching zero-reader CPU and memory controls. With three blocks publish every paired difference and range, not a precision claim. No time-to-answer claim for zero readers. Compare neutral versus native tick counts before interpreting latency. Treat missed pulls or unseen answers as degradation, not fast reads.

Reject a run on a bad cursor, inconsistent final transcript, early, missing or duplicate write, extra model request, failed acknowledgement, or a timeout. Preserve failures. Do not optimize against an incomplete pair. Bound each process to 15 seconds and the job to 30 minutes. Scheduled load is 54 seconds per runner, excluding setup and four test binary builds. If the compile budget runs out, report missing cells; do not silently shrink one arm.

## Reproduction after authorization

Use a separate disposable checkout per runner with the paired workflow's `projected` sparse checkout and the same resolved `experiments/nodes/session/Cargo.lock`. Do not run concurrently with the public suite in the same checkout. After its correctness gate, from `experiments/nodes/session` in GitHub Actions:

```sh
python3 readers.py ../../../projected/experiments/nodes/session/src/owner.rs 35516 > readers.jsonl
```

Keep stdout as an artifact even on failure. Use 35517 for the second runner. The driver verifies both owner blobs, temporarily swaps only `src/owner.rs` for the builds and restores it before sampling. A single publication probe counts logical text bytes per grant; it does not serialize events or count allocation overhead. Both arms count kernel ticks from entry to the owner loop, including initial attachment and 100 ms lead-in. Whole-process CPU and peak RSS come from Linux `wait4`.

The first JSON line identifies the run. Subsequent lines are independent processes keyed by block, clock, reader count and arm. Each pull sample is `[slot, scheduled_to_reply_us, request_to_reply_us]`; slots divisible by five are snapshots. Use nearest rank within each kind per process. `seen_us - release_us` is observation latency; null `seen_us` means unseen. Pair by block, clock and reader count, subtract front from projected. Retain raw rows for both arms.
