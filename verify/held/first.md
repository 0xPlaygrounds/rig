# Held terminal, first draw only

All product runs check out `c5a657f94d728e632227f5876b3fb3faab4f969a` in `product/` and verify HEAD. The verifier branch is not the product. Registration at `2be16e89a`, seed 202701014845. `plan.md` records scope, binding differences and the three same-area, same-severity substitutions. The alias case below is not in the 42. Nothing here measures a subsequent repair.

## Existing serious failure

`views.py alias`, CI 53153021960, `pair-owner/alias-{1,2,3}.log`. Two temporary homes, one embedded holder with a `cat` child, the other home's `held` directory a symlink to the first's. On the original product all three attaches succeeded and detached, status said starting, stop said stopped, and the original holder exited 129 each time. No mutation and no other user's resources. This demonstrates crossing one person's Rig homes, not access across OS users. `HoldLayout::ensure_dirs` rejects that directory on start; `attach` in `plugins/rig-workspaces/src/hold/attach.rs` and `Held::contact` in `state.rs` just open the path. Keep ordinary absence distinct from an invalid directory. Cover attach, status and stop, not just creation. A check followed by an unrelated path lookup also needs a decision about concurrent directory replacement.

## Evidence

- [53152483214](https://github.com/0xPlaygrounds/rig/actions/runs/53152483214) `873721d7f`: 6 areas, original commands, baseline controls and `held-*/ID-SUITE-TRIAL.log`. Green workflow means evidence collected, not that mutants were all detected. One mutation initially failed to compile; that attempt scores nothing.
- [53153021960](https://github.com/0xPlaygrounds/rig/actions/runs/53153021960) `5e4664146`: independent `pair-*` witnesses. The sessions fixture used the wrong directory helper and hC2's early successful return raced cleanup. Neither failure counted.
- [53155920887](https://github.com/0xPlaygrounds/rig/actions/runs/53155920887) `ecab8b53e`: `finish-*` artifacts. Same product. Complete the real story for hB1, hB5 and hD4, isolate hE1/hE2 and hE4/hE7R from hE6, correct hA4's error conversion, and finish the separate sessions and marker witnesses.

The original tests are not augmented for scoring. A red not demonstrating the target behavior gets no credit. A separate new witness proves that a survivor is not equivalent; it cannot increase the measured score. Repetitions are not added to the sample size. Wilson intervals are descriptive for these selected, correlated interventions, not estimates of a probability that Rig is safe. The lightweight preflight cases do not run a real external model.

## Adjudication notes

`adjudicated.tsv` has one observation per ID. `real` line references are `scripts/held.py` at the frozen SHA; `holder integration` is `plugins/rig-workspaces/tests/integration.rs`; `CLI` is `crates/rig-cli/src/run/tests.rs`.

- hA2/hA3/hA5R: 3/3 each timed out at `expect(first, 'qwen3')` with no Rig held. That does detect inability to connect. It never puts an owner at the other endpoint. The ordinary `node` is gone before the first attachment. The separate tests hold the wrong terminal live and actually connect there. Credit neither timeout nor accidental availability failure for wrong-session disclosure.
- hB3/hB4: hold the build lock and observe the real PTY leader. The selected `--resume` argument changes from session 1 to 2. Missing `-r absent` launches a new PTY leader instead of refusing before launch. hB5's original unrelated process group enumeration failure was 1/3, not an assertion about the project. The paired test does a relative write in two real directories. hB6 checks the lock in both agent incarnations. It does not simulate a launcher re-exec.
- hC2: the normal launcher supplies another run's ready marker at line 286. The blocked held resume returned success on all three attempts. This tests accepting another run's readiness, not recycling an OS PID. hC4: the build lock excludes normal completion. The loser reports AlreadyHeld; the winner reports exit 129. No surviving holder remains. The additional isolated losing-start test observes the same death.
- hD4 and hF1 are related, not independent. The slow-client test for hD4 reads DONE_BURST instead of :END because a replayed `ready` terminates its loop; this is not an observation of a duplicated changing effect. The paired checks submit `pay`, close, allow output to be lost, reconnect and send `fence`. Both mutants append `pay` twice to a file. hD5 checks a prefix and detach bytes in one write; a multi-megabyte paste aligned on the attach read size is not the same case. hD7's replacement listener receives a complete `late` input frame via the original view after the old listener goes away.
- hE6 deliberately omits forced cleanup. A previous surviving holder can satisfy the global `/proc` search in `holder()` (line 214 and subsequent calls). The later tests on that runner reported `unresponsive starting` even when the selected holder was stopped; three timed out at line 245 targeting the wrong PTY. This is test interference. Never count those results. The paired stop tests inspect both child exit and survival, not just the command's return value.
- hF3: pinned case 0 of the original kernel laws shows an accepted queued message disappearing on Exit, not just a message lost on crash. hF5 is broad: replay drops all user entries in pushes, including tool results. `kernel_only` shows the saved human question itself missing. hF7: the failed barrier case actually says `touched`.

## Reproduce the accounting from CI evidence

From the verifier root, with the three runs downloaded respectively to `ORIGINAL`, `PAIRS`, and `FINISH`, retaining the artifact subdirectories:

```
python3 verify/held/observations.py ORIGINAL
python3 verify/held/pairs.py PAIRS FINISH
python3 verify/held/collect.py ORIGINAL FINISH > timings.tsv
python3 verify/held/report.py verify/held/adjudicated.tsv
python3 verify/held/allocate.py verify/held/adjudicated.tsv timings.tsv
```

`collect.py` retains real elapsed costs for the first suites and supplemental stories, not the witness runs, the bad conversion, contaminated real observations or cold baselines. One per area plus largest remainders for 22 by survivors per warm runner minute. Adaptive execution is on hold until the next freeze.

## Separate witness checks on the first SHA

All 19 clean cases passed. All 19 planted variants failed with the intended signature three times (57/57). These include a few corroborating probes for detected faults. The 3 alias failures on unmodified product are separate. Read `witnesses.tsv` for dispatch and `pairs.py` for evidence selection; hB1 uses the same claim probe as the earlier, unrelated branch draw, not its results. CI builds with only the probes appended and runs the same selected check before and after one mutation.

- hA2/hA3/hA5R connected to the ordinary workspace, default home and containing home respectively. The controls refused.
- hB1 a second lock was acquired; hB3 selected session 2 not 1; hB4 spawned a launcher; hB5 wrote in the invoking directory and not the saved project; hB6 reported `busy` then `claimed`, not `busy` twice.
- hC2 said `running` on a stale ready marker; hC4 killed the winning holder (129); hC6 returned zero on absent attach; hC7 dropped the terminal selection under a display environment. The last test checks child arguments, not rendering.
- hD4/hF1 produced `pay pay fence`; hD5 sent only the resize, not the `keep` prefix; hD7 sent `late` to the replacement.
- hE3 accepted Enter and stopped; hE4 stopped the general holder when no node existed; hE7R stopped the general holder and left the node alive when both existed.

## Final for c5a657f94

| Area | All, 95% Wilson | Serious, 95% Wilson | Next adaptive budget |
|---|---|---|---:|
| Ownership | 4/7 (25.0–84.2%) | 1/4 (4.6–69.9%) | 4 |
| Resume | 3/7 (15.8–75.0%) | 2/6 (9.7–70.0%) | 6 |
| Startup | 5/7 (35.9–91.8%) | 1/1 (20.7–100%) | 4 |
| Views | 4/7 (25.0–84.2%) | 0/2 (0–65.8%) | 7 |
| Stop | 4/7 (25.0–84.2%) | 1/3 (6.1–79.2%) | 6 |
| Recovery | 6/7 (48.7–97.4%) | 6/7 (48.7–97.4%) | 1 |
| Total | 26/42 (61.9%; 46.8–75.0%) | 11/23 (47.8%; 29.2–67.0%) | 28 |

31 interventions had a red at least once in the retained evidence. Five are not credited: hA2/hA3/hA5R, hB5 and hD4. All 26 credited failures were observed 3/3. hB1 gets credit only for the held resume actually admitted alongside the normal resume in the completion run, not for directory or warning changes. Isolated hE1/hE2 failed for the target reason 3/3; hE4 and hE7R passed the original story when isolated. All 16 survivors (12 serious) have separate passing controls and failing tests under their mutation. The 19 paired cases also cover hB1, hC2, hC4. No score was changed by adding a test. No first-round intervention will count in the additional fresh 20 or adaptive 28 on the next SHA.
