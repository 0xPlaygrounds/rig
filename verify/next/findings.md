# Held terminal, d9efdc286c8981c91ffd7961ee8406a489d5c71c

**Serious faults first.** The serious detection bar of 90% is missed. All intervals are 95% Wilson.

| Draw | Serious | All |
|---|---|---|
| Adaptive | 4/11, 36.4% (15.2–64.6%) | 12/28, 42.9% (26.5–60.9%) |
| Fresh | 8/12, 66.7% (39.1–86.2%) | 9/20, 45.0% (25.8–65.8%) |
| Combined | 12/23, 52.2% (33.0–70.8%) | 21/48, 43.8% (30.7–57.7%) |

All 27 survivors have a passing clean control and three intended witness failures (81/81). The recovery proofs show two Exited(7) outcomes instead of one, and only “before” restored rather than “before” plus “accepted while offline”. Run `python3 verify/next/score.py <draw-artifact-dir> <witness-artifact-dir> <completion-artifact-dir>` over downloaded CI evidence. No witness is credited retroactively.

Do not treat the two draws as representative independent samples of defects in the product. The adaptive set deliberately overweights previous survivors. Both have correlated examples. Wilson intervals describe these selected faults. The bar applies to the serious subset, not all 48 or all repeated executions. None of the 42 earlier mutants re-enters either denominator.

## Protocol and independent review

The 20 fresh targets were registered at `12cc5e912` before reading this revision. The 28 adaptive interventions use the 4/6/4/7/6/1 allocation. The complete binding at `893ccf221` precedes measurement. See `plan.md`, `../held/next.md`, `draw.tsv` and `bind.py` for substitutions and exact changes. Keep the original severity classification, including kF1 as serious user text loss. kF1 is a recoverable **unaccepted** draft, unlike hF3 in the earlier draw. The stop UI cases follow the original classification as minor, not a claim that terminating working agents is cheap.

The previous serious static home alias is fixed on this revision: six independent unmodified `baseline-isolation-1.log` runs show `not answering` and survival of the other actual holder for both a linked directory and linked leaf sockets. Source review sees checks before both data and control connections. This does not establish atomic identity across concurrent path replacement. The old global `/proc` search now checks the lab home. The six input failures reported by independent readers on this revision remain baseline issues and are not credited to any intervention. Removing their underlying states is a later product decision, not a higher score for this tree.

Separate source finding: `crates/rig-cli/src/lib.rs:177` puts `--held-unattended` back in launch.args. `run.rs:514` uses it to refuse missing secrets without prompting. On replacement `run.rs:695` builds a new argument list; `Seat::keep_preference` restores `--terminal` but not the unattended marker. `Launch::reexec` passes precisely these args. In the independent baseline-only `reexec.rs` diagnostic the replacement argv was exactly `--terminal --resume <id>` without `--held-unattended` in 3/3 runs. This concerns an unattended launcher after an update/reload and a later missing secret, not evidence of prompting for or transmitting a real secret.

## Evidence and attribution

- [53159475961](https://github.com/0xPlaygrounds/rig/actions/runs/53159475961), `893ccf221`: clean controls, all 48 fault patches, no augmented tests. `draw-0` through `draw-5`, each with `plan`, shuffled `order`, `results.tsv`, and `ID-SUITE-TRIAL.log`. Every original failing suite was run three times. `holder` is rig-workspaces, `cli` includes the protocol, `core` the recovery suites, `isolation` and `real` the frozen launcher scripts. All 48 compiled. Success of this workflow means evidence was collected, not that every fault was caught.
- [53159907958](https://github.com/0xPlaygrounds/rig/actions/runs/53159907958), `1b787983f`: `witness-{session,owner,view,write,stop}`. 33 clean passes, 99 intended failures in three trials each. Some probes duplicate original detections on purpose. `sessions.rs` appends to the CLI run tests on the isolated checkout. `probe.py` borrows the temporary-holder setup, not the assertions, of `scripts/held_isolation.py`. The kC3 pause in `pairs.sh` forces both runs to enter show after the original holder has stopped and a replacement is listening. The mutant sends a resize to the replacement. kC1 observes the launch flag, not an actual blocked password read. kD4 checks mode order, not terminal-specific paste execution. j13 sees two instances of the `pay` line in a raw PTY capture, not two real payments.
- [53162662980](https://github.com/0xPlaygrounds/rig/actions/runs/53162662980), `5bd1ab207`: original remaining suites for ambiguous reds in independent laboratories; separate reverse-order duplicate-ID and user-message retry proofs in `complete-recovery`; standalone clean-product re-exec diagnostic in `complete-restart`.

`judgments.tsv` maps IDs to artifact, suite and attribution. Direct, reproducible assertion failures only. A wrong return value, frame, claim, or argument at the targeted boundary qualifies. An assertion failing for a different example of damage does not establish the registered harm. Examples:

- j03 catches replacement of the selected ID with the original name, not a rename race. The child can re-resolve before waiting on the build lock. j11 and j12 check exact submitted messages; the later mouse timeout on j12 earns nothing.
- j07: 2/3 double-detach timeouts and 3/3 missed mid-session queries on completion, no stable verification of the last output frame. kB2: the old test prints the numeric ID rather than quoting a multiword name when no competing prefix is saved. It never selects the competing project. j13: comparison against a fixed number of repeated `x` bytes followed by `tail` detects corruption but does not demonstrate a second command. j19: the old example has the second success, first pending. It loses a legitimate success, not the inverse false success. j20: the directory test loses a child's assistant reply; the ECS test fails on the pause notice before checking restored user text. The new test targets the user entry itself.
- Sensitivity to a looser criterion: crediting all reproducible serious reds, including the four related but different observations above, would give 16/23 (69.6%, 95% Wilson 49.1–84.4%). Still below 90%.

## Recurring patterns

- **Wrong owner behind another valid identity** (hA2/hA3/hA5R, hD7/hE1): kA3 uses a trailing space in a real second home, kC3 the handover between starting and presenting a view. Testing only absence does not reveal where a successful connection went.
- **Wrong project selected, locked or edited** (hB1/hB3/hB5/hB6): j01, kB1 and kB2 need competing IDs, names or spelling; kB3 and kB4 move the lock and relative-write assertions from initial resume/reload to a successful switch. A correct new session ID is not proof of a held claim or correct working directory.
- **Input duplication and paste boundaries** (hD4/hF1 and earlier paste repairs): j13 repeats bytes under short writes without reconnecting. kD2 splits a paste marker across frames. kD4 checks the first frame, before later terminal refresh hides missing input modes. The separate kD6 mirror case checks for stray bytes, not just the number of whole queries.
- **CLI success or consent without evidence** (hC6/hE2/hE3): j06 drops a nonzero exit, j16 and kE1 accept non-consent, kE2 confuses output terminal with input consent, kE5 treats malformed arguments as permission. kE3 checks the acknowledgement rather than mere transport completion. j14, j15 and kE6 cover grace status, a concurrent second stop and the explicit prompt bypass.
- **Recovery claims need exact payload and direction**: j19 tests who inherits a successful result; j20 tests the durable user entry on retry. A lost success and a fabricated success are different outcomes. The earlier accepted-message and call-state tests do not imply both directions.
