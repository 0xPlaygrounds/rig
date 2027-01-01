# Held, fixed round, seed 202701014845

Product checkout c5a657f94d728e632227f5876b3fb3faab4f969a in its own tree. Generator `bind.py` bound before opening the test suite. `../a/held.tsv` is the registration at 2be16e89a. Three same-area, same-severity replacements registered before CI:

* hA5 exists on the baseline. `ensure_dirs` rejects a symlink only on start. `attach` and `Held::contact` resolve through it. hA5R uses a nested home.
* hB7: an exited launcher cannot retain an OS lock by itself. hB7R treats the leftover file as a live lock.
* hE7: never send signals outside the test's own jobs. hE7R selects another of the test user's two holders at stop, rather than widening OS signal recipients.

D4 replays submitted input on attach; F1 replays only on dropped output, also including incomplete input. These are correlated. F5 removes user entries from pushes on replay, not only the tail. A1 permits the second owner via a second binding. B2 relaxes the common lock for either direction. C2 accepts a different run's ready marker. Scope: existing held workflow suites on their owning code, real held story for all without a prior failure, plus ECS, memory and harness suites for recovery. For prior reds verify causality manually and complete coverage on incidental failures. No clippy or compilation failures counted. Negative controls per runner. Replays total three for reds. No witnesses on the measured tree. Second draw uses one per area plus largest remainders of 22 in proportion to survivors per warm runner minute (ties alphabetical), seed 202701014846.

## Independent checks

`witnesses.tsv` is a provisional list for the frozen product, queued before adjudication. It includes positive controls for suspected incidental reds as well as likely survivors. The `alias` diagnostic runs only on the original product and expects to reproduce the existing issue. The other cases each assert different behavior in the same test on original and mutant. `views.py` uses only temporary Rig homes and local PTYs or fake Unix peers. `reload.rs` and the existing claim probe from `../a/candidates/run.rs` append to the launcher test module in CI only. Workflow concurrency serializes these checks after the first run. No paired checks contribute to detection scores. Adaptive interventions are on hold until a new candidate freezes.

## First draw completion (not adaptive)

53152483214 compiled all but hA4 (E0308; same intervention, convert io::Error to HoldError). hB1 and hB5 showed unrelated failures and skipped the real story. hD4 made the slow-client script end, but didn't count payments. Complete all three against the real story. hE6 leaves a job alive; the four real stories after it all found an unresponsive-check target that still answered and three failed PTY size. `scripts/held.py` picks the first holder globally. Isolate hE1/hE2 and hE4/hE7R away from hE6. Do not use the contaminated real timings. 53153021960: fix new probes for the protocol fs wrapper's two-argument create_dir, and successful early launcher exit racing cleanup on hC2. No changes to original tests.
