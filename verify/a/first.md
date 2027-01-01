# First draw: manual adjudication

Product f18e58747, draw stage1.tsv, seed 202701010048. CI [53141138252](https://github.com/0xPlaygrounds/rig/actions/runs/53141138252) ran 5e467b242 with the CLI fixture home created before writing settings. The fixture change fixes an unchanged-tree failure; no planted behavior was altered. Artifact paths: `observations-AREA/ID-SUITE-TRIAL.log` and `results.tsv`. `first.tsv` gives the specific discriminator per ID, not merely the process status. `observations.py` lists failures to inspect. `python3 verify/a/report.py verify/a/first.tsv` from the root summarizes the manual calls.

All 29 red interventions had failures on three attempts. The 27 credited failures have direct observations of the intended contract violation. For e5 the recording-order test lost the local 33 words, not merely audio timing. For b4 the killed-process and power-loss tests observed two model requests instead of one, not two external writes (`tests/killed.rs:45–46`); the changed-payload failure by itself was not the criterion. For c7 the old target key was no longer present alongside the new one. For f1 the failing check is opening the store concurrently, not a corrupt-key error. No compiler or timeout kills.

- d6: the browser failed repeatedly with “No page is in use”, starting with the built-in page test and cascading. This does not show that the former listener received post-takeover content. The old stream's sender remained installed at `tab.rs:251`. A replacement receiver is installed only at `news`, not at `enter` or `prove`. The targeted `moved` witness checks the channel after another send.
- f2: the original CLI suite observes cleanup, directory and reload consequences when `Claimed.lock` is empty. In particular `claim` conditionally writes the working directory through that optional field and `Drop` conditionally discards unsaved sessions. No failing assertion demonstrates concurrent ownership. The targeted witness acquires the same session before and after dropping a live claim.

Conservative contract score: 27/42 overall, 20/33 serious. Raw red score: 29/42, 22/33 serious. New witnesses do not raise either first-draw score. The Wilson intervals describe the selected interventions, not a posterior probability that the product is safe. The trials are repeated observations of each intervention, not extra draws.

## Planted interventions, 95% Wilson intervals

| Area | All | Serious |
|---|---|---|
| Removal | 5/7 (35.9–91.8%) | 5/7 (35.9–91.8%) |
| Receipt | 6/7 (48.7–97.4%) | 5/6 (43.6–97.0%) |
| Reader | 4/7 (25.0–84.2%) | 3/5 (23.1–88.2%) |
| Tab | 3/7 (15.8–75.0%) | 1/5 (3.6–62.4%) |
| Companion | 7/7 (64.6–100%) | 5/5 (56.6–100%) |
| Lifecycle | 2/7 (8.2–64.1%) | 1/5 (3.6–62.4%) |
| All | 27/42 (49.2–77.0%) | 20/33 (43.7–75.3%) |

These mutations are clustered by mechanism, not statistically independent population samples. The same assertion detects d1 and d2, for example.

## Source index for credited assertions

All references below are relative to the test source at 5e467b242. Each had the cited failure in all three attempts.

- `crates/rig-nodes/src/network/pairing/tests.rs`: a1 251, f1 407.
- `plugins/rig-node/src/tests/ordinary.rs`: a2 154.
- `plugins/rig-node/src/tests.rs`: a3 685, b1 377, b2 374, b3 677, c3 553.
- `plugins/rig-node/src/tests/killed.rs`: a4 143, b4 46, b5 143, b6 143. For b5 also `crates/rig-memory/src/dir/tests.rs:575`.
- `crates/rig-nodes/src/page/tests.rs`: a7 598, c2 171, c6 397, c7 533, d7 378.
- `plugins/rig-node/src/tab/tests.rs`: d1/d2 436.
- `plugins/rig-node/src/companion/tests.rs`: e1 363, e2/e3 213, e6 434, e7 484.
- `plugins/rig-voice/src/plugin/tests/pipeline.rs`: e4 811, e5 761.
- `crates/rig-cli/src/node/tests.rs`: f6 60.

## Witness scope

`witness.sh` temporarily appends the selected test snippets to sibling test files in the ephemeral CI checkout. It runs the same named check on the unmutated product before applying each individual patch. The JS check uses the shipped `listen` function with a synthetic successful connection and an empty stream; this measures the outgoing envelope, not page rendering or an actual duplicate effect. See `candidates/`.

- a5: two peers queue while the agent is busy; two removals before a frame must remove both. The mutant requires every removal to match each peer, so neither matches.
- a6: after lost acknowledgement and relisting, remove before dispatching the retry. The first attempt may have arrived. Reporting refusal can induce a duplicate.
- b7 and f5: a single missing saved-session marker after admission separates three outcomes. Unchanged: uncertain. b7: unsaved, defined as nothing done, despite admission. f5: accepted even though the session is not discoverable. This exercises the post-admission negative confirmation path, not a physical power cut.
- c1: same cursor number, different run must give a snapshot. A cross-run delta is rejected by the reader, so the page can recover on a later full read; this is a minor stale-read or extra-round fault.
- c4: project a saved outstanding tool with no live state. c5: list an idle agent with an open turn record. Neither absence establishes failure. These check projection, not frequency of reaching such a history.
- d3 and d4: preserve the original ID and set `again` precisely when a prior send may have arrived. A fresh ID defeats deduplication; dropping `again` misrepresents a later refusal. d5: even with the bit on the wire, a listed target that refuses the retry must leave the first attempt unknown.
- d6 and f2: see the two uncredited red results above.
- f3 and f4: fail closed on unreadable registry with only a held inbox message or only an unasked remote tail. Testing both together masks each omission. The latter case constructs the saved tail directly.
- f7: noninteractive stop with no activity report and no `--yes` must refuse. A fake control peer answers status and then leaves. A stop attempt is not a refusal even if it fails to connect. Minor under the frozen definitions.

## Paired checks, separate from the detection score

[53148318194](https://github.com/0xPlaygrounds/rig/actions/runs/53148318194), ecc71dd84: all 15 control invocations passed. Each of the 15 mutants failed on all three invocations (45/45). No exclusions. `python3 verify/a/witness_evidence.py DIR` prints the signatures from the three downloaded `witness-*` artifacts. The unchanged tests above are not rerated.

Observed: a5 left waiting rows, a6 and d5 returned Refused, b7 returned Unsaved, c1 sent a Delta with the new run for a cursor of the old run, c4 and c5 said Failed, d3 minted a fresh UUID, d4 omitted the replay flag, d6 failed the disconnected-receiver assertion, f2 acquired a second lock, f3 and f4 each let exactly one laptop message reach the model, f5 returned Accepted, and f7 reached the stop path (`AlreadyHeld` from the fake terminal rather than the required refusal). f7 does not assert actual process death. These measurements demonstrate reachable contract differences in the planted variants, not 15 additional faults in unmutated Rig.
