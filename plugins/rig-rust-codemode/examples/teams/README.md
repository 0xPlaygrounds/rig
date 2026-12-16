# Two reviews, one baseline

The parent program asks `shared` for a baseline once, then starts `left` and
`right` on separate threads. Neither reviewer owns the baseline or the other
review. The parent waits for both final reports. If one call fails, it still
prints the other result and exits unsuccessfully. An unsuccessful call does
not establish that a worker stopped. There is no automatic retry.

These files are inputs to [Rust code mode](../../README.md), not Cargo
example targets. Use a Rig build with `rig_host::delegate_with_inputs`, native subagents
and `cargo` enabled. Use a scripted session or check your model budget
first. Each run requests three delegations. Guest Rust is unsandboxed.

In the home workspace, use `write` to create `src/bin/review.rs` with
[typed.rs](typed.rs) followed by [run.rs](run.rs). Run it with:

```json
{"project":"home","args":["run","--bin","review"]}
```

For the scene version use [bsn.rs](bsn.rs) instead of `typed.rs` and add
the four dependencies to the home package first:

```json
{"project":"home","args":["add","bevy_app@=0.20.1","bevy_asset@=0.20.1","bevy_ecs@=0.20.1","bevy_scene@=0.20.1"]}
```

The typed control builds the same branches without Bevy. Both
programs should print the `left` report before the `right` report regardless
of arrival order.

In `bsn.rs`, `review` is a reusable inline scene. Pass references from the
outer `bsn_list!` into each instance. Names are local to a macro invocation.
The guest resolves entity references in its own world and sends ordinary
requests, not Bevy entities, to Rig. No renderer or `.bsn` file is needed.

Try these changes one at a time, editing the file and rerunning each time:

- Change `@review("right", #Shared)` to `@review("right", #Blind)`. Only
  the right request should lose its `Baseline:` line. It still starts after
  the baseline completes. In `typed.rs`, change the right input to
  `Input::Blind` for the same intervention.
- Replace that original instance with `#Wrong @review("right", #Wrong)`.
  The reference resolves to a reviewer, not a source. Expect
  `right: expected a source` before any delegation.
- Reverse the two review declarations. The same role should still receive
  the same observation. To reuse the method on another question, change the
  baseline request, question and observations in `run.rs` together.

In `/team inspect`, choose **Links** and filter for `declared input`. Both
reviewers point to the baseline worker. With `#Blind` only the left one
does. These public links describe the program's statements, not proof of
who read what. A program may omit, quote or transform evidence. The host
checks the report handles belong to that run and does not forward text
based on the links. They expire on worker retirement or restart.

Check the delivered prompts, not just the verdicts. Only the left request
should contain `LEFT_ONLY` and only the right one `RIGHT_ONLY`. These are
synthetic markers. The program controls what it includes in those requests,
not what an agent can learn from tools, logs or replies. Validation guards
against mistakes in this composition, not malicious code.
