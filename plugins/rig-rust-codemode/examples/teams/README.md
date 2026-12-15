# Two reviews, one baseline

The parent program asks `shared` for a baseline once, then starts `left` and
`right` on separate threads. Neither reviewer owns the baseline or the other
review. The parent waits for both final reports. If one call fails, it still
prints the other result and exits unsuccessfully. An unsuccessful call does
not establish that a worker stopped. There is no automatic retry.

These files are inputs to [Rust code mode](../../README.md), not Cargo
example targets. Use a Rig build with `rig_host::delegate_with_inputs`, native subagents
and `run_rust` enabled. Use a scripted session or check your model budget
first. Each run requests three delegations. Guest Rust is unsandboxed.

From this directory, generate the arguments for one `run_rust` call:

```sh
python3 - bsn <<'PY'
import json, pathlib, sys
kind = sys.argv[1]
files = [pathlib.Path(kind + '.rs'), pathlib.Path('run.rs')]
crates = {'bsn': ['bevy_app', 'bevy_asset', 'bevy_ecs', 'bevy_scene'], 'typed': []}
print(json.dumps({'code': '\n'.join(f.read_text() for f in files),
                  'dependencies': {name: '=0.20.1' for name in crates[kind]}}))
PY
```

Ask the agent to invoke `run_rust` with that JSON object as its arguments.
Rig supplies `rig_host`. For the control, substitute `typed` for `bsn` on
the first line. The control builds the same branches without Bevy. Both
programs should print the `left` report before the `right` report regardless
of arrival order.

In `bsn.rs`, `review` is a reusable inline scene. Pass references from the
outer `bsn_list!` into each instance. Names are local to a macro invocation.
The guest resolves entity references in its own world and sends ordinary
requests, not Bevy entities, to Rig. No renderer or `.bsn` file is needed.

Try these changes one at a time, regenerating the arguments each time:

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
