# A coding-agent skill for rig

An example of a skill that teaches Claude Code, Codex and similar tools to write programs with rig.
It is a proposal, not a supported part of rig. Only `Cargo.toml` and the version test depend on the
workspace around it, so the directory can move to its own repository with few changes.

| Path | What it is |
| --- | --- |
| `skills/building-with-rig/` | The skill: `SKILL.md`, and references the agent opens when it needs them. |
| `.claude-plugin/`, `.codex-plugin/` | Plugin manifests. |
| `src/` | Compiles the skill's snippets as doctests, and checks its version. |
| `evals/` | Prompts that show whether the skill helps. |

## Try it

In a checkout of rig, for Claude Code:

```bash
claude plugin marketplace add ./examples/agent_skill
claude plugin install building-with-rig@rig-skill-example
```

For Codex:

```bash
codex plugin marketplace add ./examples/agent_skill
codex plugin add building-with-rig@rig-skill-example
```

For another tool that reads `SKILL.md` files, copy `skills/building-with-rig` into the directory it
loads skills from.

## Check it

```bash
cargo test -p agent_skill
```

Every `rust` block in the skill is a doctest. It has to compile against this checkout, and it runs
unless it is marked `no_run`. No block hides lines, because an agent reads the Markdown as it is.

## Update it for a rig release

`cargo test -p agent_skill` fails after a version bump to the next minor version until this is done.

1. Run `cargo test --doc -p agent_skill` and fix the snippets that no longer compile.
2. Read what the release adds to `MIGRATING.md`, also under "Silent behavior changes". Compare it with
   the prose of the skill, which no compiler checks: defaults, error texts, the table in `models.md`.
3. Add the renamed items to `references/old-names.md`.
4. Set the new version everywhere `grep -rn '0\.48' examples/agent_skill` finds the old one. A later
   change to the skill for the same rig version raises the last number in the manifests.
5. Run the evals.

The test compares only the minor version. Go through the steps once more when a release candidate
becomes a release.

## Evals

`evals/` has prompts that recent models got wrong without a skill. `claude plugin eval` runs each one
with and without it. The runs are paid model calls and are not part of CI:

```bash
claude plugin eval examples/agent_skill --max-cost-usd 5 --no-publish --output-dir target/skill-evals
```

Most graders look for one call in the answer and compile nothing, so read the answers too. When a
prompt passes without the skill, remove it, and check whether the skill still needs its rule.
