# rig-ink

The foxes of the [rig coding agent](../rig-cli/README.md). Each session has one of its own, bred from the family of those before it, of whom Ink is the
first.

- `Genome` is a fox's name and genes, and `Build` what they say of its looks and its temper.
- `draw` draws it in a `Pose`, pixel by pixel. The page draws the same in `crates/rig-cli/web/ui/ink.js`. `cases.txt` has what both must
  draw, and `node crates/rig-cli/web/ui/ink-cases.js --check` compares the page's.
- `Line` is the family: who belongs to which session, who comes from whom, and how fond the person is of each. Those they like more are
  parents more often, and a kit least like the living is preferred, so that the foxes stay different.
