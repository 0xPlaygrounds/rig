# rig-canvas

`rig_canvas::CanvasPlugin` is an opt-in Bevy `0.20.1` windowed front (`rig --canvas`) for the Rig coding agent.

- Renders the real `rig-tui` view in a native OS window via `bevy_ratatui 0.14.0`'s windowed backend (`bevy_terminal_ratatui`) through `rig-tui`'s graphics-free `ExternalScreen` seam.
- Hot-swaps `main_pane` between the original Ratatui transcript and a clipped, opaque Bevy Parley streaming Markdown renderer (`Alt+M` or `/canvas`) without losing drafts, conversation state, status line, completions, pickers, or approvals.
- Supports incremental `pulldown-cmark` block reconciliation, `syntect`/`two-face` syntax-highlighted fenced code blocks with Copy source, clickable `TextSpan`s, and vetted local inline images.
- Maintains a shared persisted `SelectionKey` resource (`CanvasSelection`) ready for future `bevy_noodle` causal graphs and live Wayland desktop surfaces.
- Opt-in (`off` by default in `rig-harness-protocol`): ordinary CLI, TUI, and headless builds pull zero graphics dependencies.
