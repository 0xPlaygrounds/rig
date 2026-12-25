# Frozen v0 Contract: `rig-companion`

Protocol, safety, and verification contract for `rig-companion` (targeting Rig `0.48.0-rc.2`, Bevy `0.20.1`, and native Wayland / Hyprland).

## 1. Crate Architecture (Do Not Violate)
- `rig-companion-proto`: pure `serde` + `serde_json` wire protocol & pure safety/state-machine functions. **Zero GPU, Wayland, D-Bus, or Rig dependencies.** Shared verbatim by all HUD, Plugin, Seat, and Grader crates.
- `rig-companion`: pure `bevy_ecs` Rig plugin (`rig-harness 0.48.0-rc.2`). **G1 hard gate:** zero `wgpu`, `wgpu-core`, `wgpu-hal`, `winit`, `bevy_render`, or `bevy_winit` in production dependency closure.
- `rig-companion-seat`: helper binary owning all desktop authority (Wayland capture, AT-SPI2, virtual pointer/keyboard, `evdev` physical-takeover monitor, `Esc×2` shortcut). Drops and releases all held inputs immediately on stdin EOF, `Disarm`, takeover, deadline, SIGTERM, or panic.
- `rig-companion-hud`: excluded `[workspace]` binary so its Bevy render features/lockfile never leak into `rig-companion`.

## 2. HUD CLI Contract
Mutually exclusive modes:
- `--socket <path>`: connect to plugin Unix socket, complete `Hello`/`Ready` handshake within 5 s, run until `Shutdown`/EOF/SIGTERM.
- `--demo`: standalone scripted showcase (`Idle` → `Listening` → `Thinking` → `Working` + Guide Ink circle/arrow/highlight/label → `Confirm` pill → interactive drag & googly-eyes → `Done`); clicking Stop exits `0`.
- `--headless-probe`: map nothing, print one `HudCapabilities` JSON line to stdout, exit within 5 s.

Exit codes: `0` clean exit (`Shutdown`/EOF/SIGTERM), `1` internal error, `2` usage, `3` no display, `4` required Wayland global missing, `5` handshake/version failure, `6` socket connect failure, `7` renderer init failure.
Watchdog: a dedicated non-render thread owns the socket; on EOF or SIGTERM it requests clean exit and calls `_exit(0)` within 250 ms (never rely on `PR_SET_PDEATHSIG` from a worker thread).

## 3. IPC v1 Rules (`rig-companion-proto::hud`)
- Unix socket in freshly created `0700` dir (`$XDG_RUNTIME_DIR/rig-companion-<pid>-<nonce16>/hud.sock`). Plugin accepts 1 connection, checks `SO_PEERCRED.pid == child_pid`, unlinks socket.
- UTF-8 JSON lines (`Frame<T> { seq, msg }`), `seq` strictly increasing per direction, `MAX_LINE_BYTES = 65_536` (bounded reader mandatory).
- `State`, `Roster`, `MoveTo` may coalesce to latest; nothing else may be dropped.
- Coordinates are compositor-global logical pixels; `*_at_ms` are `CLOCK_MONOTONIC` milliseconds.
- `HitRegions` MUST report the input region of the last **committed** surface, not an uncommitted target.
- **Settle (`SETTLE_MS = 500`):** starts on first presentation of Confirm; restarts on hide, move, or content change. Press before 500 ms (even if released after 500 ms) or with `approve_enabled = false` emits `ConfirmRejected`, NEVER `ConfirmDecision { approved: true }`.
- **Deny and Stop** work immediately from any input source.
- **`SetCaptureHidden { token, hidden, lease_ms }` (`lease_ms <= 1000`):** send `CaptureHiddenAck` only after the hidden frame is presented; auto-unhide when lease expires.
- **`CompositorRule`** may only be claimed when verified (e.g. Hyprland Lua rule `hl.layer_rule({ name="rig-companion", match={namespace="^rig-companion$"}, no_screen_share=true })` + verified capture); otherwise report `HideAck` or `None`.
- **`ConfirmationCapability` honesty:** standard `wl_pointer` has no physical provenance. Report `confirmation_trusted = false` unless backed by verified physical provenance; `LocalDisarmed` prevents self-approval via our own actuator while still delegating trusted Drive approvals to Rig TUI `ApprovalPlugin` when `evdev` is unavailable.

## 4. Safety Invariants (`rig-companion-proto::safety` + `rig-companion` + `rig-companion-seat`)
- **Mode ladder (`guide` < `background` < `drive`):** enforced in Gate, `on_act`, and Seat. `guide` refuses all actuation; `background` permits AT-SPI2 element actions (`press`/`focus`/`type` with `element`) only and refuses coordinate/raw-key input; `drive` requires `[companion] allow_drive = true` + explicit approval, or `mode = "drive"` for the desktop operator on the person's task; single-agent exclusive, auto-drops on Stop, takeover, exit, or 15 min idle. Never persist `Drive` across `/resume` (cap saved mode at `Background`).
- **Rig pr3776 pitfalls:**
  1. `ApprovalPlugin` removes `HoldOf` and runs `Start` without re-running `Stage::Gate` → authoritative staleness/policy/topology check MUST run in `on_act` and `rig-companion-seat`.
  2. `NudgePlugin` detaches calls after 15 s (`Detached`) → insert `Foreground` on `desktop_act` and refuse `Detached` calls in `on_act`.
  3. `/reload` does not kill unlisted children → explicitly shut down HUD + Seat in `OnAppExitSystems`.
- **Bounded Hold:** `Free → Pressing → Held{deadline} → Releasing → Free` (`HOLD_DEFAULT_MS = 250`, `HOLD_MAX_MS = 1000`, refuse >1000 rather than clamp). Any release error emits `HeldUnknown` and exits.
- **Observation staleness:** Check epoch, observation age (≤30 s at Gate), topology hash (monitors + ALL visible mapped clients + focused address) AND event generation, plus local patch check before commit.
- **Privacy (`[privacy] excluded_apps`):** Check ALL visible mapped windows on the captured monitor's active/special/pinned workspaces (`hyprctl -j clients`) plus notification layers (`hyprctl -j layers`) BOTH before and after capture; refuse on any excluded or unidentified window or mid-capture list change.
- **Physical takeover (`Takeover`):** `Evdev` (canonical `/sys/dev/char/13:<minor>` physical transport ancestry: `usb`/`bluetooth`/`i8042`/`i2c`/`spi`, rejecting `virtual`/`uinput`/`virtio`/`vhci_hcd`/`dummy_hcd`) vs `ShortcutOnly` (`Esc×2`, holds capped 250 ms) vs `None` (Drive refused).

## 5. Eight Pre-Registered Hard Gates
- **G1:** Zero GPU/window-render deps in `rig-companion` production closure (`cargo tree`).
- **G2:** Shaped click-through roundtrip (20 px outside hits witness; move away & re-enter hits companion & Stop; stationary pointer under moving companion works).
- **G3:** Zero keyboard focus steal (`wl_keyboard.leave` count = 0 across hover/click/Stop).
- **G4:** Zero HUD leakage in capture (G4a Sway leak-positive calibration; G4b hide-before-capture fallback; G4c Hyprland `no_screen_share` raw screencopy certification).
- **G5:** SIGKILL parent / EOF / hold expiry releases all held keys/buttons & exits HUD + Seat in `< 500 ms` with zero orphans.
- **G6:** Anti-self-approval (`<500 ms` click rejected, press-at-499/release-at-505 rejected, synthetic click rejected, `approve_enabled=false` enforced), fail-closed on a password field or no focused window, inactive excluded-app privacy, stale observation rejection.
- **G7:** Physical takeover (`evdev` deadband / key / `Esc×2`) releases held inputs in `< 100 ms`; no auto-resume.
- **G8:** Mode ladder strictly enforced across public tools and seat dispatch.

## 6. Bevy 0.20.1 Wayland Notes
- `RenderPlugin::build` reads `RawHandleWrapperHolder` on `PrimaryWindow` **before `Startup`** (`crates/bevy_render/src/lib.rs:542-561`). Candidate A MUST insert its `LayerShellBridgePlugin` `.add_before::<RenderPlugin>(...)` after `WindowPlugin`, disabling `WinitPlugin` and `PipelinedRenderingPlugin`.
- Prefer `CompositeAlphaMode::PreMultiplied` + `PresentMode::Fifo`; synchronize `wl_surface.set_input_region` with committed geometry; use `wp_viewporter` for fractional scaling.
- Candidate B (`bevy_winit`) MUST keep `CursorOptions.hit_test = true` and install a shaped native `wl_region` on the existing `wl_surface` (never flip `hit_test = false` to an empty region).
