# rig-hold

`rig-hold` runs a terminal program inside a pseudo-terminal (PTY), keeps it
alive when nobody is attached, and serves attach clients over a Unix domain
socket.

Sockets live at `$RIG_HOME/link/services/term-<name>.sock` (with `RIG_HOME`
defaulting to `~/.rig`). `link/` and `link/services/` are created with mode
`0700`, and each socket is created with mode `0600`. Session names match
`[a-z0-9-]{1,59}`.

Each holder owns a name lock and a private control socket in
`$RIG_HOME/link/hold/`. Only the terminal socket is forwarded. `list` and
`stop` contact the holder directly instead of reading PID files. When upgrading,
exit older sessions through `attach` and restart them. They have no control
socket, so the new `list` skips them and `stop` cannot manage them.

Install from a checkout with `cargo install --locked --path crates/rig-hold`.
This package is not published to crates.io.

## Commands

```text
rig-hold start NAME [--cwd DIR] -- PROGRAM [ARGS...]
```
Start a holder detached from the calling terminal in its own session (survives
the caller exiting and `SIGHUP`) and return once the socket is listening.
Refuses if `NAME` is already held by a live holder; reclaims a stale socket.

```text
rig-hold run NAME [--cwd DIR] -- PROGRAM [ARGS...]
```
Run the holder in the foreground (this is what `start` executes). Exits with
the held program's exit code (or `128 + signal`) after notifying attached
clients and removing the socket.

```text
rig-hold list
```
List live held sessions in `RIG_HOME`, one per line as
`<name>\t<pid>\t<attached|detached>`, where `<pid>` is the holder PID.

```text
rig-hold attach NAME
```
Attach the current terminal in raw mode: stdin bytes go to the program, output
goes to stdout, and `SIGWINCH` is forwarded as resize frames. Press `Ctrl+\`
(`0x1c`) twice within one second to detach while leaving the program running.
If the socket stops accepting input for two seconds, or the final detach
flush takes longer than two seconds, `attach` reports an error and restores
the terminal. This assumes stdout is draining. Some input may already have
reached the program; check before resending.

```text
rig-hold stop NAME
```
Ask the holder to stop the program (`SIGHUP` to its process group and
foreground job, then `SIGKILL` after a 2-second grace period). The holder
acknowledges shutdown after releasing the name. If the holder is unresponsive,
`stop` reports an error instead of signaling a saved PID or unlinking a live
socket. A timed-out request may still complete.

Stopping separate job-control groups is best effort. On Linux it requires
`/proc` and kernel support for pidfds. Apple, FreeBSD and NetBSD use the
PTY to signal its foreground job. Other systems signal only the held
leader’s process group rather than risk targeting a reused group ID.

## Library launcher

Pass a trusted path to the matching `rig-hold` binary as the third argument to
`start_detached(&layout, &config, executable)`. The CLI uses its own binary.
The launcher waits up to ten seconds for readiness after spawning the holder,
including acknowledgment and confirmation. It returns a `std::process::Child`.
A long-lived caller should reap it with `wait` or `try_wait` once the session
exits.

The holder commits the launch when it confirms the acknowledgment. If the
launcher disconnects before then, the holder stops the PTY program. Startup
can have side effects before this point. If the launcher has to kill an
unresponsive holder, check for a surviving program before retrying.

## Protocol

Binary frames over the Unix stream socket `$RIG_HOME/link/services/term-<name>.sock`:

- **Client to holder:**
  - `0x00 u32le(len) bytes`: input bytes for the held program (max 1 MiB per frame).
  - `0x01 u16le(cols) u16le(rows)`: resize the PTY.
- **Holder to client:**
  - `0x00 u32le(len) bytes`: output bytes from the held program.
  - `0x02 i32le(code)`: the held program exited with `code`, followed by socket close.

Rules:
- The first frame a client sends must be a resize (`0x01`); otherwise the
  holder disconnects it.
- On every newly attached client's first resize, the holder sets the PTY size
  and triggers a full-screen repaint even when the dimensions did not change
  (by briefly toggling rows by 1 and restoring after 50 ms so full-screen
  programs such as `ratatui`/`crossterm`, `vi`, and `htop` observe a real size
  change and redraw).
- Multiple clients may attach at once; all attached clients receive output and
  the last resize wins.
- When the PTY is full the holder pauses socket reads rather than truncating
  input frames. `attach` pauses stdin in turn and flushes preceding input before
  detaching. If a socket write makes no progress for two seconds, or flushing
  after a recognized detach takes more than two seconds, `attach` reports a
  timeout and disconnects without stopping the program. An unknown prefix of
  the paste may still reach the program. Check its state before sending more
  input; `attach` does not retry the paste.
- Each client has a bounded outbound queue (256 KiB by default); a slow client
  that falls behind is dropped so it never stalls the program or other clients.

## What Is Lost While Detached

`rig-hold` is a pure PTY holder, not a terminal emulator: it keeps no
scrollback buffer and no virtual screen state.

- **All output produced while no client is attached is discarded.**
- **Full-screen TUI programs** (such as `rig`, `vi`, or `htop`) recover cleanly
  when you reattach because the resize/repaint bounce makes them redraw their
  entire current screen.
- **Line-oriented programs** (such as a plain shell or a build log) keep
  running normally while detached, but any lines they printed before you
  reattached will not be replayed.
- **Terminal state set only at startup** (such as window title or custom color
  palette escapes emitted once) is not replayed on reattach.
