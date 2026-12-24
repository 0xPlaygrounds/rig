//! The desktop authority of `rig-companion`: the one process that can see or touch the desktop.
//!
//! It speaks [`rig_companion_proto::seat`] as JSON lines on stdin and stdout, and holds four
//! rules whatever its parent says:
//!
//! 1. **Nothing outlives its lease.** Input exists only while an epoch is armed, a press only
//!    until its deadline. EOF, `Disarm`, `Cancel`, a signal, a panic or a person touching the
//!    machine releases everything at once ([`act`], [`seat`]).
//! 2. **Nothing acts on a desktop it did not see.** Age, event generation, topology, privacy
//!    and the pixels under the pointer are checked again right before input ([`seat`]).
//! 3. **What cannot be identified is refused** ([`meta`]).
//!    What the plugin must judge alike is one source file in both ([`shared`]).
//! 4. **A live desktop needs `--live`.** Without it only `HEADLESS-*` outputs are accepted.

pub mod a11y;
pub mod act;
pub mod evdev;
pub mod keymap;
pub mod meta;
pub mod seat;
#[path = "../../rig-companion/src/shared.rs"]
pub mod shared;
pub mod wl;

/// `CLOCK_MONOTONIC` in milliseconds, the clock of every `*_at_ms`.
pub fn now_ms() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid timespec; CLOCK_MONOTONIC always exists.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1000 + ts.tv_nsec as u64 / 1_000_000
}
