//! `rig-companion-hud`: a Bevy 0.20 desktop companion on a native
//! `zwlr_layer_shell_v1` overlay.
//!
//! ```text
//! ipc    socket reader (and watchdog), writer, SIGTERM: three small threads
//! wl     the layer surface, input region, pointer, presentation feedback
//! model  what the HUD knows and how it moves; pure, no window needed
//! view   model -> shapes, words and clickable boxes; pure
//! render shapes -> one Bevy material; compose: the last pass, to Wayland's alpha
//! app    LayerShellBridgePlugin and the event loop that joins them
//! ```

mod app;
mod compose;
mod demo;
mod ipc;
mod model;
mod render;
mod view;
mod wl;

use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Instant;

use rig_companion_proto::hud::{
    CaptureExclusion, ConfirmationCapability, HudCapabilities, Provenance,
};

/// Exit codes of the CLI contract.
pub mod exit {
    pub const OK: i32 = 0;
    pub const INTERNAL: i32 = 1;
    pub const USAGE: i32 = 2;
    pub const NO_DISPLAY: i32 = 3;
    pub const MISSING_GLOBAL: i32 = 4;
    pub const HANDSHAKE: i32 = 5;
    pub const CONNECT: i32 = 6;
    pub const RENDERER: i32 = 7;
}

const USAGE: &str = "usage: rig-companion-hud (--socket <path> | --demo | --headless-probe)";

enum Run {
    Socket(PathBuf),
    Demo,
    Probe,
}

fn parse(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Run, String> {
    let mut args = args.into_iter();
    let mode = args.next().ok_or("choose a mode")?;
    let run = match mode.to_str() {
        Some("--socket") => Run::Socket(args.next().ok_or("--socket needs a path")?.into()),
        Some("--demo") => Run::Demo,
        Some("--headless-probe") => Run::Probe,
        _ => return Err(format!("unknown argument {mode:?}")),
    };
    match args.next() {
        Some(extra) => Err(format!("unexpected argument {extra:?}")),
        None => Ok(run),
    }
}

/// What this compositor lets us promise, and nothing more.
pub fn capabilities(support: wl::Support) -> HudCapabilities {
    let on = support.layer_shell;
    HudCapabilities {
        layer_shell: on,
        partial_input_region: on,
        keyboard_interactivity_none: on,
        // A `no_screen_share` rule is the user's configuration; it takes a
        // verified capture to claim it, which is not this process's to make.
        capture_exclusion: if on { CaptureExclusion::HideAck } else { CaptureExclusion::None },
        // `wl_pointer` cannot tell a hand from a virtual pointer.
        confirmation_provenance: Provenance::None,
        confirmation_capability: if on {
            ConfirmationCapability::LocalDisarmed
        } else {
            ConfirmationCapability::Unavailable
        },
        confirmation_trusted: false,
    }
}

fn fail((code, why): (i32, String)) -> ! {
    eprintln!("rig-companion-hud: {why}");
    std::process::exit(code)
}

fn main() {
    let started = Instant::now();
    let run = parse(std::env::args_os().skip(1))
        .unwrap_or_else(|why| fail((exit::USAGE, format!("{why}\n{USAGE}"))));

    if let Run::Probe = run {
        let wl = wl::Wayland::connect().unwrap_or_else(|e| fail(e));
        match serde_json::to_string(&capabilities(wl.support)) {
            Ok(line) => println!("{line}"),
            Err(e) => fail((exit::INTERNAL, e.to_string())),
        }
        std::process::exit(if wl.support.layer_shell { exit::OK } else { exit::MISSING_GLOBAL });
    }

    app::exit_on_panic();
    let wake = ipc::Wake::new();
    ipc::watch_signals(wake.clone());
    let peer = match &run {
        Run::Socket(path) => {
            let link = UnixStream::connect(path)
                .and_then(|s| ipc::Link::start(s, wake.clone()))
                .unwrap_or_else(|e| fail((exit::CONNECT, format!("{}: {e}", path.display()))));
            app::Peer::Plugin(link)
        }
        _ => app::Peer::Demo(demo::Demo::default()),
    };
    let mut wl = wl::Wayland::connect().unwrap_or_else(|e| fail(e));
    wl.open(None).unwrap_or_else(|e| fail(e));
    let app = app::build(wl, matches!(run, Run::Demo));
    app::run(app, peer, wake, started)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_are_mutually_exclusive() {
        let p = |a: &[&str]| parse(a.iter().map(Into::into)).is_ok();
        assert!(p(&["--demo"]) && p(&["--headless-probe"]) && p(&["--socket", "/x"]));
        assert!(!p(&[]) && !p(&["--socket"]) && !p(&["--demo", "--headless-probe"]) && !p(&["-h"]));
    }
}
