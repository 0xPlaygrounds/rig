//! Contract and invariant tests for `rig-hidden-desktop-wayland`.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::AsFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use rig_core::Model;
use rig_core::test_utils::MockStreamEvent;
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::Message;
use rig_harness::rig_core::conversation::Conversation;
use rig_harness::rig_core::message::{
    CallId, ImageMediaType, ToolCall, ToolFunction, ToolName, ToolResult as MsgToolResult,
    ToolResultContent, UserContent,
};
use rig_harness::rig_core::tool::CancelScope;
use rig_harness_test_support::{
    MemoryStore, ToolOutputs, app_on, connect, log_tool_outputs, reply, run_until, scratch_dir,
};

use crate::error::DesktopError;
use crate::plugin::{DesktopSlot, LiveDesktop, pause, refuse_batched_screen_calls, sent};
use crate::schema::{
    DesktopAction, DesktopArgs, DesktopCmd, ScreenAction, ScreenArgs, ScreenInput, ScreenOp,
    TextSource, validate_browser_url,
};
use crate::supervise::{
    build_allowlist_env, is_firefox_program, read_log_tail, scope_glob, sweep_stale,
};
use crate::sway_ipc;
use crate::wl::keymap::{KeymapState, MOD_CTRL, MOD_SHIFT, SLOTS, parse_chord};
use crate::wl::{poll_one, write_bounded};
use crate::{
    DESKTOP_TOOL, HiddenDesktopWaylandPlugin, SCREEN_TOOL, elide_conversation_screenshots,
};

fn screen_args(action: ScreenAction) -> ScreenArgs {
    ScreenArgs {
        action,
        at: None,
        to: None,
        button: None,
        clicks: None,
        direction: None,
        amount: None,
        keys: None,
        text: None,
        secret_file: None,
        secret_env: None,
        wait_ms: None,
        region: None,
        screenshot: None,
    }
}

fn desktop_args(action: DesktopAction) -> DesktopArgs {
    DesktopArgs {
        action,
        argv: None,
        url: None,
        copy_profile: None,
        window: None,
        text: None,
        secret_file: None,
        secret_env: None,
        size: None,
        backend: None,
    }
}

/// Plans `text` the way the engine types it: the keymap is uploaded before a run's strokes
/// whenever it changed, and every slot stroke's keycode maps to its character in the keymap
/// uploaded for it. Returns the number of uploads.
fn type_plan(text: &str) -> usize {
    let mut km = KeymapState::new();
    let chars = KeymapState::validate_text(text, false).unwrap_or_default();
    let mut rest = chars.as_slice();
    let mut uploads = 0;
    while !rest.is_empty() {
        let (len, strokes) = km.plan(rest);
        assert!(len > 0 && strokes.len() == len, "{len} {}", strokes.len());
        if km.needs_upload() {
            km.mark_uploaded();
            uploads += 1;
        }
        let map = km.render_xkb_keymap();
        for (stroke, ch) in strokes.iter().zip(rest) {
            assert!(
                stroke.evdev + 8 <= 255,
                "XKB keycode {} > 255",
                stroke.evdev + 8
            );
            if stroke.evdev >= 183 {
                let sym = format!("0x{:08x}", 0x0100_0000 + u32::from(*ch));
                let key = format!("key <K{}> {{ [ {sym} ] }};", stroke.evdev);
                assert!(map.contains(&key), "{ch} is not at {}", stroke.evdev);
            }
        }
        rest = rest.get(len..).unwrap_or_default();
    }
    uploads
}

#[test]
fn typing_4000_unicode_chars_uploads_the_keymap_once_per_65_new_chars() {
    // 66 distinct Cyrillic letters in a cycle: one slot short of fitting, the worst case for
    // evicting one slot per character.
    let cycle: Vec<char> = (0x0410u32..0x0452).filter_map(char::from_u32).collect();
    assert_eq!(cycle.len(), SLOTS + 1);
    let cycling: String = cycle.iter().cycle().take(4_000).collect();
    let uploads = type_plan(&cycling);
    assert!(uploads <= 4_000 / SLOTS + 1, "{uploads} keymap uploads");

    // 4,000 distinct CJK characters mixed with ASCII.
    let cjk: String = (0x4E00u32..0x4E00 + 3_000)
        .filter_map(char::from_u32)
        .chain(
            "Mixed ASCII, punctuation & Tab\t\n"
                .chars()
                .cycle()
                .take(1_000),
        )
        .collect();
    assert_eq!(cjk.chars().count(), 4_000);
    assert!(type_plan(&cjk) <= 3_000 / SLOTS + 2);

    let ascii_only = type_plan("FirstKey_123 ~!@#$%^&*()_+{}|:\"<>?`-=[]\\;',./\n");
    assert_eq!(ascii_only, 1, "only the first upload");

    let map = KeymapState::new().render_xkb_keymap();
    assert!(map.ends_with('\0'), "XKB keymap must be NUL-terminated");
    assert!(map.contains("key <K15> { type=\"TWO_LEVEL\", [ Tab, ISO_Left_Tab ] };"));
    assert!(map.contains("key <K30> { type=\"TWO_LEVEL\", [ 0x0061, 0x0041 ] };"));
    assert!(map.contains("modifier_map Mod4 { <K125> };"));
    assert!(KeymapState::validate_text("bad\x07bell", false).is_err());
    assert_eq!(
        KeymapState::validate_text("a\r\nb\rc", false).ok(),
        Some("a\nb\nc".chars().collect())
    );
}

#[test]
fn a_refused_secret_never_names_its_control_character() {
    let refusal = |secret| {
        KeymapState::validate_text("pa\x1bss", secret)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default()
    };
    assert!(refusal(false).contains("U+001B"), "{}", refusal(false));
    let secret = refusal(true);
    assert!(!secret.is_empty());
    assert!(
        !secret.contains("001B") && !secret.contains("U+"),
        "{secret}"
    );
}

#[test]
fn chord_parser_accepts_known_names_and_aliases_and_refuses_unknown() {
    let stroke = |chord: &str| parse_chord(chord).map(|s| (s.evdev, s.mods)).ok();
    assert_eq!(stroke("ctrl+l"), Some((38, MOD_CTRL)));
    assert_eq!(stroke("Ctrl+Shift+t"), Some((20, MOD_CTRL | MOD_SHIFT)));
    assert_eq!(stroke("T"), Some((20, MOD_SHIFT)));
    assert_eq!(stroke("Return"), Some((28, 0)));
    assert_eq!(stroke("shift+Tab"), Some((15, MOD_SHIFT)));
    assert_eq!(stroke("PageDown"), Some((109, 0)));
    assert_eq!(stroke("F12"), Some((88, 0)));
    assert_eq!(stroke("ctrl+plus"), Some((13, MOD_CTRL | MOD_SHIFT)));
    assert_eq!(stroke("minus"), Some((12, 0)));

    assert!(parse_chord("").is_err());
    assert!(parse_chord("ctrl+").is_err());
    assert!(parse_chord("hyper+x").is_err());
    assert!(parse_chord("ctrl+NonExistentKey").is_err());
}

#[test]
fn schema_validation_enforces_contracts_url_safety_and_secret_defaults() {
    assert!(DesktopCmd::try_from(desktop_args(DesktopAction::Launch)).is_err());
    let bad_profile = DesktopArgs {
        copy_profile: Some("relative/path".to_owned()),
        ..desktop_args(DesktopAction::Browser)
    };
    assert!(DesktopCmd::try_from(bad_profile).is_err());
    let stray = DesktopArgs {
        text: Some("x".to_owned()),
        ..desktop_args(DesktopAction::Windows)
    };
    assert!(DesktopCmd::try_from(stray).is_err());

    assert!(validate_browser_url("--marionette").is_err());
    assert!(validate_browser_url("--profile=/home/user/.mozilla").is_err());
    assert!(validate_browser_url("javascript:alert(1)").is_err());
    assert!(validate_browser_url("https://example.com/a b").is_err());
    assert!(validate_browser_url("https://example.com/ok").is_ok());
    assert!(validate_browser_url("about:blank").is_ok());

    let secret_type = ScreenArgs {
        secret_file: Some("/run/secrets/token".to_owned()),
        ..screen_args(ScreenAction::Type)
    };
    assert!(matches!(
        ScreenOp::try_from(secret_type),
        Ok(ScreenOp {
            input: ScreenInput::Type(TextSource::SecretFile(_)),
            screenshot: false,
            ..
        })
    ));
    let normal_type = ScreenArgs {
        text: Some("hello".to_owned()),
        ..screen_args(ScreenAction::Type)
    };
    assert!(matches!(
        ScreenOp::try_from(normal_type),
        Ok(ScreenOp {
            screenshot: true,
            ..
        })
    ));

    let key = |keys: &str| ScreenArgs {
        keys: Some(keys.to_owned()),
        ..screen_args(ScreenAction::Key)
    };
    assert!(matches!(
        ScreenOp::try_from(key("ctrl+l")),
        Ok(ScreenOp { input: ScreenInput::Key(_, stroke), .. }) if stroke.mods == MOD_CTRL
    ));
    assert!(ScreenOp::try_from(key("ctrl+NoSuchKey")).is_err());
    let click = ScreenArgs {
        at: Some([1, 2]),
        clicks: Some(4),
        ..screen_args(ScreenAction::Click)
    };
    assert!(ScreenOp::try_from(click).is_err());
    let drag = ScreenArgs {
        at: Some([1, 2]),
        ..screen_args(ScreenAction::Drag)
    };
    assert!(ScreenOp::try_from(drag).is_err(), "drag needs `to`");

    // Replies never carry a secret's length.
    assert_eq!(sent("typed", false, 5), "typed 5 chars");
    assert!(!sent("typed", true, 12_345).contains("12345"));
}

#[test]
fn secret_files_are_read_bounded_and_only_from_regular_files() {
    let dir = scratch_dir("rig-hd-secret-file");
    let source = |path: &Path| TextSource::SecretFile(path.to_path_buf());

    let ok = dir.join("ok");
    assert!(std::fs::write(&ok, "hunter2\n").is_ok());
    assert_eq!(source(&ok).resolve(8).ok().as_deref(), Some("hunter2"));
    let big = dir.join("big");
    assert!(std::fs::write(&big, "x".repeat(100)).is_ok());
    assert!(source(&big).resolve(99).is_err());

    // Endless and blocking files: reading either unbounded would hang the call.
    let started = Instant::now();
    assert!(source(Path::new("/dev/zero")).resolve(1024).is_err());
    let fifo = dir.join("fifo");
    let mut mkfifo = std::process::Command::new("mkfifo");
    mkfifo.arg(&fifo);
    let made = rig_harness::rig_tools::process::Process::start(mkfifo, Default::default())
        .and_then(|p| p.output(Some(Duration::from_secs(5))));
    assert!(made.is_ok_and(|out| out.status.success()));
    assert!(source(&fifo).resolve(1024).is_err());
    assert!(started.elapsed() < Duration::from_secs(5));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn clipboard_writes_to_a_stalled_reader_give_up_at_their_timeout() {
    let pipe = std::io::pipe();
    assert!(pipe.is_ok());
    let Ok((mut reader, writer)) = pipe else {
        return;
    };
    let payload = vec![b'x'; 1024 * 1024];
    let live = AtomicBool::new(false);
    let started = Instant::now();
    assert!(!write_bounded(
        writer.into(),
        &payload,
        Duration::from_millis(200),
        &live
    ));
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );

    let Ok((reader2, writer2)) = std::io::pipe() else {
        return;
    };
    let drain = std::thread::spawn(move || {
        let mut got = Vec::new();
        let mut reader2 = reader2;
        reader2
            .read_to_end(&mut got)
            .map(|_| got.len())
            .unwrap_or(0)
    });
    assert!(write_bounded(
        writer2.into(),
        &payload,
        Duration::from_secs(5),
        &live
    ));
    assert_eq!(drain.join().ok(), Some(payload.len()));
    let mut rest = Vec::new();
    assert!(reader.read_to_end(&mut rest).is_ok());

    // A replaced clipboard stops its stalled transfers at once, not at their timeout.
    let Ok((_reader3, writer3)) = std::io::pipe() else {
        return;
    };
    let gone = AtomicBool::new(true);
    let started = Instant::now();
    assert!(!write_bounded(
        writer3.into(),
        &payload,
        Duration::from_secs(30),
        &gone
    ));
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[test]
fn poll_waits_out_a_sub_millisecond_timeout_and_log_tails_read_only_the_tail() {
    let Ok((reader, mut writer)) = std::io::pipe() else {
        return;
    };
    let started = Instant::now();
    let idle = poll_one(reader.as_fd(), libc::POLLIN, Duration::from_micros(500));
    assert!(matches!(idle, Ok(false)), "{idle:?}");
    assert!(
        started.elapsed() >= Duration::from_micros(500),
        "a positive timeout must not become a zero-timeout poll: {:?}",
        started.elapsed()
    );
    assert!(writer.write_all(b"x").is_ok());
    assert!(matches!(
        poll_one(reader.as_fd(), libc::POLLIN, Duration::from_micros(500)),
        Ok(true)
    ));

    // A sparse terabyte log: reading it whole could never finish.
    let dir = scratch_dir("rig-hd-log-tail");
    let log = dir.join("sway.log");
    let made = File::create(&log).and_then(|mut file| {
        file.set_len(1 << 40)?;
        file.seek(SeekFrom::End(0))?;
        file.write_all(b"last words")
    });
    if made.is_ok() {
        assert_eq!(read_log_tail(&log, 5), "words");
    }
    assert_eq!(read_log_tail(&dir.join("missing.log"), 5), "(no log)");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_failed_start_leaves_the_slot_reusable_and_uncounted() {
    let slot = DesktopSlot::new();
    assert!(slot.is_active());
    let attempts = AtomicUsize::new(0);
    let fail = |_: [u32; 2]| {
        attempts.fetch_add(1, Ordering::Relaxed);
        Err(DesktopError::Failed("no sway here".to_owned()))
    };
    assert!(slot.get_or_start(None, [1280, 800], fail).is_err());
    assert!(
        !slot.is_active(),
        "a failed slot must not count toward max_desktops"
    );
    assert!(!slot.describe().contains("starting"), "{}", slot.describe());
    assert!(
        slot.session()
            .err()
            .is_some_and(|e| e.to_string().contains("no hidden desktop is running"))
    );
    assert!(slot.get_or_start(None, [1280, 800], fail).is_err());
    assert_eq!(attempts.load(Ordering::Relaxed), 2, "the slot retries");
    assert!(slot.get_or_start(None, [1, 1], fail).is_err());
    assert_eq!(
        attempts.load(Ordering::Relaxed),
        2,
        "invalid sizes never start"
    );
    assert!(!slot.is_active());

    // `slot_for` synchronously reserves capacity on retry so two failed slots cannot race
    // past `max_desktops = 1`, replaces closed slots with a fresh active slot, and releasing
    // an unstarted slot marks it failed again.
    let mut world = World::new();
    let failed_a = Arc::new(DesktopSlot::new());
    let _ = failed_a.get_or_start(None, [1280, 800], fail);
    let failed_b = Arc::new(DesktopSlot::new());
    let _ = failed_b.get_or_start(None, [1280, 800], fail);
    let closed_c = Arc::new(DesktopSlot::new());
    assert!(closed_c.close().is_ok());
    let agent_a = world.spawn(LiveDesktop(failed_a.clone())).id();
    let agent_b = world.spawn(LiveDesktop(failed_b.clone())).id();
    let agent_c = world.spawn(LiveDesktop(closed_c.clone())).id();

    #[derive(Resource, Default)]
    struct SlotCheck(Vec<Result<bool, String>>);
    world.insert_resource(SlotCheck::default());
    let mut sched = Schedule::default();
    sched.add_systems(
        move |desktops: Query<&LiveDesktop>, mut commands: Commands, mut out: ResMut<SlotCheck>| {
            let launch = crate::schema::DesktopCmd::Launch {
                argv: vec!["true".to_owned()],
                size: None,
                backend: None,
            };
            let first = crate::plugin::slot_for(&launch, agent_a, 1, &desktops, &mut commands);
            out.0.push(first.map(|(_, r)| r).map_err(|e| e.to_string()));
            // While `agent_a`'s retried slot is synchronously reserved, `agent_b` must hit cap.
            let second = crate::plugin::slot_for(&launch, agent_b, 1, &desktops, &mut commands);
            out.0
                .push(second.map(|(_, r)| r).map_err(|e| e.to_string()));
            // Releasing `agent_a` (simulating cancelled unpolled task) frees capacity for `agent_c`.
            failed_a.mark_failed_if_unstarted();
            let third = crate::plugin::slot_for(&launch, agent_c, 1, &desktops, &mut commands);
            out.0.push(third.map(|(_, r)| r).map_err(|e| e.to_string()));
        },
    );
    sched.run(&mut world);
    let results = &world.resource::<SlotCheck>().0;
    assert_eq!(results.first(), Some(&Ok(true)), "{results:?}");
    assert!(
        results
            .get(1)
            .is_some_and(|r| r.as_ref().is_err_and(|e| e.contains("maximum concurrent"))),
        "{results:?}"
    );
    assert_eq!(results.get(2), Some(&Ok(true)), "{results:?}");
    assert!(
        world
            .get::<LiveDesktop>(agent_c)
            .is_some_and(|live| live.0.is_active() && !live.0.is_closed()),
        "closed slot must be replaced with a fresh active slot"
    );

    // Partial copy cleanup removes read-only `0555` subtrees without leaving state behind.
    let partial = scratch_dir("rig-hd-partial-cp");
    let locked = partial.join("ro");
    assert!(std::fs::create_dir_all(&locked).is_ok());
    assert!(std::fs::write(locked.join("secret"), b"data").is_ok());
    assert!(std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).is_ok());
    crate::supervise::remove_tree_forcing_writable(&partial);
    assert!(!partial.exists());
}

#[test]
fn sway_ipc_refuses_malformed_replies() {
    let dir = scratch_dir("rig-hd-ipc");
    let sock = dir.join("s");
    let listener = UnixListener::bind(&sock);
    assert!(listener.is_ok(), "{listener:?}");
    let Ok(listener) = listener else {
        return;
    };
    let frame = |magic: &[u8], kind: u32, len: u32, body: &[u8]| {
        let mut out = magic.to_vec();
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(body);
        out
    };
    let failure = br#"[{"success":false,"error":"nope"}]"#;
    let replies = vec![
        frame(b"i3-ipX", 7, 2, b"{}"),
        frame(b"i3-ipc", 4, 2, b"{}"),
        frame(b"i3-ipc", 7, 8 * 1024 * 1024 + 1, b""),
        frame(b"i3-ipc", 7, 2, b"{}"),
        frame(b"i3-ipc", 0, failure.len() as u32, failure),
    ];
    let server = std::thread::spawn(move || {
        for reply in replies {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut header = [0u8; 14];
            let _ = stream.read_exact(&mut header);
            let len = header
                .get(6..10)
                .and_then(|b| <[u8; 4]>::try_from(b).ok())
                .map_or(0, u32::from_le_bytes);
            let mut payload = vec![0u8; len as usize];
            let _ = stream.read_exact(&mut payload);
            let _ = stream.write_all(&reply);
        }
    });
    let error = |result: Result<(), DesktopError>| result.err().map(|e| e.to_string());
    let magic = error(sway_ipc::ping_version(&sock)).unwrap_or_default();
    assert!(magic.contains("invalid magic"), "{magic}");
    let kind = error(sway_ipc::ping_version(&sock)).unwrap_or_default();
    assert!(kind.contains("type mismatch"), "{kind}");
    let large = error(sway_ipc::ping_version(&sock)).unwrap_or_default();
    assert!(large.contains("too large"), "{large}");
    assert!(sway_ipc::ping_version(&sock).is_ok());
    let refused = error(sway_ipc::run_command(&sock, "exit")).unwrap_or_default();
    assert_eq!(refused, "nope");
    assert!(server.join().is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_stopped_call_ends_its_wait_promptly() {
    let scope = CancelScope::new();
    let token = scope.token();
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        scope.cancel(CancelReason::Stopped(StopCause::User))
    });
    let started = Instant::now();
    assert!(matches!(
        pause(10_000, &token),
        Err(DesktopError::Cancelled)
    ));
    assert!(started.elapsed() < Duration::from_secs(2));
    assert_eq!(stopper.join().ok(), Some(true));
    assert!(pause(0, &CancelScope::new().token()).is_ok());
}

#[test]
fn sweeping_removes_only_sessions_no_live_owner_holds_locked() {
    let root = scratch_dir("rig-hd-sweep");
    let dir = |name: &str| {
        let dir = root.join(name);
        assert!(std::fs::create_dir_all(&dir).is_ok());
        dir
    };
    let live = dir("live");
    let held = File::create(live.join("session.lock")).and_then(|f| f.lock().map(|()| f));
    assert!(held.is_ok());
    let dead = dir("dead");
    assert!(File::create(dead.join("session.lock")).is_ok());
    let unknown = dir("no-lock-file");
    assert!(std::fs::write(unknown.join("owner.pid"), "1\n").is_ok());

    sweep_stale(&root);
    assert!(live.exists(), "a held lock means a live owner");
    assert!(!dead.exists(), "an unheld lock means its owner is gone");
    assert!(
        unknown.exists(),
        "without a lock file it is not provably dead"
    );
    drop(held);
    sweep_stale(&root);
    assert!(
        !live.exists(),
        "the lock is released once its owner is gone"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn allowlist_env_excludes_host_vars_and_scope_glob_avoids_prefix_collision() {
    let env = build_allowlist_env(
        Path::new("/cache/hd/1"),
        Path::new("/cache/hd/1/rt"),
        Path::new("/cache/hd/1/rt/sway.sock"),
        Some("wayland-1"),
        Some("unix:path=/tmp/dbus-priv"),
    );
    let get = |key: &str| env.get(key).map(String::as_str);
    assert_eq!(get("WAYLAND_DISPLAY"), Some("wayland-1"));
    assert_eq!(get("LANG"), Some("C.UTF-8"));
    assert_eq!(get("MOZ_ENABLE_WAYLAND"), Some("1"));
    assert_eq!(get("HOME"), Some("/cache/hd/1/home"));
    assert!(!env.contains_key("DISPLAY"));
    assert!(!env.contains_key("SSH_AUTH_SOCK"));

    assert!(is_firefox_program("firefox"));
    assert!(is_firefox_program("/usr/bin/firefox-esr"));
    assert!(!is_firefox_program("foot"));

    assert_eq!(scope_glob("rig-hd-99-1"), "rig-hd-99-1-*");
    assert!(!"rig-hd-99-10-compositor.scope".starts_with("rig-hd-99-1-"));
}

#[test]
fn copied_firefox_profile_strips_symlinks_before_writing_prefs() {
    use std::os::unix::fs::symlink;

    use crate::supervise::prepare_copied_firefox_profile;

    let base = scratch_dir("rig-hd-profile-symlink");
    let src = base.join("src-profile");
    let dst = base.join("dst-profile");
    let sentinel = base.join("host-sentinel.js");
    assert!(std::fs::create_dir_all(src.join("sessionstore-backups")).is_ok());
    assert!(std::fs::write(&sentinel, "ORIGINAL").is_ok());
    assert!(symlink(&sentinel, src.join("user.js")).is_ok());

    assert!(prepare_copied_firefox_profile(&src, &dst).is_ok());
    assert_eq!(
        std::fs::read_to_string(&sentinel).ok().as_deref(),
        Some("ORIGINAL"),
        "copied profile must never write through symlink to host sentinel"
    );
    assert!(
        std::fs::symlink_metadata(dst.join("user.js"))
            .is_ok_and(|meta| !meta.file_type().is_symlink())
    );
    assert!(!dst.join("sessionstore-backups").exists());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn copied_firefox_profile_is_made_writable_and_refuses_special_files() {
    use std::os::unix::fs::symlink;

    use crate::supervise::prepare_copied_firefox_profile;

    let mode = |path: &Path, mode| {
        assert!(std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).is_ok());
    };
    let base = scratch_dir("rig-hd-profile-readonly");
    let src = base.join("src");
    let sealed = src.join("sealed");
    // A run that failed midway leaves `sealed` read-only, which `scratch_dir` cannot remove.
    let _ = std::fs::set_permissions(&sealed, std::fs::Permissions::from_mode(0o755));
    let _ = std::fs::remove_dir_all(&base);
    let sentinel = base.join("host-sentinel");
    assert!(std::fs::create_dir_all(&sealed).is_ok());
    assert!(std::fs::write(&sentinel, "ORIGINAL").is_ok());
    assert!(std::fs::write(src.join("user.js"), "// theirs\n").is_ok());
    assert!(std::fs::write(sealed.join("data"), "x").is_ok());
    assert!(symlink(&sentinel, sealed.join("link")).is_ok());
    mode(&src.join("user.js"), 0o444);
    mode(&sealed.join("data"), 0o444);
    mode(&sealed, 0o555);

    let dst = base.join("dst");
    let prepared = prepare_copied_firefox_profile(&src, &dst);
    assert!(prepared.is_ok(), "{prepared:?}");
    assert!(std::fs::symlink_metadata(dst.join("sealed/link")).is_err());
    let prefs = std::fs::read_to_string(dst.join("user.js")).unwrap_or_default();
    assert!(prefs.starts_with("// theirs") && prefs.contains("services.sync.enabled"));
    assert_eq!(
        std::fs::read_to_string(&sentinel).ok().as_deref(),
        Some("ORIGINAL")
    );
    assert!(
        std::fs::remove_dir_all(&dst).is_ok(),
        "the copy must be deletable"
    );

    let fifo = src.join("pipe");
    let mut mkfifo = std::process::Command::new("mkfifo");
    mkfifo.arg(&fifo);
    let made = rig_harness::rig_tools::process::Process::start(mkfifo, Default::default())
        .and_then(|p| p.output(Some(Duration::from_secs(5))));
    assert!(made.is_ok_and(|out| out.status.success()));
    let refused = prepare_copied_firefox_profile(&src, &dst);
    assert!(
        matches!(&refused, Err(DesktopError::InvalidArgs(why)) if why.contains("FIFO")),
        "{refused:?}"
    );
    assert!(!dst.exists(), "a refused copy is removed");

    mode(&sealed, 0o755);
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn screenshot_elision_keeps_newest_n_and_preserves_other_tools() {
    let img_msg = |tool: &str, id: &str| -> Option<Message> {
        let name = ToolName::new(tool).ok()?;
        Some(Message::User {
            content: vec![UserContent::ToolResult(MsgToolResult {
                call: CallId::from_wire(id),
                name,
                content: vec![
                    ToolResultContent::text(format!("shot {id}")),
                    ToolResultContent::image_base64(
                        "AAAA".to_owned(),
                        Some(ImageMediaType::PNG),
                        None,
                    ),
                ],
                is_error: false,
            })],
        })
    };

    let msgs: Vec<Message> = [
        img_msg(DESKTOP_TOOL, "c1"),
        img_msg("read", "c2"),
        img_msg(SCREEN_TOOL, "c3"),
        img_msg(SCREEN_TOOL, "c4"),
        img_msg(SCREEN_TOOL, "c5"),
    ]
    .into_iter()
    .flatten()
    .collect();
    assert_eq!(msgs.len(), 5);
    let mut conv = Conversation::from_messages(msgs);

    elide_conversation_screenshots(&mut conv, 2);

    let has_img = |idx: usize| -> bool {
        let Some(msg) = conv.messages().get(idx) else {
            return false;
        };
        let Message::User { content } = msg.as_ref() else {
            return false;
        };
        let Some(UserContent::ToolResult(tr)) = content.first() else {
            return false;
        };
        tr.content
            .iter()
            .any(|p| matches!(p, ToolResultContent::Image(_)))
    };

    assert!(!has_img(0), "oldest desktop screenshot should be elided");
    assert!(has_img(1), "read tool image must be untouched");
    assert!(!has_img(2), "second-oldest screen shot should be elided");
    assert!(has_img(3), "second-newest screen shot kept");
    assert!(has_img(4), "newest screen shot kept");
}

#[test]
fn a_reply_gets_one_screen_action_and_privileged_calls_fail_closed() {
    let screenshot = || serde_json::json!({ "action": "screenshot" });
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("s1", SCREEN_TOOL, screenshot()),
            MockStreamEvent::tool_call("s2", SCREEN_TOOL, screenshot()),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        reply("done"),
    ]);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.init_resource::<ToolOutputs>()
        .init_resource::<Replies>()
        .add_observer(log_tool_outputs)
        .add_observer(
            |added: On<Add<InReply>>, places: Query<&InReply>, mut replies: ResMut<Replies>| {
                replies.0.extend(places.get(added.entity).ok().copied());
            },
        )
        .add_plugins((AgentPlugin, SessionLogPlugin, HiddenDesktopWaylandPlugin));
    app.finish();
    app.update();

    let conflicts = rig_harness::stage_conflicts(app.world_mut());
    assert!(
        conflicts.is_empty(),
        "stage conflicts:\n{}",
        conflicts.join("\n")
    );

    let world = app.world_mut();
    let agent = world
        .query_filtered::<Entity, With<Agent>>()
        .single(world)
        .unwrap_or(Entity::PLACEHOLDER);
    if let Some(connection) = connect(&model) {
        world.entity_mut(agent).insert(connection);
    }
    let ask = Deliver::new(agent, "Look twice.", DeliveryMode::Queue);
    app.world_mut().trigger(ask);
    run_until(&mut app, &wakes, |world| {
        model.request_count() >= 2 && !world.entity(agent).contains::<ActiveTurn>()
    });
    let mut replies = app.world_mut().resource_mut::<Replies>().0.clone();
    replies.sort_by_key(|place| place.at().index);
    let output = |id: &str| app.world().resource::<ToolOutputs>().0.get(id).cloned();
    let second = output("s2").unwrap_or_default();
    assert!(second.contains("only one `screen` action"), "{second}");
    let first = output("s1").unwrap_or_default();
    assert!(first.contains("no hidden desktop is running"), "{first}");

    let name = ToolName::new(DESKTOP_TOOL);
    assert!(name.is_ok());
    let Ok(name) = name else {
        return;
    };
    let args = serde_json::json!({ "action": "clipboard_set", "secret_env": "HOME" });
    let call = ToolCall::from_wire("p1", ToolFunction::new(name, args));
    let privileged = app
        .world_mut()
        .spawn((ToolRequest { call }, ForAgent(agent)))
        .id();
    app.update();
    let refusal = app
        .world()
        .get::<Outcome>(privileged)
        .and_then(|o| o.0.as_ref().err())
        .map(|e| format!("{e:?}"))
        .unwrap_or_default();
    assert!(
        refusal.contains("Needs the user's approval") && refusal.contains("secret environment"),
        "privileged secret_env call must fail closed on approval, got: {refusal}"
    );

    // A second call of the reply admitted in a later pass, as one that supersedes another is,
    // is still refused while the first is present.
    assert_eq!(
        replies.len(),
        2,
        "both screen calls carry their place: {replies:?}"
    );
    let (Some(first), Some(second)) = (replies.first().copied(), replies.get(1).copied()) else {
        return;
    };
    let Ok(screen) = ToolName::new(SCREEN_TOOL) else {
        return;
    };
    let world = app.world_mut();
    let caller = world.spawn_empty().id();
    let call = |world: &mut World, place: InReply| {
        let call = ToolCall::from_wire("g", ToolFunction::new(screen.clone(), screenshot()));
        world
            .spawn((
                ToolRequest { call },
                ForAgent(caller),
                place,
                Decision::default(),
                Admitted,
            ))
            .id()
    };
    let mut guard = Schedule::default();
    guard.add_systems(refuse_batched_screen_calls);
    let kept = call(world, first);
    guard.run(world);
    let superseding = call(world, second);
    guard.run(world);
    // A same-slot successor (same InReply index) is also refused if the original already Started.
    world.entity_mut(kept).insert(Started {
        at: std::time::SystemTime::now(),
    });
    let same_slot_successor = call(world, first);
    guard.run(world);
    let decided = |world: &World, call| {
        world
            .get::<Decision>(call)
            .is_some_and(Decision::is_decided)
    };
    assert!(!decided(world, kept), "the first screen call runs");
    assert!(
        decided(world, superseding),
        "a later second screen call is refused"
    );
    assert!(
        decided(world, same_slot_successor),
        "a same-slot successor after Started must be refused"
    );
}

#[derive(Resource, Default)]
struct Replies(Vec<InReply>);

#[test]
#[ignore = "requires local headless sway, foot, and wl-paste"]
fn live_wayland_desktop_roundtrip_input_unicode_screenshot_clipboard_and_teardown() {
    use std::process::Command;

    use rig_harness::rig_tools::process::{Process, Spawn};

    use crate::schema::MouseButton;
    use crate::supervise::DesktopSession;
    use crate::sway_ipc;

    let cancel = CancelScope::new().token();
    let hub = Arc::new(crate::preview::Hub::default());
    let started = DesktopSession::start(
        crate::schema::Backend::Wayland,
        [1280, 800],
        (&hub, "agent"),
        &cancel,
    );
    assert!(
        started.is_ok(),
        "failed to start headless sway desktop: {:?}",
        started.err()
    );
    let Ok(session) = started else {
        return;
    };
    let state_dir = session.state_dir().to_path_buf();
    let capture_file = state_dir.join("typed.txt");

    let launch_msg = session.launch_argv(
        &[
            "foot".to_owned(),
            "sh".to_owned(),
            "-c".to_owned(),
            format!(
                "IFS= read -r line; printf '%s' \"$line\" > '{}'; sleep 2",
                capture_file.display()
            ),
        ],
        &cancel,
    );
    assert!(
        launch_msg
            .as_ref()
            .is_ok_and(|msg| msg.contains("window appeared")),
        "{launch_msg:?}"
    );
    let windows = sway_ipc::get_windows(session.swaysock());
    assert!(windows.as_ref().is_ok_and(|w| !w.is_empty()));

    let shot = session.engine(&cancel, |e| e.screenshot(None));
    assert!(shot.as_ref().is_ok_and(|s| s.width == 1280
        && s.height == 800
        && s.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n")));
    let click_cancel = cancel.clone();
    assert!(
        session
            .engine(&cancel, move |e| e.click(
                [640, 400],
                MouseButton::Left,
                1,
                &click_cancel
            ))
            .is_ok()
    );

    let cyrillic: String = (0x0410u32..0x0454u32).filter_map(char::from_u32).collect();
    let expected = format!("FirstKey_123 {cyrillic} → ✓");
    let text = format!("{expected}\n");
    let deadline = Instant::now() + Duration::from_secs(30);
    let token = cancel.clone();
    let typed = session.engine_until(deadline, &cancel, move |e| {
        e.type_text(&text, false, deadline, &token)
    });
    assert!(typed.is_ok(), "{typed:?}");

    let mut got = String::new();
    for _ in 0..40 {
        if let Ok(s) = std::fs::read_to_string(&capture_file)
            && !s.is_empty()
        {
            got = s;
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(got, expected);

    let clip = "clip-exact-lI10O-✓";
    assert!(
        session
            .engine(&cancel, move |e| e.clipboard_set(clip.to_owned(), false))
            .is_ok()
    );
    assert_eq!(
        session
            .engine(&cancel, |e| e.clipboard_get())
            .ok()
            .as_deref(),
        Some(clip)
    );
    let mut paste = Command::new("wl-paste");
    paste
        .arg("--no-newline")
        .env_clear()
        .env("PATH", std::env::var("PATH").unwrap_or_default())
        .env("XDG_RUNTIME_DIR", &session.runtime_dir)
        .env("WAYLAND_DISPLAY", session.display_name());
    let external = Process::start(paste, Spawn::default())
        .and_then(|p| p.output(Some(Duration::from_secs(5))));
    assert!(
        external.as_ref().is_ok_and(|out| {
            out.status.success() && String::from_utf8_lossy(&out.stdout) == clip
        })
    );

    assert!(
        session
            .engine(&cancel, |e| e
                .clipboard_set("top-secret-canary".to_owned(), true))
            .is_ok()
    );
    assert!(session.engine(&cancel, |e| e.clipboard_get()).is_err());

    assert!(session.close().is_ok());
    assert!(!state_dir.exists());
}

mod preview {
    use std::os::unix::net::UnixStream;
    use std::sync::Mutex;
    use std::sync::mpsc::{Receiver, Sender, channel};

    use serde_json::{Value, json};

    use super::*;
    use crate::pixels::{ByteOrder, FrameSource, RawFrame};
    use crate::preview::{Hub, MAX_CLIENTS, MAX_REQUEST, Registration, Server};
    use crate::schema::Backend;

    const SIZE: [u32; 2] = [2, 1];

    /// A desktop painted by its test: each send is one change, whose byte fills the screen.
    struct Painted(Arc<Mutex<Receiver<u8>>>, Arc<AtomicUsize>);

    impl Drop for Painted {
        fn drop(&mut self) {
            self.1.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl FrameSource for Painted {
        fn next(&mut self, wanted: &dyn Fn() -> bool) -> Result<Option<RawFrame>, DesktopError> {
            loop {
                let painted = self.0.lock().ok().and_then(|rx| {
                    // Only the newest state of a desktop can be captured.
                    rx.try_iter().last()
                });
                if let Some(shade) = painted {
                    return Ok(Some(RawFrame {
                        data: vec![shade; 8],
                        order: ByteOrder::Bgrx,
                        width: 2,
                        height: 1,
                        stride: 8,
                        y_invert: false,
                        at: Instant::now(),
                    }));
                }
                if !wanted() {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    /// A listed desktop, how to paint it, and how many connections it has open.
    fn desktop(hub: &Arc<Hub>, agent: &str) -> (Registration, Sender<u8>, Arc<AtomicUsize>) {
        let (paint, rx) = channel();
        let rx = Arc::new(Mutex::new(rx));
        let open = Arc::new(AtomicUsize::new(0));
        let opener: Arc<dyn Fn() -> Result<Box<dyn FrameSource>, DesktopError> + Send + Sync> = {
            let open = open.clone();
            Arc::new(move || {
                open.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(Painted(rx.clone(), open.clone())))
            })
        };
        let listed = hub.register(
            agent.to_owned(),
            Backend::Wayland,
            SIZE,
            opener,
            Arc::default(),
        );
        (listed, paint, open)
    }

    /// The value at `pointer`, `Null` when absent.
    fn at(value: &Value, pointer: &str) -> Value {
        value.pointer(pointer).cloned().unwrap_or_default()
    }

    fn eventually(what: &str, check: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !check() {
            assert!(Instant::now() < deadline, "never: {what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A server in a fresh directory, and its socket.
    fn serve(name: &str, hub: &Arc<Hub>) -> (Server, std::path::PathBuf) {
        let path = Server::path_beside(&scratch_dir(name).join("s"));
        let server = Server::start(path.clone(), hub.clone());
        eventually("listening", || server.describe().starts_with("Previews at"));
        (server, path)
    }

    /// A connected viewer; every read and write fails if it could not connect.
    struct Viewer(Option<UnixStream>);

    impl Viewer {
        fn connect(path: &Path) -> Self {
            let stream = UnixStream::connect(path);
            assert!(stream.is_ok(), "{:?}", stream.err());
            let viewer = Self(stream.ok());
            viewer.wait_up_to(Duration::from_secs(5));
            viewer
        }

        fn wait_up_to(&self, time: Duration) {
            let set = self.0.as_ref().map(|s| s.set_read_timeout(Some(time)));
            assert!(matches!(set, Some(Ok(()))));
        }

        fn read(&mut self, len: usize) -> Option<Vec<u8>> {
            let mut bytes = vec![0; len];
            self.0.as_mut()?.read_exact(&mut bytes).ok()?;
            Some(bytes)
        }

        fn read_len(&mut self) -> Option<usize> {
            let bytes = self.read(4)?.try_into().ok()?;
            Some(u32::from_le_bytes(bytes) as usize)
        }

        fn say(&mut self, request: &Value) {
            let json = request.to_string();
            let mut record = (json.len() as u32).to_le_bytes().to_vec();
            record.extend_from_slice(&[0; 4]);
            record.extend_from_slice(json.as_bytes());
            let sent = self.0.as_mut().map(|s| s.write_all(&record));
            assert!(matches!(sent, Some(Ok(()))));
        }

        fn watch(&mut self, sub: u64, desktop: &Value, encoding: &str) {
            self.say(
                &json!({"type": "subscribe", "v": 1, "sub": sub, "desktop": desktop,
                "encoding": encoding, "max_fps": 30}),
            );
        }

        /// The next record, or `Null` when none comes in time or the server hung up.
        fn hear(&mut self) -> (Value, Vec<u8>) {
            let mut record = || {
                let (head, body) = (self.read_len()?, self.read_len()?);
                let head = serde_json::from_slice(&self.read(head)?).ok()?;
                Some((head, self.read(body)?))
            };
            record().unwrap_or_default()
        }

        fn is_silent(&mut self) -> bool {
            self.wait_up_to(Duration::from_millis(250));
            let silent = self.read(1).is_none();
            self.wait_up_to(Duration::from_secs(5));
            silent
        }
    }

    #[test]
    #[ignore = "starts private desktops: requires sway, Xvfb, openbox, foot, and xterm"]
    fn live_previews_follow_each_backend_until_it_closes() {
        use crate::supervise::DesktopSession;

        let cancel = CancelScope::new().token();
        let hub = Arc::new(Hub::default());
        let (_server, path) = serve("rig-hd-pv-live", &hub);
        for (backend, terminal) in [(Backend::Wayland, "foot"), (Backend::X11, "xterm")] {
            let started = DesktopSession::start(backend, [640, 480], (&hub, "agent"), &cancel);
            assert!(started.is_ok(), "{backend:?}: {:?}", started.err());
            let Ok(session) = started else { return };
            let typed = session.state_dir().join("typed.txt");
            let script = format!("read -r l; printf %s \"$l\" > '{}'; cat", typed.display());
            let argv = [terminal, "-e", "sh", "-c", &script].map(str::to_owned);
            let launched = session.launch_argv(&argv, &cancel);
            assert!(
                launched
                    .as_ref()
                    .is_ok_and(|m| m.contains("window appeared")),
                "{backend:?}: {launched:?}"
            );
            let windows = session.windows().unwrap_or_default();
            assert!(!windows.is_empty());
            for window in &windows {
                assert!(session.focus(window.id).is_ok());
            }

            let mut viewer = Viewer::connect(&path);
            let id = at(&viewer.hear().0, "/desktops/0/id");
            viewer.watch(1, &id, "raw");
            let (first, before) = viewer.hear();
            assert_eq!(at(&first, "/type"), "frame", "{backend:?}: {first}");
            assert_eq!(before.len(), 640 * 480 * 4);

            let text = "Preview_1 \u{416}\u{2713}";
            let deadline = Instant::now() + Duration::from_secs(20);
            let token = cancel.clone();
            let keys = session.engine_until(deadline, &cancel, move |e| {
                e.type_text(&format!("{text}\n"), false, deadline, &token)
            });
            assert!(keys.is_ok(), "{backend:?}: {keys:?}");
            eventually("typed", || {
                std::fs::read_to_string(&typed).is_ok_and(|got| got == text)
            });

            viewer.say(&json!({"type": "ack", "sub": 1, "seq": 1}));
            let (second, after) = viewer.hear();
            assert_eq!(at(&second, "/seq"), 2, "{backend:?}: {second}");
            assert!(before != after, "{backend:?}: typing showed nothing");

            let clip = session.engine(&cancel, |e| {
                e.clipboard_set("clip \u{2713}".to_owned(), false)?;
                e.clipboard_get()
            });
            assert_eq!(clip.ok().as_deref(), Some("clip \u{2713}"));

            let state = session.state_dir().to_path_buf();
            assert!(session.close().is_ok());
            assert!(!state.exists());
            viewer.say(&json!({"type": "ack", "sub": 1, "seq": 2}));
            let closed = (0..4).any(|_| at(&viewer.hear().0, "/type") == "closed");
            assert!(closed, "{backend:?}: the viewer was not told");
        }
    }

    #[test]
    fn a_viewer_gets_one_frame_per_ack_and_always_the_newest() {
        let hub = Arc::new(Hub::default());
        let (listed, paint, open) = desktop(&hub, "agent-a");
        let (_server, path) = serve("rig-hd-pv-ack", &hub);
        let mode = std::fs::metadata(&path).map(|m| m.permissions().mode() & 0o777);
        assert_eq!(mode.ok(), Some(0o600));
        let mut viewer = Viewer::connect(&path);
        let (list, _) = viewer.hear();
        assert_eq!(at(&list, "/type"), "desktops");
        assert_eq!(at(&list, "/desktops/0/agent"), "agent-a");
        assert_eq!(at(&list, "/desktops/0/backend"), "wayland");
        let id = at(&list, "/desktops/0/id");
        assert_eq!(open.load(Ordering::SeqCst), 0, "listing captures nothing");

        assert!(paint.send(1).is_ok());
        viewer.watch(7, &id, "raw");
        let (frame, pixels) = viewer.hear();
        assert_eq!(
            (&at(&frame, "/sub"), &at(&frame, "/seq")),
            (&json!(7), &json!(1))
        );
        assert_eq!(at(&frame, "/desktop"), id);
        assert_eq!(pixels, [1, 1, 1, 255, 1, 1, 1, 255]);

        // Without an ack nothing more comes, however much changes; then only the newest does.
        for shade in 2..=9 {
            assert!(paint.send(shade).is_ok());
        }
        assert!(viewer.is_silent());
        viewer.say(&json!({"type": "ack", "sub": 6, "seq": 1}));
        viewer.say(&json!({"type": "ack", "sub": 7, "seq": 5}));
        assert!(viewer.is_silent(), "a stale or unsent ack grants nothing");
        viewer.say(&json!({"type": "ack", "sub": 7, "seq": 1}));
        let (frame, pixels) = viewer.hear();
        assert_eq!(at(&frame, "/seq"), 2);
        assert_eq!(pixels.first(), Some(&9));

        // Hiding lets go of the desktop without ending it, and showing starts afresh.
        viewer.say(&json!({"type": "unsubscribe"}));
        eventually("released", || open.load(Ordering::SeqCst) == 0);
        assert!(paint.send(3).is_ok());
        viewer.watch(8, &id, "png");
        let (frame, png) = viewer.hear();
        assert_eq!(
            (&at(&frame, "/sub"), &at(&frame, "/seq")),
            (&json!(8), &json!(1))
        );
        assert!(png.starts_with(b"\x89PNG"));

        // A replacement has an id of its own and is never switched to by itself.
        viewer.say(&json!({"type": "ack", "sub": 8, "seq": 1}));
        drop(listed);
        let mut heard = vec![viewer.hear().0];
        let (_again, _paint, opened) = desktop(&hub, "agent-a");
        while heard.len() < 3 {
            heard.push(viewer.hear().0);
        }
        let closed = heard.iter().filter(|r| at(r, "/type") == "closed");
        assert_eq!(
            closed.map(|r| at(r, "/sub")).collect::<Vec<_>>(),
            [json!(8)]
        );
        let last = heard.iter().rfind(|r| at(r, "/type") == "desktops");
        assert!(
            last.is_some_and(|r| at(r, "/desktops/0/id") != id),
            "{heard:?}"
        );
        assert_eq!(opened.load(Ordering::SeqCst), 0);
    }

    /// Waits, when `RIG_HD_HOLD` names a directory, for `<dir>/<step>.go` after printing
    /// `STEP=<step>`, so an outside harness can look at a window meanwhile.
    fn hold(step: &str) {
        println!("STEP={step}");
        let Some(dir) = std::env::var_os("RIG_HD_HOLD") else {
            return;
        };
        let go = Path::new(&dir).join(format!("{step}.go"));
        let deadline = Instant::now() + Duration::from_secs(180);
        while !go.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Runs `tool` for `agent` through the plugin's own handler and returns its output text.
    fn call_tool(
        app: &mut App,
        wakes: &Receiver<()>,
        agent: Entity,
        (tool, id): (&str, &str),
        args: Value,
    ) -> Result<String, String> {
        let call = rig_harness_test_support::start_call(app.world_mut(), agent, (tool, id), args);
        let Some(call) = call else {
            return Err("no call".to_owned());
        };
        rig_harness_test_support::run_until(app, wakes, |world| {
            world.get::<Outcome>(call).is_some()
        });
        let text = app.world().resource::<ToolOutputs>().0.get(id).cloned();
        match app.world().get::<Outcome>(call).map(|o| &o.0) {
            Some(Ok(_)) => Ok(text.unwrap_or_default()),
            Some(Err(e)) => Err(format!("{e:?}")),
            None => Err("no outcome".to_owned()),
        }
    }

    /// What the listing says about each desktop: `(agent, id, backend)`.
    fn listed(record: &Value) -> Vec<(String, Value, Value)> {
        let all = record.get("desktops").and_then(Value::as_array);
        let each = all.into_iter().flatten().map(|d| {
            let agent = d.get("agent").and_then(Value::as_str).unwrap_or_default();
            (agent.to_owned(), at(d, "/id"), at(d, "/backend"))
        });
        each.collect()
    }

    /// The next `desktops` record, skipping others; `None` when none comes.
    fn next_listing(viewer: &mut Viewer) -> Option<Vec<(String, Value, Value)>> {
        for _ in 0..64 {
            let (record, _) = viewer.hear();
            match at(&record, "/type").as_str() {
                Some("desktops") => return Some(listed(&record)),
                None => break,
                _ => {}
            }
        }
        None
    }

    /// The owner-served path: the plugin, built in an app whose process names an owner socket,
    /// serves previews beside it, and desktops its `desktop` tool starts are listed under the
    /// calling agent's stable [`AgentId`], which is the id the owner publishes for that agent
    /// (`rig-owner` `project::agents`). The plugin reads `RIG_OWNER_SOCKET` once, when built,
    /// so the test runs itself again in a child process with it set.
    #[test]
    #[ignore = "starts private desktops: requires sway, Xvfb, openbox, foot, and xterm"]
    fn owner_served_desktops_follow_agents_through_the_tool_handlers() {
        use crate::preview::OWNER_SOCKET_ENV;
        use rig_harness::rig_ecs::spawn::spawn_root;
        use rig_harness::rig_tools::process::{Process, Spawn};

        const NAME: &str =
            "tests::preview::owner_served_desktops_follow_agents_through_the_tool_handlers";
        let Some(owner) = std::env::var_os(OWNER_SOCKET_ENV) else {
            let owner = scratch_dir("rig-hd-owner-served").join("owner.sock");
            let exe = std::env::current_exe();
            assert!(exe.is_ok());
            let Ok(exe) = exe else { return };
            let mut child = std::process::Command::new(exe);
            child
                .args([
                    "--exact",
                    NAME,
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(OWNER_SOCKET_ENV, &owner);
            let ran = Process::start(child, Spawn::default())
                .and_then(|p| p.output(Some(Duration::from_secs(240))));
            let shown = ran.as_ref().map(|out| {
                String::from_utf8_lossy(&out.stdout).into_owned()
                    + &String::from_utf8_lossy(&out.stderr)
            });
            assert!(
                ran.as_ref().is_ok_and(|out| out.status.success()),
                "{shown:?}"
            );
            return;
        };
        let path = Server::path_beside(Path::new(&owner));

        let (mut app, wakes) = app_on(&MemoryStore::default());
        app.init_resource::<ToolOutputs>()
            .add_observer(log_tool_outputs)
            .add_plugins((AgentPlugin, SessionLogPlugin, HiddenDesktopWaylandPlugin));
        app.finish();
        app.update();
        let world = app.world_mut();
        let main = world
            .query_filtered::<Entity, With<Agent>>()
            .single(world)
            .unwrap_or(Entity::PLACEHOLDER);
        // An outside harness may name the agent a real owner shows.
        if let Ok(id) = std::env::var("RIG_TEST_AGENT") {
            world.entity_mut(main).insert(AgentId(id));
        }
        let main_id = world.get::<AgentId>(main).map(|id| id.0.clone());
        // The plugin keys a desktop on the calling agent's id alone, as for a sub-agent.
        let worker = spawn_root(world, AgentId("worker-agent".to_owned())).id();
        let Some(main_id) = main_id else { return };

        let mut viewer = Viewer::connect(&{
            let deadline = Instant::now() + Duration::from_secs(5);
            while !path.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            path.clone()
        });
        assert_eq!(next_listing(&mut viewer), Some(vec![]));

        let foot = json!({"action": "launch", "argv": ["foot", "-e", "sh", "-c",
            "echo agent desktop; cat"], "size": [960, 600]});
        let launched = call_tool(&mut app, &wakes, main, (DESKTOP_TOOL, "d1"), foot);
        assert!(
            launched
                .as_ref()
                .is_ok_and(|o| o.contains("window appeared")),
            "{launched:?}"
        );
        let desktops = next_listing(&mut viewer).unwrap_or_default();
        assert_eq!(desktops.len(), 1, "{desktops:?}");
        let Some((agent, id, backend)) = desktops.first().cloned() else {
            return;
        };
        assert_eq!((agent, backend), (main_id.clone(), json!("wayland")));

        viewer.watch(1, &id, "raw");
        let (frame, pixels) = viewer.hear();
        assert_eq!(at(&frame, "/type"), "frame", "{frame}");
        assert_eq!(pixels.len(), 960 * 600 * 4);
        viewer.say(&json!({"type": "ack", "sub": 1, "seq": 1}));
        hold("wayland");

        // The agent's own input path moves the pointer its viewers are told of.
        let click = json!({"action": "click", "at": [700, 420], "screenshot": false});
        let clicked = call_tool(&mut app, &wakes, main, (SCREEN_TOOL, "s1"), click);
        assert!(clicked.is_ok(), "{clicked:?}");
        let mut seq = 1;
        let told = loop {
            let (record, _) = viewer.hear();
            match at(&record, "/type").as_str() {
                Some("pointer") if at(&record, "/presses") == 1 => break record,
                Some("frame") => {
                    seq = at(&record, "/seq").as_u64().unwrap_or(seq);
                    viewer.say(&json!({"type": "ack", "sub": 1, "seq": seq}));
                }
                Some(_) => {}
                None => break Value::Null,
            }
        };
        assert_eq!((at(&told, "/x"), at(&told, "/y")), (json!(700), json!(420)));
        assert_eq!(at(&told, "/desktop"), id);
        hold("clicked");
        let moved = json!({"action": "move", "at": [200, 150], "screenshot": false});
        assert!(call_tool(&mut app, &wakes, main, (SCREEN_TOOL, "s2"), moved).is_ok());
        hold("moved");

        // Another agent's desktop is its own, listed beside the main one's.
        let xterm = json!({"action": "launch", "argv": ["xterm", "-e", "sh", "-c", "cat"],
            "backend": "x11", "size": [640, 480]});
        let second = call_tool(&mut app, &wakes, worker, (DESKTOP_TOOL, "d2"), xterm);
        assert!(second.is_ok(), "{second:?}");
        let both = loop {
            match next_listing(&mut viewer) {
                Some(desktops) if desktops.len() != 2 => {}
                desktops => break desktops.unwrap_or_default(),
            }
        };
        let mut agents: Vec<_> = both
            .iter()
            .map(|(a, _, b)| (a.clone(), b.to_string()))
            .collect();
        agents.sort();
        let mut expected = vec![
            (main_id.clone(), "\"wayland\"".to_owned()),
            ("worker-agent".to_owned(), "\"x11\"".to_owned()),
        ];
        expected.sort();
        assert_eq!(agents, expected);

        // `/desktop close` ends the main agent's; its viewer is told, and only it goes.
        app.world_mut()
            .trigger(rig_harness::rig_ecs::commands::RunCommand::new(
                main,
                "desktop close",
            ));
        app.update();
        assert!(
            app.world().get::<LiveDesktop>(main).is_none(),
            "`/desktop close` kept it"
        );
        let mut closed = false;
        let left = loop {
            let (record, _) = viewer.hear();
            match at(&record, "/type").as_str() {
                Some("closed") => closed = true,
                Some("desktops") if listed(&record).len() == 1 => break listed(&record),
                Some("frame") => {
                    let seq = at(&record, "/seq");
                    viewer.say(&json!({"type": "ack", "sub": 1, "seq": seq}));
                }
                Some(_) => {}
                None => break vec![],
            }
            if std::env::var_os("RIG_HD_TRACE").is_some() {
                println!("heard {record}");
            }
            app.update();
        };
        assert!(closed || at(&viewer.hear().0, "/type") == "closed");
        assert_eq!(left.first().map(|d| d.0.as_str()), Some("worker-agent"));

        // Despawning an agent, as ending a sub-agent does, ends its desktop too.
        app.world_mut().entity_mut(worker).despawn();
        app.update();
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut gone = false;
        while !gone && Instant::now() < deadline {
            gone = next_listing(&mut viewer).is_some_and(|left| left.is_empty());
        }
        assert!(gone, "the worker's desktop outlived it");

        // Exiting stops serving.
        drop(app);
        let deadline = Instant::now() + Duration::from_secs(5);
        while path.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!path.exists(), "the socket outlived the app");
    }

    #[test]
    fn the_pointer_is_told_when_it_moves_even_on_an_unchanged_screen() {
        use crate::preview::Pointer;
        use crate::schema::MouseButton;

        let hub = Arc::new(Hub::default());
        let (paint, rx) = channel();
        let rx = Arc::new(Mutex::new(rx));
        let opener: Arc<dyn Fn() -> Result<Box<dyn FrameSource>, DesktopError> + Send + Sync> =
            Arc::new(move || Ok(Box::new(Painted(rx.clone(), Arc::new(AtomicUsize::new(1))))));
        let pointer = Arc::new(Pointer::default());
        let _listed = hub.register(
            "agent-a".to_owned(),
            Backend::X11,
            SIZE,
            opener,
            pointer.clone(),
        );
        let (_server, path) = serve("rig-hd-pv-pointer", &hub);
        let mut viewer = Viewer::connect(&path);
        let id = at(&viewer.hear().0, "/desktops/0/id");
        viewer.watch(3, &id, "raw");
        assert!(viewer.is_silent(), "no pointer before the agent moves it");
        assert!(paint.send(1).is_ok());
        assert_eq!(at(&viewer.hear().0, "/type"), "frame");

        // Nothing is told while a frame awaits its ack, then the newest pointer is.
        pointer.moved([1, 0]);
        assert!(viewer.is_silent());
        viewer.say(&json!({"type": "ack", "sub": 3, "seq": 1}));
        let (told, payload) = viewer.hear();
        assert!(payload.is_empty());
        assert_eq!(at(&told, "/type"), "pointer");
        assert_eq!(
            (at(&told, "/sub"), at(&told, "/desktop")),
            (json!(3), id.clone())
        );
        assert_eq!((at(&told, "/x"), at(&told, "/y")), (json!(1), json!(0)));
        assert_eq!(
            (at(&told, "/buttons"), at(&told, "/presses")),
            (json!(0), json!(0))
        );

        // A click on a screen that never changes is still seen, however coalesced.
        pointer.button(MouseButton::Right, true);
        pointer.button(MouseButton::Right, false);
        let mut last = viewer.hear().0;
        while at(&last, "/buttons") != json!(0) || at(&last, "/presses") != json!(1) {
            assert_eq!(at(&last, "/type"), "pointer", "{last}");
            last = viewer.hear().0;
        }
        assert!(viewer.is_silent(), "an unchanged pointer is told once");

        // A later viewer learns where it is at once.
        let mut late = Viewer::connect(&path);
        let _ = late.hear();
        late.watch(1, &id, "png");
        let (told, _) = late.hear();
        assert_eq!(at(&told, "/type"), "pointer");
        assert_eq!(at(&told, "/presses"), 1);
    }

    #[test]
    fn a_stalled_viewer_holds_up_neither_others_nor_the_desktop() {
        let hub = Arc::new(Hub::default());
        let (listed, paint, _) = desktop(&hub, "agent-a");
        let (_server, path) = serve("rig-hd-pv-stall", &hub);
        let mut stalled = Viewer::connect(&path);
        let mut viewer = Viewer::connect(&path);
        let id = at(&viewer.hear().0, "/desktops/0/id");
        let _ = stalled.hear();
        stalled.watch(1, &id, "raw");
        assert!(paint.send(1).is_ok());
        assert_eq!(at(&stalled.hear().0, "/type"), "frame");
        viewer.watch(1, &id, "raw");
        for seq in 1..=3 {
            assert!(paint.send(seq).is_ok());
            assert_eq!(at(&viewer.hear().0, "/seq"), seq);
            viewer.say(&json!({"type": "ack", "sub": 1, "seq": seq}));
        }
        let began = Instant::now();
        drop(listed);
        assert!(began.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn broken_requests_are_refused_and_clients_are_bounded() {
        let hub = Arc::new(Hub::default());
        let (server, path) = serve("rig-hd-pv-bad", &hub);
        let subscribe = |v: u32, fps: u32| {
            json!({"type": "subscribe", "v": v, "sub": 1, "desktop": "x", "encoding": "png",
                "max_fps": fps})
        };
        for bad in [
            json!({"type": "click", "at": [1, 1]}),
            subscribe(2, 10),
            subscribe(1, 0),
            subscribe(1, 1000),
            json!("x".repeat(MAX_REQUEST)),
        ] {
            let mut viewer = Viewer::connect(&path);
            let _ = viewer.hear();
            viewer.say(&bad);
            let (error, _) = viewer.hear();
            assert_eq!(
                (&at(&error, "/type"), &at(&error, "/sub")),
                (&json!("error"), &Value::Null)
            );
            assert_eq!(viewer.hear().0, Value::Null, "then it hangs up");
        }
        // One that is gone only ends its subscription.
        let mut viewer = Viewer::connect(&path);
        let _ = viewer.hear();
        viewer.watch(4, &json!("gone"), "png");
        assert_eq!(at(&viewer.hear().0, "/type"), "closed");
        drop(viewer);

        let full = || {
            let mut viewers: Vec<_> = (0..MAX_CLIENTS).map(|_| Viewer::connect(&path)).collect();
            viewers
                .iter_mut()
                .all(|viewer| at(&viewer.hear().0, "/type") == "desktops")
                && at(&Viewer::connect(&path).hear().0, "/type") == "error"
        };
        eventually("every place is served and one more refused", full);

        // Its socket is not taken while it listens, and goes with it.
        let rival = Server::start(path.clone(), hub.clone());
        std::thread::sleep(Duration::from_millis(100));
        assert!(rival.describe().starts_with("Previews starting"));
        drop(rival);
        assert!(path.exists());
        drop(server);
        assert!(!path.exists());

        // One left by a crash is replaced; anything else there is left alone.
        drop(UnixListener::bind(&path));
        let again = Server::start(path.clone(), hub.clone());
        eventually("replaced", || again.describe().starts_with("Previews at"));
        drop(again);
        assert!(std::fs::write(&path, b"mine").is_ok());
        let refused = Server::start(path.clone(), hub);
        eventually("refused", || refused.describe().contains("unavailable"));
        drop(refused);
        assert_eq!(std::fs::read(&path).ok().as_deref(), Some(&b"mine"[..]));
    }

    #[test]
    fn frames_are_unpacked_whatever_their_layout_and_cursors_are_clipped() {
        // Two rows of one BGRX pixel, padded to 8 bytes, bottom row first.
        let frame = RawFrame {
            data: vec![1, 2, 3, 0, 9, 9, 9, 9, 4, 5, 6, 0, 9, 9, 9, 9],
            order: ByteOrder::Bgrx,
            width: 1,
            height: 2,
            stride: 8,
            y_invert: true,
            at: Instant::now(),
        };
        assert_eq!(
            frame.to_rgba().ok().as_deref(),
            Some(&[6, 5, 4, 255, 3, 2, 1, 255][..])
        );
        let short = RawFrame { height: 3, ..frame };
        assert!(short.to_rgba().is_err());

        let mut screen = vec![100u8; 4 * 4];
        let opaque = 0xff01_0203;
        crate::x11::draw_cursor(&mut screen, [2, 2], &[opaque, 0, 0, opaque], 2, [-1, -1]);
        assert_eq!(screen.get(..4), Some(&[3, 2, 1, 100][..]));
        assert!(screen.iter().skip(4).all(|b| *b == 100));
    }

    #[test]
    fn an_x11_program_sees_only_its_private_display() {
        let dir = scratch_dir("rig-hd-x11-env");
        let auth = dir.join("xauthority");
        let cookie = crate::x11::write_authority(&auth).unwrap_or_default();
        assert_ne!(cookie, [0; 16]);
        assert!(crate::x11::write_authority(&auth).is_err(), "never reused");
        let mode = std::fs::metadata(&auth).map(|m| m.permissions().mode() & 0o777);
        assert_eq!(mode.ok(), Some(0o600));
        let server = crate::x11::XServer::new(4242, auth.clone(), cookie, [640, 480]);
        let mut env = build_allowlist_env(&dir, &dir, &dir.join("sway.sock"), None, None);
        crate::supervise::add_x11_env(&mut env, &server);
        assert_eq!(env.get("DISPLAY").map(String::as_str), Some(":4242"));
        assert_eq!(env.get("XAUTHORITY").map(Path::new), Some(auth.as_path()));
        assert!(!env.contains_key("WAYLAND_DISPLAY") && !env.contains_key("SWAYSOCK"));
    }
}
