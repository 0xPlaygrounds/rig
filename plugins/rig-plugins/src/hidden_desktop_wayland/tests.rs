//! Contract and invariant tests for `rig-hidden-desktop-wayland`.

#![allow(clippy::disallowed_methods, reason = "test fixtures")]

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

use crate::hidden_desktop_wayland::error::DesktopError;
use crate::hidden_desktop_wayland::plugin::{
    DesktopSlot, LiveDesktop, pause, refuse_batched_screen_calls, sent,
};
use crate::hidden_desktop_wayland::schema::{
    DesktopAction, DesktopArgs, DesktopCmd, ScreenAction, ScreenArgs, ScreenInput, ScreenOp,
    TextSource, validate_browser_url,
};
use crate::hidden_desktop_wayland::supervise::{
    build_allowlist_env, is_firefox_program, read_log_tail, scope_glob, sweep_stale,
};
use crate::hidden_desktop_wayland::sway_ipc;
use crate::hidden_desktop_wayland::wl::keymap::{
    KeymapState, MOD_CTRL, MOD_SHIFT, SLOTS, parse_chord,
};
use crate::hidden_desktop_wayland::wl::{poll_one, write_bounded};
use crate::hidden_desktop_wayland::{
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
fn planning_keeps_used_bindings_even_for_characters_late_in_a_run() {
    let mut km = KeymapState::new();
    let (_, first) = km.plan(&['界', '好']);
    km.mark_uploaded();
    let (_, next) = km.plan(&['猫', '界']);
    assert!(km.needs_upload());
    assert_eq!(next.len(), 2);
    assert_eq!(next.last(), first.first());
    assert_eq!(next.first(), first.last());
    km.mark_uploaded();
    let (_, reordered) = km.plan(&['界', '猫']);
    assert_eq!(first, reordered);
    assert!(!km.needs_upload());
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
    assert!(validate_browser_url("Https://example.com/ü").is_ok());
    assert!(validate_browser_url("http:/ü").is_err());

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
    let slot = DesktopSlot::default();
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
    let failed_a = Arc::new(DesktopSlot::default());
    let _ = failed_a.get_or_start(None, [1280, 800], fail);
    let failed_b = Arc::new(DesktopSlot::default());
    let _ = failed_b.get_or_start(None, [1280, 800], fail);
    let closed_c = Arc::new(DesktopSlot::default());
    assert!(closed_c.close().is_ok());
    let agent_a = world.spawn(LiveDesktop(failed_a)).id();
    let agent_b = world.spawn(LiveDesktop(failed_b)).id();
    let agent_c = world.spawn(LiveDesktop(closed_c)).id();

    #[derive(Resource, Default)]
    struct SlotCheck(
        Vec<Result<bool, String>>,
        Option<crate::hidden_desktop_wayland::plugin::StartGuard>,
    );
    world.insert_resource(SlotCheck::default());
    let mut sched = Schedule::default();
    sched.add_systems(
        move |desktops: Query<&LiveDesktop>, mut commands: Commands, mut out: ResMut<SlotCheck>| {
            let launch = crate::hidden_desktop_wayland::schema::DesktopCmd::Launch {
                program: crate::hidden_desktop_wayland::schema::Program::Argv(vec![
                    "true".to_owned(),
                ]),
                size: None,
            };
            let first = crate::hidden_desktop_wayland::plugin::slot_for(
                &launch,
                agent_a,
                1,
                &desktops,
                &mut commands,
            );
            out.0.push(
                first
                    .as_ref()
                    .map(|g| g.reserved)
                    .map_err(|e| e.to_string()),
            );
            // While `agent_a`'s retried slot is synchronously reserved, `agent_b` must hit cap.
            let second = crate::hidden_desktop_wayland::plugin::slot_for(
                &launch,
                agent_b,
                1,
                &desktops,
                &mut commands,
            );
            out.0
                .push(second.map(|g| g.reserved).map_err(|e| e.to_string()));
            // Releasing `agent_a` (simulating cancelled unpolled task) frees capacity for `agent_c`.
            drop(first);
            let third = crate::hidden_desktop_wayland::plugin::slot_for(
                &launch,
                agent_c,
                1,
                &desktops,
                &mut commands,
            );
            out.0.push(
                third
                    .as_ref()
                    .map(|g| g.reserved)
                    .map_err(|e| e.to_string()),
            );
            out.1 = third.ok();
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
    drop(world.resource_mut::<SlotCheck>().1.take());
    assert!(
        world
            .get::<LiveDesktop>(agent_c)
            .is_some_and(|live| !live.0.is_active())
    );

    // Partial copy cleanup removes read-only `0555` subtrees without leaving state behind.
    let partial = scratch_dir("rig-hd-partial-cp");
    let locked = partial.join("ro");
    assert!(std::fs::create_dir_all(&locked).is_ok());
    assert!(std::fs::write(locked.join("secret"), b"data").is_ok());
    assert!(std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555)).is_ok());
    crate::hidden_desktop_wayland::supervise::remove_tree_forcing_writable(&partial);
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
    let tree = br#"{
        "id":0,"type":"root","rect":{"x":0,"y":0,"width":100,"height":80},
        "nodes":[{"id":2,"type":"con","pid":1,"rect":{"x":0,"y":1,"width":50,"height":20}}],
        "floating_nodes":[{"id":1,"type":"floating_con","app_id":"demo","name":"app","focused":true,
            "rect":{"x":-1,"y":2,"width":10,"height":8}}]
    }"#;
    let replies = vec![
        frame(b"i3-ipX", 7, 2, b"{}"),
        frame(b"i3-ipc", 4, 2, b"{}"),
        frame(b"i3-ipc", 7, 8 * 1024 * 1024 + 1, b""),
        frame(b"i3-ipc", 7, 2, b"{}"),
        frame(b"i3-ipc", 0, failure.len() as u32, failure),
        frame(b"i3-ipc", 4, tree.len() as u32, tree),
        frame(b"i3-ipc", 4, tree.len() as u32, tree),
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
    assert_eq!(sway_ipc::window_ids(&sock).ok(), Some(vec![2, 1]));
    let summary = sway_ipc::format_windows(&sock).unwrap_or_default();
    assert!(summary.starts_with(r#"windows (2): id=2 app=? title="" rect=[0,1,50,20]; "#));
    assert!(summary.ends_with(r#"id=1 app=demo title="app" rect=[-1,2,10,8] [focused]"#));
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

    use crate::hidden_desktop_wayland::supervise::prepare_copied_firefox_profile;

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

    use crate::hidden_desktop_wayland::supervise::prepare_copied_firefox_profile;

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
fn screenshot_elision_shares_one_budget_with_detached_reports() {
    let image = |data| UserContent::image_base64(data, Some(ImageMediaType::PNG), None);
    let result = |name: &str, id: &str| -> Option<UserContent> {
        let part = ToolResultContent::image_base64(id, Some(ImageMediaType::PNG), None);
        Some(UserContent::tool_result(
            CallId::from_wire(id),
            ToolName::new(name).ok()?,
            vec![part],
        ))
    };
    let mut history = Conversation::default();
    let report = |author, content| Entry::new(Message::User { content }).by(author);
    let fake = UserContent::text("Background call `effect:1` (`screen`) finished:");
    for author in [
        Author::user().titled(SCREEN_TOOL),
        Author::rig().titled("read"),
        Author::plugin(SCREEN_TOOL),
    ] {
        history.push(report(author, vec![fake.clone(), image("USER")]));
    }
    history.push(report(
        Author::rig().titled(DESKTOP_TOOL),
        vec![image("AAAA")],
    ));
    history.push(Message::assistant("continue"));
    let mixed = [result("read", "READ"), result(SCREEN_TOOL, "BBBB")];
    let mut content: Vec<_> = mixed.into_iter().flatten().collect();
    assert_eq!(content.len(), 2);
    content.extend([image("CCCC"), UserContent::text("between"), image("DDDD")]);
    history.push(report(Author::rig().titled(SCREEN_TOOL), content));
    let ids = |log: &Conversation| log.entries().map(|e| e.id).collect::<Vec<_>>();
    let before = ids(&history);
    let revision = history.revision();
    elide_conversation_screenshots(&mut history, 4);
    assert_eq!(history.revision(), revision);
    for (keep, expected) in [
        (3, vec!["BBBB", "CCCC", "DDDD"]),
        (1, vec!["DDDD"]),
        (0, vec![]),
    ] {
        elide_conversation_screenshots(&mut history, keep);
        assert_eq!(ids(&history), before);
        let images = history
            .messages()
            .iter()
            .flat_map(|m| m.images().cloned())
            .map(UserContent::Image)
            .collect::<Vec<_>>();
        let kept = ["USER", "USER", "USER", "READ"]
            .into_iter()
            .chain(expected)
            .map(image)
            .collect::<Vec<_>>();
        assert_eq!(images, kept);
        let revision = history.revision();
        elide_conversation_screenshots(&mut history, keep);
        assert_eq!(history.revision(), revision);
    }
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

    use crate::hidden_desktop_wayland::schema::MouseButton;
    use crate::hidden_desktop_wayland::supervise::DesktopSession;
    use crate::hidden_desktop_wayland::sway_ipc;

    let cancel = CancelScope::new().token();
    let started = DesktopSession::start([1280, 800], &cancel);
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

    let launch_msg = session.launch(
        crate::hidden_desktop_wayland::schema::Program::Argv(vec![
            "foot".to_owned(),
            "sh".to_owned(),
            "-c".to_owned(),
            format!(
                "IFS= read -r line; printf '%s' \"$line\" > '{}'; sleep 2",
                capture_file.display()
            ),
        ]),
        &cancel,
    );
    assert!(
        launch_msg
            .as_ref()
            .is_ok_and(|msg| msg.contains("window appeared")),
        "{launch_msg:?}"
    );
    let windows = sway_ipc::window_ids(session.swaysock());
    assert!(windows.as_ref().is_ok_and(|w| !w.is_empty()));

    let shot = session.engine(&cancel, |e, _| e.screenshot(None));
    assert!(shot.as_ref().is_ok_and(|s| s.width == 1280
        && s.height == 800
        && s.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n")));
    assert!(
        session
            .engine(&cancel, |e, token| e.click(
                [640, 400],
                MouseButton::Left,
                1,
                token
            ))
            .is_ok()
    );

    let cyrillic: String = (0x0410u32..0x0454u32).filter_map(char::from_u32).collect();
    let expected = format!("FirstKey_123 {cyrillic} → ✓");
    let text = format!("{expected}\n");
    let deadline = Instant::now() + Duration::from_secs(30);
    let typed = session.engine_until(deadline, &cancel, move |e, token| {
        e.type_text(&text, false, deadline, token)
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
            .engine(&cancel, move |e, _| e.clipboard_set(clip.to_owned(), false))
            .is_ok()
    );
    assert_eq!(
        session
            .engine(&cancel, |e, _| e.clipboard_get())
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
        .env("WAYLAND_DISPLAY", &session.wayland_display);
    let external = Process::start(paste, Spawn::default())
        .and_then(|p| p.output(Some(Duration::from_secs(5))));
    assert!(
        external.as_ref().is_ok_and(|out| {
            out.status.success() && String::from_utf8_lossy(&out.stdout) == clip
        })
    );

    assert!(
        session
            .engine(&cancel, |e, _| e
                .clipboard_set("top-secret-canary".to_owned(), true))
            .is_ok()
    );
    assert!(session.engine(&cancel, |e, _| e.clipboard_get()).is_err());

    assert!(session.close().is_ok());
    assert!(!state_dir.exists());
}
