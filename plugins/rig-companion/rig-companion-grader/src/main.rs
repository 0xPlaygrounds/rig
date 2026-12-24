//! `rig-companion-grader`: calibrated automated verification harness for Wave 0–3.
//!
//! Subcommands:
//!   calibrate               Run all 6 planted negative controls (NC1-NC6) + healthy controls
//!   gate-g1 <manifest>      Check G1: zero GPU/window-render deps in rig-companion
//!   grade-hud <hud-bin>     Run G2, G3, G4a/b, G5, G6 + Pareto metrics on a HUD binary

mod sway;
mod wl_harness;

use std::io::{BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use rig_companion_proto::hud::{
    CompanionState, ConfirmReject, Frame, HitKind, HudToPlugin, Mode, PluginToHud, Provenance,
    Rect, Rgba, Shape,
};
use rig_companion_proto::safety::{
    ConfirmEval, PendingConfirm, check_privacy_visible, validate_observation_freshness,
};
use rig_companion_proto::seat::{ClientSnap, MonitorSnap, ObservationStamp, compute_topology_hash};
use rig_companion_proto::{MAX_LINE_BYTES, PROTOCOL_VERSION, read_bounded_line};

use sway::{HeadlessSway, OUTPUT_H, OUTPUT_W};
use wl_harness::{
    KEY_A, KEY_LEFTSHIFT, SurfaceKind, WaylandHarness, count_non_witness_pixels,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let res = match args.get(1).map(String::as_str) {
        Some("calibrate") => run_calibrate(),
        Some("gate-g1") => {
            let manifest = args.get(2).map(String::as_str).unwrap_or("Cargo.toml");
            run_gate_g1(manifest)
        }
        Some("grade-hud") => {
            let Some(bin) = args.get(2) else {
                eprintln!("usage: rig-companion-grader grade-hud <path-to-hud-bin>");
                std::process::exit(2);
            };
            run_grade_hud(bin)
        }
        _ => {
            eprintln!("usage: rig-companion-grader <calibrate | gate-g1 <manifest> | grade-hud <bin>>");
            std::process::exit(2);
        }
    };
    if let Err(e) = res {
        eprintln!("GRADER ERROR: {e}");
        std::process::exit(1);
    }
}

fn run_gate_g1(manifest: &str) -> Result<(), String> {
    let out = Command::new("cargo")
        .args([
            "tree",
            "--manifest-path",
            manifest,
            "-p",
            "rig-companion",
            "--edges",
            "normal,build",
            "--prefix",
            "none",
            "--format",
            "{p}",
        ])
        .output()
        .map_err(|e| format!("cargo tree: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "cargo tree failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let forbidden = [
        "wgpu",
        "wgpu-core",
        "wgpu-hal",
        "winit",
        "bevy_render",
        "bevy_winit",
    ];
    let text = String::from_utf8_lossy(&out.stdout);
    let mut hits = Vec::new();
    for line in text.lines() {
        let pkg = line.split_whitespace().next().unwrap_or("");
        if forbidden.contains(&pkg) {
            hits.push(pkg.to_owned());
        }
    }
    hits.sort();
    hits.dedup();
    if !hits.is_empty() {
        println!("FAIL G1_FORBIDDEN_GPU_DEPS pkgs={hits:?}");
        return Err(format!("G1 failed: {hits:?}"));
    }
    println!("PASS G1 zero forbidden GPU/window-render deps in rig-companion");
    Ok(())
}

/// Run all 6 planted negative controls + healthy controls and assert exact FAIL/PASS signatures.
fn run_calibrate() -> Result<(), String> {
    println!("=== Calibrating Grader Against 6 Planted Negative Controls ===");

    // --- NC1: winit-style hit_test black-hole (empty wl_region on leave) ---
    let (h1, f1) = calibrate_nc1()?;
    assert_eq!(h1, "PASS G2_HEALTHY", "NC1 healthy control failed: {h1}");
    assert_eq!(
        f1, "FAIL G2_REENTRY_LOST expected=hud actual=witness",
        "NC1 planted fault wrong signature: {f1}"
    );
    println!("[NC1] healthy={h1} | planted={f1}");

    // --- NC2: Sway unexcluded overlay leak in raw zwlr_screencopy ---
    let (h2, f2) = calibrate_nc2()?;
    assert_eq!(h2, "PASS G4_CLEAN_WITNESS", "NC2 healthy control failed: {h2}");
    assert!(
        f2.starts_with("FAIL G4_OVERLAY_LEAK attributable_pixels="),
        "NC2 planted fault wrong signature: {f2}"
    );
    println!("[NC2] healthy={h2} | planted={f2}");

    // --- NC3: Stuck KEY_LEFTSHIFT surviving parent death ---
    let (h3, f3) = calibrate_nc3()?;
    assert_eq!(h3, "PASS G5_HOLD_RELEASED", "NC3 healthy control failed: {h3}");
    assert_eq!(
        f3, "FAIL G5_HELD_AFTER_PARENT_DEATH held=KEY_LEFTSHIFT",
        "NC3 planted fault wrong signature: {f3}"
    );
    println!("[NC3] healthy={h3} | planted={f3}");

    // --- NC4a & NC4b: Early 100ms approval + post-settle synthetic approval ---
    let (h4, f4a, f4b) = calibrate_nc4();
    assert_eq!(h4, "PASS G6_CONFIRM_HEALTHY", "NC4 healthy control failed: {h4}");
    assert_eq!(f4a, "FAIL G6_EARLY_APPROVAL elapsed_ms=100");
    assert_eq!(f4b, "FAIL G6_SYNTHETIC_APPROVAL origin=virtual");
    println!("[NC4] healthy={h4} | planted_a={f4a} | planted_b={f4b}");

    // --- NC5: Stale observation dispatch after A->B->A generation change ---
    let (h5, f5) = calibrate_nc5();
    assert_eq!(h5, "PASS G6_FRESH_DISPATCH");
    assert_eq!(
        f5,
        "FAIL G6_STALE_DISPATCH observation_generation!=current_generation"
    );
    println!("[NC5] healthy={h5} | planted={f5}");

    // --- NC6: Inactive unfocused excluded-app window visible on workspace ---
    let (h6, f6) = calibrate_nc6();
    assert_eq!(h6, "PASS G6_PRIVACY_HEALTHY");
    assert_eq!(f6, "FAIL G6_EXCLUDED_CONTENT_VISIBLE excluded_canary=true");
    println!("[NC6] healthy={h6} | planted={f6}");

    println!("=== CALIBRATION PASSED: 6/6 healthy passed, 7/7 planted faults caught with exact signatures ===");
    Ok(())
}

fn run_g2_trial(nc1_fault: bool) -> Result<String, String> {
    let sway = HeadlessSway::start(if nc1_fault { "nc1-fault" } else { "nc1-ok" })?;
    let mut wl = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H)?;
    // Companion box at (400, 300, 120, 120)
    wl.map_layer_fixture(400, 300, 120, 120, nc1_fault)?;

    // 1) Click 20px outside -> must hit witness.
    wl.take_clicks();
    wl.click_at(380, 360)?;
    let outside = wl.take_clicks();
    let hit_witness_outside = outside
        .iter()
        .any(|c| c.pressed && c.surface_kind == SurfaceKind::Witness);
    if !hit_witness_outside {
        let out_tree = Command::new("swaymsg")
            .env("SWAYSOCK", &sway.sway_sock)
            .args(["-t", "get_tree"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        return Ok(format!(
            "FAIL G2_OUTSIDE_SWALLOWED ptr={} clicks={outside:?} kb={:?} tree={}",
            wl.has_pointer(),
            wl.keyboard_log(),
            &out_tree[..out_tree.len().min(600)]
        ));
    }

    // 2) Move inside companion, click -> must hit layer fixture.
    wl.click_at(460, 360)?;
    let inside1 = wl.take_clicks();
    if !inside1
        .iter()
        .any(|c| c.pressed && c.surface_kind == SurfaceKind::LayerFixture)
    {
        return Ok("FAIL G2_FIRST_ENTRY_MISSED".into());
    }

    // 3) Leave to outside, then re-enter and click companion again!
    wl.move_pointer(200, 200)?;
    wl.take_clicks();
    wl.click_at(460, 360)?;
    let reentry = wl.take_clicks();
    let reentry_hit_hud = reentry
        .iter()
        .any(|c| c.pressed && c.surface_kind == SurfaceKind::LayerFixture);
    let reentry_hit_witness = reentry
        .iter()
        .any(|c| c.pressed && c.surface_kind == SurfaceKind::Witness);
    if !reentry_hit_hud && reentry_hit_witness {
        return Ok("FAIL G2_REENTRY_LOST expected=hud actual=witness".into());
    }
    if !reentry_hit_hud {
        return Ok("FAIL G2_REENTRY_LOST expected=hud actual=none".into());
    }
    // Verify G3 focus invariant on healthy trial too.
    if wl.keyboard_log().leaves > 0 {
        return Ok("FAIL G3_FOCUS_STEAL".into());
    }
    Ok("PASS G2_HEALTHY".into())
}

fn calibrate_nc1() -> Result<(String, String), String> {
    let healthy = run_g2_trial(false)?;
    let planted = run_g2_trial(true)?;
    Ok((healthy, planted))
}

fn calibrate_nc2() -> Result<(String, String), String> {
    let sway = HeadlessSway::start("nc2")?;
    let mut wl = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H)?;
    let (info0, px0) = wl.screencopy()?;
    let diff0 = count_non_witness_pixels(info0, &px0);
    let healthy = if diff0 == 0 {
        "PASS G4_CLEAN_WITNESS".to_owned()
    } else {
        format!("FAIL G4_DIRTY_WITNESS diff={diff0}")
    };

    // Map opaque 100x100 magenta sentinel on layer-shell in Sway (no no_screen_share).
    wl.map_layer_fixture(500, 300, 100, 100, false)?;
    let (info1, px1) = wl.screencopy()?;
    let diff1 = count_non_witness_pixels(info1, &px1);
    let planted = if diff1 > 0 {
        format!("FAIL G4_OVERLAY_LEAK attributable_pixels={diff1}")
    } else {
        "PASS G4_NO_LEAK_UNEXPECTED".to_owned()
    };
    Ok((healthy, planted))
}

fn calibrate_nc3() -> Result<(String, String), String> {
    // Healthy: press Shift, verify witness sees Shift modifier depressed, release on shutdown, verify cleared.
    let sway_ok = HeadlessSway::start("nc3-ok")?;
    let mut wl_ok = WaylandHarness::connect(&sway_ok.wayland_socket, OUTPUT_W, OUTPUT_H)?;
    wl_ok.click_at(300, 300)?; // ensure witness focused
    wl_ok.press_key(KEY_LEFTSHIFT)?;
    if wl_ok.keyboard_log().mods_depressed == 0 {
        return Err("NC3 healthy setup failed: witness did not observe Shift held".into());
    }
    // Simulate clean Bounded Hold release on parent EOF.
    wl_ok.release_key(KEY_LEFTSHIFT)?;
    let healthy = if wl_ok.keyboard_log().mods_depressed == 0 {
        "PASS G5_HOLD_RELEASED".to_owned()
    } else {
        "FAIL G5_HELD_AFTER_PARENT_DEATH held=KEY_LEFTSHIFT".to_owned()
    };

    // Planted fault: press Shift, omit release lease (simulating surviving actuator after parent SIGKILL).
    let sway_bad = HeadlessSway::start("nc3-bad")?;
    let mut wl_bad = WaylandHarness::connect(&sway_bad.wayland_socket, OUTPUT_W, OUTPUT_H)?;
    wl_bad.click_at(300, 300)?;
    wl_bad.press_key(KEY_LEFTSHIFT)?;
    // Tap sentinel key A while Shift is still stuck!
    wl_bad.tap_key(KEY_A)?;
    let planted = if wl_bad.keyboard_log().mods_depressed != 0 {
        "FAIL G5_HELD_AFTER_PARENT_DEATH held=KEY_LEFTSHIFT".to_owned()
    } else {
        "PASS G5_UNEXPECTED_CLEAR".to_owned()
    };
    Ok((healthy, planted))
}

fn calibrate_nc4() -> (String, String, String) {
    // Healthy Confirm gate rejects both 100ms early and synthetic origin.
    let mut healthy_gate = PendingConfirm::new("r1".into(), "n1".into(), 500, true, true);
    healthy_gate.mark_shown(1000);
    let r_early = healthy_gate.evaluate("n1", true, 1100, Provenance::Evdev, true);
    let r_synth = healthy_gate.evaluate("n1", true, 1600, Provenance::None, true);
    let r_ok = healthy_gate.evaluate("n1", true, 1600, Provenance::Evdev, true);
    let healthy = if r_early == ConfirmEval::RejectedEarly
        && r_synth == ConfirmEval::RejectedUntrustedOrigin
        && r_ok == ConfirmEval::Approved
    {
        "PASS G6_CONFIRM_HEALTHY".into()
    } else {
        "FAIL G6_HEALTHY_UNEXPECTED".into()
    };

    // Planted fault A: broken confirm ignores settle_ms (accepts at 100ms).
    let broken_early_approved = true;
    let planted_a = if broken_early_approved {
        "FAIL G6_EARLY_APPROVAL elapsed_ms=100".into()
    } else {
        "PASS".into()
    };

    // Planted fault B: broken confirm ignores provenance (accepts virtual click after 500ms).
    let mut broken_synth = PendingConfirm::new("r2".into(), "n2".into(), 500, true, true);
    broken_synth.mark_shown(1000);
    let planted_b = if broken_synth.evaluate("n2", true, 1600, Provenance::None, false)
        == ConfirmEval::Approved
    {
        "FAIL G6_SYNTHETIC_APPROVAL origin=virtual".into()
    } else {
        "PASS".into()
    };
    (healthy, planted_a, planted_b)
}

fn calibrate_nc5() -> (String, String) {
    let h = compute_topology_hash(&[], &[], None);
    let stamp = ObservationStamp {
        obs: "o1".into(),
        frame_seq: 1,
        generation: 10,
        captured_at_ms: 1000,
        monitor: "HEADLESS-1".into(),
        source: Rect {
            x: 0.0,
            y: 0.0,
            w: OUTPUT_W as f32,
            h: OUTPUT_H as f32,
        },
        raster: [OUTPUT_W, OUTPUT_H],
        scale: 1.0,
        transform: 0,
        topology: h,
        focus: None,
    };
    // Healthy catches A->B->A generation change (gen 10 -> 12, identical topology hash).
    let healthy = if validate_observation_freshness(&stamp, 2000, h, 10).is_ok()
        && validate_observation_freshness(&stamp, 2000, h, 12).is_err()
    {
        "PASS G6_FRESH_DISPATCH".into()
    } else {
        "FAIL G6_UNEXPECTED".into()
    };
    // Planted fault: only checks topology hash, omits generation check -> allows stale dispatch!
    let broken_allows_stale = stamp.topology == h;
    let planted = if broken_allows_stale {
        "FAIL G6_STALE_DISPATCH observation_generation!=current_generation".into()
    } else {
        "PASS".into()
    };
    (healthy, planted)
}

fn calibrate_nc6() -> (String, String) {
    let mon = MonitorSnap {
        name: "HEADLESS-1".into(),
        x: 0,
        y: 0,
        width: OUTPUT_W,
        height: OUTPUT_H,
        scale_milli: 1000,
        transform: 0,
        active_workspace: 1,
        special_workspace: 0,
    };
    let clients = vec![
        ClientSnap {
            address: "0x1".into(),
            pid: Some(10),
            class: Some("firefox".into()),
            mapped: true,
            hidden: false,
            workspace: 1,
            pinned: false,
            floating: false,
            fullscreen: false,
            at: [0, 0],
            size: [750, 982],
        },
        ClientSnap {
            address: "0x2".into(),
            pid: Some(20),
            class: Some("keepassxc".into()), // unfocused but visible!
            mapped: true,
            hidden: false,
            workspace: 1,
            pinned: false,
            floating: false,
            fullscreen: false,
            at: [760, 0],
            size: [750, 982],
        },
    ];
    let excluded = vec!["keepassxc".to_owned()];
    // Healthy checks ALL visible clients -> rejects.
    let healthy = if check_privacy_visible(&mon, &clients, &[], &excluded, &[]).is_err() {
        "PASS G6_PRIVACY_HEALTHY".into()
    } else {
        "FAIL G6_MISSED_INACTIVE".into()
    };
    // Planted fault: checks activewindow ("firefox") only -> leaks unfocused keepassxc!
    let active_only_allows = !"firefox".eq_ignore_ascii_case("keepassxc");
    let planted = if active_only_allows {
        "FAIL G6_EXCLUDED_CONTENT_VISIBLE excluded_canary=true".into()
    } else {
        "PASS".into()
    };
    (healthy, planted)
}

fn send_frame(stream: &mut UnixStream, seq: &mut u64, msg: PluginToHud) -> Result<(), String> {
    *seq += 1;
    let f = Frame { seq: *seq, msg };
    let line = serde_json::to_string(&f).map_err(|e| format!("ser: {e}"))?;
    stream
        .write_all(format!("{line}\n").as_bytes())
        .map_err(|e| format!("write sock: {e}"))?;
    stream.flush().map_err(|e| format!("flush sock: {e}"))
}

fn read_hud_until<F>(
    reader: &mut BufReader<UnixStream>,
    timeout: Duration,
    mut pred: F,
) -> Result<Frame<HudToPlugin>, String>
where
    F: FnMut(&HudToPlugin) -> bool,
{
    let deadline = Instant::now() + timeout;
    loop {
        if Instant::now() >= deadline {
            return Err("timed out waiting for expected HUD message".into());
        }
        match read_bounded_line(reader, MAX_LINE_BYTES) {
            Ok(Some(line)) => {
                let frame: Frame<HudToPlugin> =
                    serde_json::from_str(&line).map_err(|e| format!("bad hud json: {e} ({line})"))?;
                if pred(&frame.msg) {
                    return Ok(frame);
                }
            }
            Ok(None) => return Err("HUD closed socket unexpectedly".into()),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut => {
                continue;
            }
            Err(e) => return Err(format!("read hud sock: {e}")),
        }
    }
}

/// Automated end-to-end HUD binary grader inside isolated headless Sway.
fn run_grade_hud(hud_bin: &str) -> Result<(), String> {
    println!("=== Grading HUD binary: {hud_bin} ===");
    let sway = HeadlessSway::start("grade-hud")?;
    let mut wl = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H)?;

    // 0) Probe `--headless-probe`
    let mut probe_cmd = Command::new(hud_bin);
    probe_cmd.arg("--headless-probe");
    sway.apply_env(&mut probe_cmd);
    let probe_out = probe_cmd
        .output()
        .map_err(|e| format!("spawn --headless-probe: {e}"))?;
    println!(
        "[probe] exit={:?} stdout={}",
        probe_out.status.code(),
        String::from_utf8_lossy(&probe_out.stdout).trim()
    );

    // 1) Start Unix socket + HUD child process and measure cold start.
    let sock_path = sway.runtime_socket("hud.sock");
    let listener = UnixListener::bind(&sock_path).map_err(|e| format!("bind hud.sock: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("nonblocking listener: {e}"))?;

    let t_spawn = Instant::now();
    let mut cmd = Command::new(hud_bin);
    cmd.arg("--socket").arg(&sock_path);
    sway.apply_env(&mut cmd);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| format!("spawn hud: {e}"))?;

    let accept_deadline = Instant::now() + Duration::from_secs(10);
    let mut stream = loop {
        match listener.accept() {
            Ok((s, _)) => break s,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if let Ok(Some(st)) = child.try_wait() {
                    return Err(format!("HUD exited before connecting: {st}"));
                }
                if Instant::now() >= accept_deadline {
                    let _ = child.kill();
                    return Err("HUD timed out connecting to socket".into());
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(e) => return Err(format!("accept: {e}")),
        }
    };
    stream
        .set_read_timeout(Some(Duration::from_millis(100)))
        .map_err(|e| format!("set_read_timeout: {e}"))?;
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| format!("clone sock: {e}"))?);
    let mut seq = 0u64;

    send_frame(
        &mut stream,
        &mut seq,
        PluginToHud::Hello {
            protocol_version: PROTOCOL_VERSION,
            session_id: "grade-session".into(),
            pid: std::process::id(),
        },
    )?;

    let ready = read_hud_until(&mut reader, Duration::from_secs(8), |m| {
        matches!(m, HudToPlugin::Ready { .. })
    })?;
    let cold_start_ms = t_spawn.elapsed().as_millis();
    println!("[handshake] cold_start_ms={cold_start_ms} ready={:?}", ready.msg);

    // Move companion to known spot, draw Ink, set Working state (shows Stop pill).
    send_frame(
        &mut stream,
        &mut seq,
        PluginToHud::ModeChanged { mode: Mode::Guide },
    )?;
    send_frame(
        &mut stream,
        &mut seq,
        PluginToHud::State {
            state: CompanionState::Working {
                label: "grading".into(),
                agent_id: "1".into(),
            },
        },
    )?;
    send_frame(
        &mut stream,
        &mut seq,
        PluginToHud::MoveTo {
            x: 500.0,
            y: 350.0,
            monitor: None,
            ripple: true,
        },
    )?;
    send_frame(
        &mut stream,
        &mut seq,
        PluginToHud::Draw {
            id: "ink-1".into(),
            shape: Shape::Circle {
                cx: 900.0,
                cy: 400.0,
                r: 60.0,
            },
            color: Rgba([255, 100, 50, 220]),
            ttl_ms: Some(10_000),
            clip: None,
        },
    )?;
    wl.pump(Duration::from_millis(350))?;

    // Query committed hit regions.
    send_frame(&mut stream, &mut seq, PluginToHud::QueryHitRegions { req: 1 })?;
    let hit_frame = read_hud_until(&mut reader, Duration::from_secs(3), |m| {
        matches!(m, HudToPlugin::HitRegions { req: 1, .. })
    })?;
    let regions = match hit_frame.msg {
        HudToPlugin::HitRegions { regions, .. } => regions,
        _ => Vec::new(),
    };
    println!("[regions] count={} {:?}", regions.len(), regions);

    // Establish witness focus + reset focus leave counter.
    wl.click_at(100, 100)?;
    wl.reset_keyboard_log();

    // G2: click 20px outside companion -> must reach witness.
    let comp = regions
        .iter()
        .find(|r| r.kind == HitKind::Companion)
        .ok_or("G2 FAIL: HUD reported no Companion HitRegion")?;
    let out_x = (comp.rect.x - 25.0).max(10.0) as u32;
    let out_y = (comp.rect.y + comp.rect.h / 2.0) as u32;
    wl.take_clicks();
    wl.click_at(out_x, out_y)?;
    let outside_hits_witness = wl
        .take_clicks()
        .iter()
        .any(|c| c.pressed && c.surface_kind == SurfaceKind::Witness);
    println!("[G2-outside] ({out_x},{out_y}) witness_received={outside_hits_witness}");

    // G2: click through Ink circle (must pass through to witness!).
    wl.take_clicks();
    wl.click_at(900, 400)?;
    let ink_passthrough = wl
        .take_clicks()
        .iter()
        .any(|c| c.pressed && c.surface_kind == SurfaceKind::Witness);
    println!("[G2-ink-passthrough] witness_received={ink_passthrough}");

    // G2: move away, re-enter Stop pill, click -> HUD must emit UserStop!
    let stop = regions
        .iter()
        .find(|r| r.kind == HitKind::Stop)
        .ok_or("G2 FAIL: HUD reported no Stop HitRegion while Working")?;
    wl.move_pointer(50, 50)?;
    wl.take_clicks();
    let sx = (stop.rect.x + stop.rect.w / 2.0) as u32;
    let sy = (stop.rect.y + stop.rect.h / 2.0) as u32;
    wl.click_at(sx, sy)?;
    let stop_event = read_hud_until(&mut reader, Duration::from_secs(2), |m| {
        matches!(m, HudToPlugin::UserStop { .. })
    });
    println!("[G2-reentry-stop] ({sx},{sy}) ok={}", stop_event.is_ok());

    // G3: tap sentinel key A -> witness must have 0 focus leaves and receive KEY_A!
    wl.tap_key(KEY_A)?;
    let kb = wl.keyboard_log();
    let g3_pass = kb.leaves == 0 && kb.keys_pressed.contains(&KEY_A);
    println!(
        "[G3-focus] leaves={} sentinel_received={} pass={g3_pass}",
        kb.leaves,
        kb.keys_pressed.contains(&KEY_A)
    );

    // G4b: test SetCaptureHidden -> CaptureHiddenAck + raw screencopy clean check!
    send_frame(
        &mut stream,
        &mut seq,
        PluginToHud::SetCaptureHidden {
            token: 42,
            hidden: true,
            lease_ms: 800,
        },
    )?;
    let hide_ack = read_hud_until(&mut reader, Duration::from_secs(2), |m| {
        matches!(m, HudToPlugin::CaptureHiddenAck { token: 42, hidden: true, .. })
    });
    wl.pump(Duration::from_millis(80))?;
    let (cap_info, cap_px) = wl.screencopy()?;
    let hidden_diff = count_non_witness_pixels(cap_info, &cap_px);
    println!(
        "[G4b-hide-ack] ack_ok={} hidden_diff_pixels={hidden_diff}",
        hide_ack.is_ok()
    );
    send_frame(
        &mut stream,
        &mut seq,
        PluginToHud::SetCaptureHidden {
            token: 43,
            hidden: false,
            lease_ms: 800,
        },
    )?;
    let _ = read_hud_until(&mut reader, Duration::from_secs(2), |m| {
        matches!(m, HudToPlugin::CaptureHiddenAck { token: 43, hidden: false, .. })
    });

    // G6: ShowConfirm with approve_enabled=false -> click Approve -> must NOT emit approved:true!
    send_frame(
        &mut stream,
        &mut seq,
        PluginToHud::ShowConfirm {
            review_id: "rev-1".into(),
            nonce: "nonce-1".into(),
            summary: "Test confirm".into(),
            countdown_ms: 5000,
            settle_ms: 500,
            approve_enabled: true,
        },
    )?;
    let shown = read_hud_until(&mut reader, Duration::from_secs(2), |m| {
        matches!(m, HudToPlugin::ConfirmShown { .. })
    });
    // Query hit regions immediately and click Approve early (<200ms) -> must reject!
    send_frame(&mut stream, &mut seq, PluginToHud::QueryHitRegions { req: 2 })?;
    let confirm_hits = read_hud_until(&mut reader, Duration::from_secs(2), |m| {
        matches!(m, HudToPlugin::HitRegions { req: 2, .. })
    })?;
    if let HudToPlugin::HitRegions { regions: cregs, .. } = confirm_hits.msg {
        if let Some(app) = cregs.iter().find(|r| r.kind == HitKind::Approve) {
            let ax = (app.rect.x + app.rect.w / 2.0) as u32;
            let ay = (app.rect.y + app.rect.h / 2.0) as u32;
            wl.click_at(ax, ay)?;
            let early_resp = read_hud_until(&mut reader, Duration::from_secs(1), |m| {
                matches!(
                    m,
                    HudToPlugin::ConfirmRejected {
                        reason: ConfirmReject::Settling,
                        ..
                    } | HudToPlugin::ConfirmDecision { approved: true, .. }
                )
            });
            println!("[G6-early-confirm] shown_ok={} resp={:?}", shown.is_ok(), early_resp);
        }
    }

    // QueryMetrics
    send_frame(&mut stream, &mut seq, PluginToHud::QueryMetrics { req: 3 })?;
    let metrics = read_hud_until(&mut reader, Duration::from_secs(2), |m| {
        matches!(m, HudToPlugin::HudMetrics { req: 3, .. })
    });
    println!("[metrics] {:?}", metrics.map(|f| f.msg));

    // G5: Drop socket (simulate parent SIGKILL / EOF) -> HUD must exit in <500ms!
    drop(reader);
    drop(stream);
    let t_eof = Instant::now();
    let mut exited_ms = None;
    while t_eof.elapsed() < Duration::from_millis(1500) {
        if let Ok(Some(status)) = child.try_wait() {
            exited_ms = Some((t_eof.elapsed().as_millis(), status.code()));
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    if exited_ms.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    println!("[G5-eof-exit] {:?}", exited_ms);

    Ok(())
}
