//! The whole chain in one app: a real Rig app with the plugin, which itself starts the real seat
//! and an overlay process, on a private headless Sway with the grader's witness as the window.

#[allow(dead_code)]
#[path = "../../rig-companion-grader/src/sway.rs"]
mod sway;
#[allow(dead_code, clippy::all)]
#[path = "../../rig-companion-grader/src/wl_harness.rs"]
mod wl_harness;

use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use rig_basics::approval::ALLOW;
use rig_companion::{
    ACT_TOOL, Companion, CompanionPlugin, Host, Launch, OBSERVE_TOOL, Program,
};
use rig_companion_proto::hud::Mode;
use rig_harness::prelude::*;
use rig_harness_test_support::{
    Collected, MemoryStore, ToolOutputs, answer_open, app_on, collect, first_agent, log_tool_outputs, run_until,
    start_call,
};
use serde_json::{Value, json};
use sway::{HeadlessSway, OUTPUT_H, OUTPUT_W};
use wl_harness::WaylandHarness;

const SEAT: &str = env!("CARGO_BIN_EXE_rig-companion-seat");

const HUD: &str = r#"
import json, os, socket, sys, time
s = socket.socket(socket.AF_UNIX)
s.connect(sys.argv[sys.argv.index("--socket") + 1])
f = s.makefile("rwb")
log = open(os.environ["HUD_LOG"], "a", buffering=1)
seq = 0
def say(msg):
    global seq
    seq += 1
    f.write((json.dumps({"seq": seq, "msg": msg}) + "\n").encode()); f.flush()
hello = json.loads(f.readline())["msg"]
assert hello["t"] == "hello" and hello["pid"] == os.getppid()
log.write("env " + " ".join(sorted(os.environ)) + "\n")
say({"t": "ready", "protocol_version": 1, "backend": "script", "capabilities": {
    "layer_shell": True, "partial_input_region": True, "keyboard_interactivity_none": True,
    "capture_exclusion": "hide_ack", "confirmation_provenance": "none",
    "confirmation_capability": "unavailable", "confirmation_trusted": False}})
for line in f:
    msg = json.loads(line)["msg"]
    log.write(msg["t"] + "\n")
    if msg["t"] == "set_capture_hidden":
        say({"t": "capture_hidden_ack", "token": msg["token"], "hidden": msg["hidden"], "presented_at_ms": 1})
    if msg["t"] == "shutdown":
        sys.exit(0)
"#;

/// The runtime directory under a name short enough for a Unix socket's 108 bytes.
struct Short(PathBuf);

impl Short {
    fn link(sway: &HeadlessSway) -> Self {
        let cache = PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache");
        let tag = sway.root.file_name().unwrap().to_string_lossy()[..8].to_owned();
        let link = cache.join(format!("rc-{tag}-{}", std::process::id()));
        std::os::unix::fs::symlink(&sway.runtime_dir, &link).unwrap();
        Self(link)
    }
}

impl Drop for Short {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Rig {
    app: App,
    wakes: Receiver<()>,
    agent: Entity,
    calls: u32,
    log: PathBuf,
    _short: Short,
}

fn rig(sway: &HeadlessSway, hud: Program) -> Rig {
    let (mut app, wakes) = app_on(&MemoryStore::default());
    let log = sway.root.join("hud.log");
    let short = Short::link(sway);
    let env = [
        ("WAYLAND_DISPLAY", sway.wayland_display.clone().into()),
        ("XDG_RUNTIME_DIR", short.0.clone().into_os_string()),
        ("SWAYSOCK", sway.sway_sock.clone().into_os_string()),
        // Not the live session's bus.
        ("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent".into()),
        ("HYPRLAND_INSTANCE_SIGNATURE", "none".into()),
        ("HUD_LOG", log.clone().into_os_string()),
    ];
    app.insert_resource(Settings::from_toml(
        "[companion]\nallow_drive = true\n[privacy]\nexcluded_apps = [\"keepassxc\"]",
    ))
    .insert_resource(Launch {
        hud: Some(hud),
        // Without `--live`: this binary refuses any output that is not headless.
        seat: Some(Program { path: SEAT.into(), args: Vec::new() }),
        env: env.map(|(key, value)| (key.into(), value)).to_vec(),
    })
    .init_resource::<ToolOutputs>()
    .add_observer(log_tool_outputs);
    collect::<Notice>(&mut app);
    app.add_plugins((AgentPlugin, SessionLogPlugin, CompanionPlugin));
    app.world_mut().spawn(Answerer::default());
    app.finish();
    app.update();
    let agent = first_agent(app.world_mut()).unwrap();
    Rig { app, wakes, agent, calls: 0, log, _short: short }
}

fn python(sway: &HeadlessSway) -> Program {
    let script = sway.root.join("hud.py");
    std::fs::write(&script, HUD).unwrap();
    Program { path: "/usr/bin/python3".into(), args: vec![script.into()] }
}

impl Rig {
    fn until(&mut self, done: impl Fn(&World) -> bool) {
        run_until(&mut self.app, &self.wakes, done);
    }

    fn logged(&self, line: &str) -> bool {
        std::fs::read_to_string(&self.log).unwrap_or_default().lines().any(|l| l == line)
    }

    fn command(&mut self, line: &str) -> String {
        let agent = self.agent;
        self.app.world_mut().resource_mut::<Collected<Notice>>().0.clear();
        self.app.world_mut().trigger(RunCommand::new(agent, line));
        self.until(|world| !world.resource::<Collected<Notice>>().0.is_empty());
        self.app.world().resource::<Collected<Notice>>().0[0].text.clone()
    }

    fn call(&mut self, tool: &str, args: Value) -> String {
        self.calls += 1;
        let id = format!("c{}", self.calls);
        start_call(self.app.world_mut(), self.agent, (tool, &id), args).unwrap();
        id
    }

    fn output(&mut self, id: String) -> String {
        let key = id.clone();
        self.until(move |world| world.resource::<ToolOutputs>().0.contains_key(&key));
        let output = self.app.world().resource::<ToolOutputs>().0[&id].clone();
        // An answer with an image reads as its JSON parts.
        let parts: Value = serde_json::from_str(&output).unwrap_or_default();
        let text = parts.get(0).and_then(|part| part.get("text")).and_then(Value::as_str);
        text.map_or(output.clone(), str::to_owned)
    }

    fn observe(&mut self) -> String {
        let id = self.call(OBSERVE_TOOL, json!({}));
        let text = self.output(id);
        assert!(text.starts_with("obs `"), "{text}");
        text.split('`').nth(1).unwrap().to_owned()
    }

    fn wait_for_ask(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            self.app.update();
            let world = self.app.world_mut();
            if world.query_filtered::<(), (With<Ask>, With<HoldOf>)>().iter(world).count() > 0 {
                return;
            }
            assert!(Instant::now() < deadline, "no approval was asked for");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn allow(&mut self) {
        assert!(answer_open(self.app.world_mut(), "Allow `desktop_act`?", &Answer::choice(ALLOW)));
    }
}

fn running(pid: u32) -> bool {
    Path::new("/proc").join(pid.to_string()).exists()
}

fn sockets(sway: &HeadlessSway) -> usize {
    std::fs::read_dir(&sway.runtime_dir)
        .unwrap()
        .flatten()
        .filter(|entry| entry.file_name().to_string_lossy().starts_with("rig-companion-"))
        .count()
}

#[test]
fn an_approved_act_lands_only_on_the_desktop_that_was_observed() {
    let sway = HeadlessSway::start("e2e-act").unwrap();
    let mut witness = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H).unwrap();
    witness.click_at(300, 300).unwrap();
    let hud = python(&sway);
    let mut rig = rig(&sway, hud);
    let log = rig.log.clone();
    rig.until(|_| std::fs::read_to_string(&log).unwrap_or_default().contains("state"));
    assert_eq!(sockets(&sway), 0, "the socket is gone once connected");
    let environment = std::fs::read_to_string(&rig.log).unwrap();
    assert!(!environment.contains("KEY") && !environment.contains("TOKEN"), "{environment}");
    let status = rig.command("companion status");
    assert!(status.contains("Overlay running, seat running"), "{status}");

    let mode = rig.command("companion drive");
    assert!(mode.contains("drive"), "{mode}");
    assert_eq!(rig.app.world().resource::<Companion>().mode(), Mode::Drive);
    let obs = rig.observe();
    assert!(rig.logged("set_capture_hidden"), "the overlay hid for the capture");
    witness.take_clicks();
    let id = rig.call(ACT_TOOL, json!({"action": "click", "at": [640, 480], "obs": obs}));
    rig.wait_for_ask();
    witness.pump(Duration::from_millis(50)).unwrap();
    assert!(witness.take_clicks().is_empty(), "nothing happens before the approval");
    rig.allow();
    let text = rig.output(id);
    assert!(text.starts_with("Done. obs `"), "{text}");
    witness.pump(Duration::from_millis(50)).unwrap();
    let clicks = witness.take_clicks();
    assert_eq!(clicks.len(), 2);
    assert!((clicks[0].x - 640.0).abs() < 1.0 && (clicks[0].y - 480.0).abs() < 1.0, "{clicks:?}");

    // The same again, but a window opens while the approval waits.
    let obs = rig.observe();
    let id = rig.call(ACT_TOOL, json!({"action": "click", "at": [640, 480], "obs": obs}));
    rig.wait_for_ask();
    let _other = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H).unwrap();
    witness.take_clicks();
    rig.allow();
    let text = rig.output(id);
    assert!(text.contains("refused (Stale"), "{text}");
    witness.pump(Duration::from_millis(50)).unwrap();
    assert!(witness.take_clicks().is_empty());

    // Leaving, as `/reload` does, ends both before the app is done.
    let children = rig.app.world().resource::<Host>().children();
    assert_eq!(children.len(), 2);
    assert!(children.iter().all(|pid| running(*pid)));
    let since = Instant::now();
    rig.app.world_mut().write_message(AppExit::Success);
    rig.app.update();
    println!("exit frame with both children reaped: {:?}", since.elapsed());
    assert!(!children.iter().any(|pid| running(*pid)), "orphans");
    assert!(since.elapsed() < Duration::from_millis(500));
    assert!(rig.logged("shutdown"));
}

#[test]
fn an_impostor_overlay_is_refused_and_a_dropped_app_leaves_nobody() {
    let sway = HeadlessSway::start("e2e-peer").unwrap();
    let _witness = WaylandHarness::connect(&sway.wayland_socket, OUTPUT_W, OUTPUT_H).unwrap();
    let honest = python(&sway);
    // The process that connects is a child of the one the plugin started.
    let line = format!("/usr/bin/python3 {} \"$@\"; true", honest.args[0].display());
    let impostor = Program { path: "/bin/sh".into(), args: vec!["-c".into(), line.into(), "sh".into()] };
    let mut rig = rig(&sway, impostor);
    rig.until(|world| {
        let notices = &world.resource::<Collected<Notice>>().0;
        notices.iter().any(|n| n.text.contains("another process answered"))
    });
    assert!(!rig.logged("state"));
    let children = rig.app.world().resource::<Host>().children();
    drop(rig);
    assert!(!children.iter().any(|pid| running(*pid)), "orphans");
    assert_eq!(sockets(&sway), 0);
}
