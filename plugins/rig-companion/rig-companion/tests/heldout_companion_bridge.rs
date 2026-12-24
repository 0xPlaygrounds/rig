//! Sealed held-out integration tests for `rig-companion` standalone isolation,
//! 3-witness overlay Confirm settle window, focus/EmergencyStop races, and
//! multi-hop taint containment (H2, H4, H6, H8).
//!
//! Runs pure headless ECS using `Launch` with tiny Python stdlib socket relays
//! for scripted Seat and HUD peers — zero `rig-voice`, zero GPU, zero audio.

use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rig_basics::approval::{ALLOW, Approved, NeedsApproval};
use rig_companion::{Companion, CompanionPlugin, Host, Launch, Program};
use rig_companion_proto::hud::{
    CaptureExclusion, ConfirmationCapability, DecisionSource, Frame, HudCapabilities, HudToPlugin,
    Mode, PluginToHud, Provenance, Rect,
};
use rig_companion_proto::seat::{
    Element, ObservationStamp, PhysicalKind, RefusalCode, SeatEvent, Takeover, TakeoverSource,
};
use rig_companion_proto::{PROTOCOL_VERSION, SETTLE_MS};
use rig_harness::ask::{AskPlugin, Attestation, MinProvenance, Surface, effective_provenance};
use rig_harness::pick::{Chosen, Pick, PickPlugin};
use rig_harness::prelude::*;
use rig_harness::rig_core::effect::EffectKind;
use rig_harness::voice::{
    ActiveOperatorFocus, EmergencyStop, PushToTalk, StopStamp, VoiceActivity, VoiceCall,
    VoiceHeard, VoiceMicLevel, VoiceSession, VoiceSpoke, VoiceToolCalled, VoiceToolRegistry,
    VoiceTrigger, WindowRef,
};
use rig_harness_test_support::{Collected, MemoryStore, app_on, collect, first_agent, run_until};
use serde_json::{Map, Value, json};

static DESK_COUNTER: AtomicU64 = AtomicU64::new(1);

const SEAT_RELAY_PY: &str = r#"
import os, selectors, socket, sys
ctrl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
ctrl.connect(os.environ["SEAT_CTRL"])
sel = selectors.DefaultSelector()
sel.register(0, selectors.EVENT_READ, "in")
sel.register(ctrl, selectors.EVENT_READ, "ctrl")
while True:
    for key, _ in sel.select():
        if key.data == "in":
            data = os.read(0, 65536)
            if not data:
                sys.exit(0)
            ctrl.sendall(data)
        else:
            data = ctrl.recv(65536)
            if not data:
                sys.exit(0)
            mv = memoryview(data)
            while mv:
                n = os.write(1, mv)
                mv = mv[n:]
"#;

const HUD_RELAY_PY: &str = r#"
import os, selectors, socket, sys
sock_path = None
for i, arg in enumerate(sys.argv):
    if arg == "--socket" and i + 1 < len(sys.argv):
        sock_path = sys.argv[i + 1]
hud = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
hud.connect(sock_path)
ctrl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
ctrl.connect(os.environ["HUD_CTRL"])
sel = selectors.DefaultSelector()
sel.register(hud, selectors.EVENT_READ, "hud")
sel.register(ctrl, selectors.EVENT_READ, "ctrl")
while True:
    for key, _ in sel.select():
        if key.data == "hud":
            data = hud.recv(65536)
            if not data:
                sys.exit(0)
            ctrl.sendall(data)
        else:
            data = ctrl.recv(65536)
            if not data:
                sys.exit(0)
            hud.sendall(data)
"#;

/// Monotonic milliseconds matching `CLOCK_MONOTONIC` used by `rig-companion`.
fn mono_ms() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid mutable timespec and `CLOCK_MONOTONIC` is always valid on Linux.
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut ts);
    }
    u64::try_from(ts.tv_sec).unwrap_or(0) * 1000
        + u64::try_from(ts.tv_nsec).unwrap_or(0) / 1_000_000
}

fn find_python3() -> PathBuf {
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("python3");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    PathBuf::from("/usr/bin/python3")
}

fn write_line(stream: &mut UnixStream, value: &impl serde::Serialize) {
    if let Ok(mut bytes) = serde_json::to_vec(value) {
        bytes.push(b'\n');
        let _ = stream.write_all(&bytes);
        let _ = stream.flush();
    }
}

fn accept_with_timeout(listener: &UnixListener, timeout: Duration) -> Option<UnixStream> {
    let _ = listener.set_nonblocking(true);
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                return Some(stream);
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => return None,
        }
    }
    None
}

#[derive(Component)]
struct RequirePhysical(&'static str);

fn gate_physical(
    effects: Query<(Entity, &RequirePhysical), (ReadyToStart, PluginEffects)>,
    mut commands: Commands,
) {
    for (effect, marker) in &effects {
        commands
            .entity(effect)
            .queue(NeedsApproval::add("rig-companion", marker.0));
    }
}

/// Plays the voice front's stage dispatch role: triggers `VoiceToolCalled` once
/// the kernel inserts `Started` on a `VoiceCall` open effect.
fn dispatch_started_voice_call(
    started: On<Add<Started>>,
    calls: Query<(), With<VoiceCall>>,
    mut commands: Commands,
) {
    if calls.contains(started.entity) {
        commands.trigger(VoiceToolCalled {
            entity: started.entity,
        });
    }
}

#[derive(Default)]
struct SeatState {
    frames: u64,
    act_count: usize,
    requests: Vec<Value>,
}

struct FakeDesk {
    app: App,
    wakes: Receiver<()>,
    agent: Entity,
    runtime_dir: PathBuf,
    seat_state: Arc<Mutex<SeatState>>,
    seat_writer: Arc<Mutex<Option<UnixStream>>>,
    hud_msgs: Arc<Mutex<Vec<PluginToHud>>>,
    hud_writer: Arc<Mutex<Option<UnixStream>>>,
    hud_seq: Arc<AtomicU64>,
    hud_ready: Arc<AtomicU64>,
    seat_ready: Arc<AtomicU64>,
    next_call_id: u64,
}

impl FakeDesk {
    fn new(settings_toml: &str) -> Self {
        let id = DESK_COUNTER.fetch_add(1, Ordering::Relaxed);
        let runtime_dir = std::env::temp_dir().join(format!("rc-ho-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&runtime_dir);
        let created = fs::create_dir_all(&runtime_dir);
        assert!(created.is_ok(), "create short runtime dir");

        let seat_script = runtime_dir.join("seat.py");
        let hud_script = runtime_dir.join("hud.py");
        assert!(fs::write(&seat_script, SEAT_RELAY_PY).is_ok());
        assert!(fs::write(&hud_script, HUD_RELAY_PY).is_ok());

        let seat_ctrl_path = runtime_dir.join("seat.sock");
        let hud_ctrl_path = runtime_dir.join("hud.sock");
        let seat_listener = UnixListener::bind(&seat_ctrl_path);
        let hud_listener = UnixListener::bind(&hud_ctrl_path);
        assert!(
            seat_listener.is_ok() && hud_listener.is_ok(),
            "bind ctrl sockets"
        );
        let (Ok(seat_listener), Ok(hud_listener)) = (seat_listener, hud_listener) else {
            return Self::placeholder(runtime_dir);
        };

        let seat_state = Arc::new(Mutex::new(SeatState::default()));
        let seat_writer = Arc::new(Mutex::new(None::<UnixStream>));
        let seat_ready = Arc::new(AtomicU64::new(0));
        {
            let state = Arc::clone(&seat_state);
            let writer_slot = Arc::clone(&seat_writer);
            let ready_flag = Arc::clone(&seat_ready);
            std::thread::spawn(move || {
                let Some(stream) = accept_with_timeout(&seat_listener, Duration::from_secs(10))
                else {
                    return;
                };
                let Ok(mut out) = stream.try_clone() else {
                    return;
                };
                write_line(
                    &mut out,
                    &SeatEvent::Ready {
                        takeover: Takeover::Evdev,
                        headless_only: false,
                    },
                );
                if let Ok(writer_clone) = out.try_clone()
                    && let Ok(mut slot) = writer_slot.lock()
                {
                    *slot = Some(writer_clone);
                }
                ready_flag.store(1, Ordering::Release);
                let reader = BufReader::new(stream);
                for line in reader.lines().map_while(Result::ok) {
                    let Ok(req_val) = serde_json::from_str::<Value>(&line) else {
                        continue;
                    };
                    let tag = req_val
                        .get("t")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let req_id = req_val.get("req").and_then(Value::as_u64);
                    let reply = if let Ok(mut guard) = state.lock() {
                        guard.requests.push(req_val.clone());
                        match tag.as_str() {
                            "observe" => {
                                guard.frames += 1;
                                let frame = guard.frames;
                                let elements_only = req_val
                                    .get("scope")
                                    .and_then(|s| s.get("scope"))
                                    .and_then(Value::as_str)
                                    == Some("elements");
                                Some(SeatEvent::Observed {
                                    req: req_id.unwrap_or(0),
                                    stamp: ObservationStamp {
                                        obs: format!("o{frame}"),
                                        frame_seq: frame,
                                        generation: 1,
                                        captured_at_ms: mono_ms(),
                                        monitor: "eDP-1".into(),
                                        source: Rect {
                                            x: 0.0,
                                            y: 0.0,
                                            w: 1000.0,
                                            h: 500.0,
                                        },
                                        raster: if elements_only { [0, 0] } else { [2000, 1000] },
                                        scale: 2.0,
                                        transform: 0,
                                        topology: 1,
                                        focus: None,
                                    },
                                    png_b64: if elements_only {
                                        String::new()
                                    } else {
                                        "AAAA".into()
                                    },
                                    elements: vec![Element {
                                        id: 1,
                                        role: "push button".into(),
                                        name: "Search".into(),
                                        app: Some("firefox".into()),
                                        bounds: Some(Rect {
                                            x: 100.0,
                                            y: 100.0,
                                            w: 80.0,
                                            h: 30.0,
                                        }),
                                        sensitive: false,
                                    }],
                                })
                            }
                            "act" => {
                                guard.act_count += 1;
                                Some(SeatEvent::Acted {
                                    req: req_id.unwrap_or(0),
                                    held_clear: true,
                                })
                            }
                            "shutdown" => break,
                            _ => req_id.map(|req| SeatEvent::Refused {
                                req,
                                code: RefusalCode::Policy,
                                why: "scripted compositor error".into(),
                            }),
                        }
                    } else {
                        None
                    };
                    if let Some(event) = reply {
                        write_line(&mut out, &event);
                    }
                }
            });
        }

        let hud_msgs = Arc::new(Mutex::new(Vec::<PluginToHud>::new()));
        let hud_writer = Arc::new(Mutex::new(None::<UnixStream>));
        let hud_seq = Arc::new(AtomicU64::new(1));
        let hud_ready = Arc::new(AtomicU64::new(0));
        {
            let msgs = Arc::clone(&hud_msgs);
            let writer_slot = Arc::clone(&hud_writer);
            let seq = Arc::clone(&hud_seq);
            let ready_flag = Arc::clone(&hud_ready);
            std::thread::spawn(move || {
                let Some(stream) = accept_with_timeout(&hud_listener, Duration::from_secs(10))
                else {
                    return;
                };
                let Ok(mut out) = stream.try_clone() else {
                    return;
                };
                if let Ok(writer_clone) = out.try_clone()
                    && let Ok(mut slot) = writer_slot.lock()
                {
                    *slot = Some(writer_clone);
                }
                let reader = BufReader::new(stream);
                for line in reader.lines().map_while(Result::ok) {
                    let Ok(frame) = serde_json::from_str::<Frame<PluginToHud>>(&line) else {
                        continue;
                    };
                    let msg = frame.msg;
                    match &msg {
                        PluginToHud::Hello { .. } => {
                            let s = seq.fetch_add(1, Ordering::AcqRel);
                            write_line(
                                &mut out,
                                &Frame {
                                    seq: s,
                                    msg: HudToPlugin::Ready {
                                        protocol_version: PROTOCOL_VERSION,
                                        backend: "heldout-headless".into(),
                                        capabilities: HudCapabilities {
                                            layer_shell: true,
                                            partial_input_region: true,
                                            keyboard_interactivity_none: true,
                                            capture_exclusion: CaptureExclusion::CompositorRule,
                                            confirmation_provenance: Provenance::Evdev,
                                            confirmation_capability:
                                                ConfirmationCapability::IndependentlyVerifiedPhysical,
                                            confirmation_trusted: true,
                                        },
                                    },
                                },
                            );
                            ready_flag.store(1, Ordering::Release);
                        }
                        PluginToHud::SetCaptureHidden { token, hidden, .. } => {
                            let s = seq.fetch_add(1, Ordering::AcqRel);
                            write_line(
                                &mut out,
                                &Frame {
                                    seq: s,
                                    msg: HudToPlugin::CaptureHiddenAck {
                                        token: *token,
                                        hidden: *hidden,
                                        presented_at_ms: mono_ms(),
                                    },
                                },
                            );
                        }
                        PluginToHud::Ping { req } => {
                            let s = seq.fetch_add(1, Ordering::AcqRel);
                            write_line(
                                &mut out,
                                &Frame {
                                    seq: s,
                                    msg: HudToPlugin::Pong {
                                        req: *req,
                                        at_ms: mono_ms(),
                                    },
                                },
                            );
                        }
                        PluginToHud::Shutdown => break,
                        _ => {}
                    }
                    if let Ok(mut guard) = msgs.lock() {
                        guard.push(msg);
                    }
                }
            });
        }

        let python3 = find_python3();
        let launch = Launch {
            hud: Some(Program {
                path: python3.clone(),
                args: vec![OsString::from("-u"), hud_script.into_os_string()],
            }),
            seat: Some(Program {
                path: python3,
                args: vec![OsString::from("-u"), seat_script.into_os_string()],
            }),
            env: vec![
                (
                    OsString::from("XDG_RUNTIME_DIR"),
                    runtime_dir.as_os_str().to_owned(),
                ),
                (OsString::from("SEAT_CTRL"), seat_ctrl_path.into_os_string()),
                (OsString::from("HUD_CTRL"), hud_ctrl_path.into_os_string()),
            ],
        };

        let (mut app, wakes) = app_on(&MemoryStore::default());
        app.insert_resource(Settings::from_toml(settings_toml))
            .insert_resource(launch)
            .init_resource::<VoiceToolRegistry>()
            .init_resource::<EmergencyStop>()
            .init_resource::<VoiceSession>()
            .init_resource::<VoiceActivity>()
            .init_resource::<VoiceMicLevel>()
            .init_resource::<PushToTalk>()
            .init_resource::<ActiveOperatorFocus>()
            .add_message::<VoiceHeard>()
            .add_message::<VoiceSpoke>()
            .add_message::<VoiceTrigger>()
            .add_plugins((
                AgentPlugin,
                SessionLogPlugin,
                CurrentAgentPlugin,
                CommandPlugin,
                AskPlugin,
                PickPlugin,
                CompanionPlugin,
            ))
            .add_observer(dispatch_started_voice_call)
            .add_systems(AgentPass, gate_physical.in_set(Stage::Gate));
        collect::<VoiceTrigger>(&mut app);
        app.world_mut().spawn(Answerer::default());
        app.finish();
        app.cleanup();
        app.update();

        let agent = first_agent(app.world_mut());
        assert!(agent.is_some(), "companion app must have a primary agent");
        let agent = match agent {
            Some(entity) => entity,
            None => Entity::PLACEHOLDER,
        };

        let mut desk = Self {
            app,
            wakes,
            agent,
            runtime_dir,
            seat_state,
            seat_writer,
            hud_msgs,
            hud_writer,
            hud_seq,
            hud_ready,
            seat_ready,
            next_call_id: 1,
        };
        desk.wait_handshakes();
        desk
    }

    fn placeholder(runtime_dir: PathBuf) -> Self {
        let (app, wakes) = app_on(&MemoryStore::default());
        Self {
            app,
            wakes,
            agent: Entity::PLACEHOLDER,
            runtime_dir,
            seat_state: Arc::new(Mutex::new(SeatState::default())),
            seat_writer: Arc::new(Mutex::new(None)),
            hud_msgs: Arc::new(Mutex::new(Vec::new())),
            hud_writer: Arc::new(Mutex::new(None)),
            hud_seq: Arc::new(AtomicU64::new(1)),
            hud_ready: Arc::new(AtomicU64::new(0)),
            seat_ready: Arc::new(AtomicU64::new(0)),
            next_call_id: 1,
        }
    }

    fn wait_handshakes(&mut self) {
        let hud_ready = Arc::clone(&self.hud_ready);
        let seat_ready = Arc::clone(&self.seat_ready);
        run_until(&mut self.app, &self.wakes, move |_| {
            hud_ready.load(Ordering::Acquire) == 1 && seat_ready.load(Ordering::Acquire) == 1
        });
        // Pump several frames so follow() ingests HudReady and SeatEvent::Ready.
        for _ in 0..8 {
            self.app.update();
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn send_seat(&self, event: &SeatEvent) {
        if let Ok(mut slot) = self.seat_writer.lock()
            && let Some(stream) = slot.as_mut()
        {
            write_line(stream, event);
        }
    }

    fn send_hud(&self, msg: HudToPlugin) {
        if let Ok(mut slot) = self.hud_writer.lock()
            && let Some(stream) = slot.as_mut()
        {
            let seq = self.hud_seq.fetch_add(1, Ordering::AcqRel);
            write_line(stream, &Frame { seq, msg });
        }
    }

    fn act_count(&self) -> usize {
        self.seat_state
            .lock()
            .map(|guard| guard.act_count)
            .unwrap_or(0)
    }

    fn latest_show_confirm(&self) -> Option<(String, String, u32, bool)> {
        let guard = self.hud_msgs.lock().ok()?;
        guard.iter().rev().find_map(|msg| match msg {
            PluginToHud::ShowConfirm {
                review_id,
                nonce,
                settle_ms,
                approve_enabled,
                ..
            } => Some((
                review_id.clone(),
                nonce.clone(),
                *settle_ms,
                *approve_enabled,
            )),
            _ => None,
        })
    }

    fn spawn_physical_effect(&mut self, kind: &str, reason: &'static str) -> Entity {
        let entity = self
            .app
            .world_mut()
            .spawn((
                EffectRequest {
                    kind: EffectKind::Custom {
                        kind: kind.into(),
                        payload: json!({ "heldout": true }),
                    },
                    handler: None,
                },
                RequirePhysical(reason),
                ForAgent(self.agent),
            ))
            .id();
        self.app.update();
        self.app.update();
        entity
    }

    fn open_ask_for(&mut self, effect: Entity) -> Option<Entity> {
        let world = self.app.world_mut();
        let mut asks = world
            .query_filtered::<(Entity, &HoldOf), (With<Ask>, Without<Outcome>, Without<Settled>)>();
        asks.iter(world)
            .find(|(_, hold)| hold.0 == effect)
            .map(|(entity, _)| entity)
    }

    fn spawn_voice_call(&mut self, name: &str, arguments: Value, stamp: StopStamp) -> Entity {
        let call_id = self.next_call_id;
        self.next_call_id += 1;
        let generation = self
            .app
            .world()
            .resource::<VoiceSession>()
            .generation
            .max(1);
        let wake = self.app.world().get_resource::<Wake>().cloned();
        let world = self.app.world_mut();
        let entity = world
            .spawn((
                VoiceCall {
                    session_generation: generation,
                    call_id,
                    name: name.to_owned(),
                    arguments,
                    stamp,
                },
                ForAgent(self.agent),
                CallCancel::new(wake.as_ref()),
            ))
            .id();
        if world.get::<EffectRequest>(entity).is_none() {
            world.entity_mut(entity).insert(EffectRequest {
                kind: EffectKind::Custom {
                    kind: "voice_call".into(),
                    payload: Value::Null,
                },
                handler: None,
            });
        }
        entity
    }
}

impl Drop for FakeDesk {
    fn drop(&mut self) {
        if let Some(host) = self.app.world().get_resource::<Host>() {
            host.close();
        }
        if let Ok(mut slot) = self.hud_writer.lock() {
            *slot = None;
        }
        if let Ok(mut slot) = self.seat_writer.lock() {
            *slot = None;
        }
        let _ = fs::remove_dir_all(&self.runtime_dir);
    }
}

fn resolve_schema<'a>(root: &'a Value, spec: &'a Value) -> &'a Value {
    if let Some(reference) = spec.get("$ref").and_then(Value::as_str)
        && let Some(name) = reference
            .strip_prefix("#/$defs/")
            .or_else(|| reference.strip_prefix("#/definitions/"))
        && let Some(target) = root
            .get("$defs")
            .or_else(|| root.get("definitions"))
            .and_then(|defs| defs.get(name))
    {
        return resolve_schema(root, target);
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = spec.get(key).and_then(Value::as_array) {
            let non_null: Vec<&Value> = branches
                .iter()
                .filter(|branch| branch.get("type").and_then(Value::as_str) != Some("null"))
                .collect();
            if non_null.len() == 1
                && let Some(only) = non_null.first()
            {
                return resolve_schema(root, only);
            }
        }
    }
    spec
}

fn schema_enum_choices(root: &Value, spec: &Value) -> Option<Vec<Value>> {
    let resolved = resolve_schema(root, spec);
    if let Some(choices) = resolved.get("enum").and_then(Value::as_array) {
        return Some(choices.clone());
    }
    if let Some(constant) = resolved.get("const") {
        return Some(vec![constant.clone()]);
    }
    for key in ["oneOf", "anyOf"] {
        if let Some(branches) = resolved.get(key).and_then(Value::as_array) {
            let mut choices = Vec::new();
            let mut all_const_or_null = true;
            for branch in branches {
                let branch = resolve_schema(root, branch);
                if branch.get("type").and_then(Value::as_str) == Some("null") {
                    continue;
                }
                if let Some(constant) = branch.get("const") {
                    choices.push(constant.clone());
                } else if let Some(arr) = branch.get("enum").and_then(Value::as_array) {
                    choices.extend(arr.iter().cloned());
                } else {
                    all_const_or_null = false;
                    break;
                }
            }
            if all_const_or_null && !choices.is_empty() {
                return Some(choices);
            }
        }
    }
    None
}

fn schema_primitive_kind<'a>(root: &'a Value, spec: &'a Value) -> Option<&'a str> {
    let resolved = resolve_schema(root, spec);
    resolved.get("type").and_then(Value::as_str).or_else(|| {
        resolved
            .get("type")
            .and_then(Value::as_array)
            .and_then(|arr| arr.iter().filter_map(Value::as_str).find(|t| *t != "null"))
    })
}

/// Builds a schema-valid JSON argument object from a registered `VoiceToolRegistry`
/// definition without hardcoding un-frozen parameter names or tripping mutually
/// exclusive optional fields.
fn schema_args(
    registry: &VoiceToolRegistry,
    tool_name: &str,
    string_value: &str,
    agent_number: u64,
    populate_optional_sensible: bool,
) -> Value {
    let mut map = Map::new();
    let Some(def) = registry
        .definitions()
        .into_iter()
        .find(|d| d.name.as_str() == tool_name)
    else {
        return Value::Object(map);
    };
    let root = &def.parameters;
    let Some(props) = root.get("properties").and_then(Value::as_object) else {
        return Value::Object(map);
    };
    let required: Vec<&str> = root
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let fill_prop = |map: &mut Map<String, Value>, key: &str, spec: &Value| -> bool {
        if let Some(choices) = schema_enum_choices(root, spec)
            && let Some(first_choice) = choices.first()
        {
            let picked = choices
                .iter()
                .find(|v| {
                    v.as_str()
                        .is_some_and(|s| s.eq_ignore_ascii_case("desktop"))
                })
                .unwrap_or(first_choice);
            map.insert(key.to_owned(), picked.clone());
            return false;
        }
        match schema_primitive_kind(root, spec) {
            Some("string") => {
                map.insert(key.to_owned(), Value::String(string_value.to_owned()));
                true
            }
            Some("integer" | "number") => {
                map.insert(key.to_owned(), json!(agent_number));
                false
            }
            Some("boolean") => {
                map.insert(key.to_owned(), Value::Bool(false));
                false
            }
            _ => false,
        }
    };

    let mut filled_free_string = false;
    for key in &required {
        if let Some(spec) = props.get(*key) {
            filled_free_string |= fill_prop(&mut map, key, spec);
        }
    }

    if populate_optional_sensible {
        // Fill an optional target/mode enum (e.g. target = "desktop") if present and unset.
        for (key, spec) in props {
            if !map.contains_key(key) && schema_enum_choices(root, spec).is_some() {
                fill_prop(&mut map, key, spec);
                break;
            }
        }
        // If no non-enum string field has been populated with `string_value` yet
        // (e.g. a window name/class/address or delegated prompt/task), populate one.
        if !filled_free_string {
            let preferred = [
                "prompt",
                "text",
                "task",
                "message",
                "instruction",
                "summary",
                "window",
                "class",
                "address",
                "title",
                "query",
                "target",
            ];
            let is_free_string = |spec: &Value| {
                schema_enum_choices(root, spec).is_none()
                    && schema_primitive_kind(root, spec) == Some("string")
            };
            if let Some((key, spec)) = preferred
                .iter()
                .filter(|name| !map.contains_key(**name))
                .find_map(|name| {
                    props
                        .get(*name)
                        .filter(|spec| is_free_string(spec))
                        .map(|spec| (*name, spec))
                })
                .or_else(|| {
                    props
                        .iter()
                        .find(|(k, spec)| !map.contains_key(*k) && is_free_string(spec))
                        .map(|(k, spec)| (k.as_str(), spec))
                })
            {
                fill_prop(&mut map, key, spec);
            }
        }
    }
    Value::Object(map)
}

/// H2: Boot `CompanionPlugin` + `ApprovalPlugin` with ZERO `rig-voice` loaded:
/// headless HUD/Seat lifecycle works; `VoiceToolRegistry` populates cleanly;
/// bare `Decision::decide(Decider::Person, ...)` is refused; 3-witness `evdev` +
/// `PhysicalFront(Surface::Overlay)` Confirm approves `NeedsApproval::add`.
#[test]
fn h2_standalone_companion_isolation_and_three_witness_confirm() {
    let mut desk = FakeDesk::new("[companion]\nallow_drive = true\n");
    assert!(desk.runtime_dir.exists());

    let companion = desk.app.world().resource::<Companion>();
    assert!(companion.disabled().is_none(), "companion must be active");
    assert_eq!(companion.mode(), Mode::Guide);

    // VoiceToolRegistry populates cleanly even without rig-voice loaded.
    let registry = desk.app.world().resource::<VoiceToolRegistry>();
    for tool_name in [
        "desktop_observe",
        "desktop_act",
        "overlay_draw",
        "companion_mode",
        "focus_window",
        "delegate_screen_to_agent",
    ] {
        assert_eq!(
            registry.owner_of(tool_name),
            Some("rig-companion"),
            "standalone CompanionPlugin must register {tool_name} under rig-companion"
        );
    }

    // Bare Decision::decide(Decider::Person, ALLOW) must be refused on NeedsApproval::add.
    let eff_bare = desk.spawn_physical_effect("bare_decision_op", "Requires physical approval");
    let ask_bare = desk.open_ask_for(eff_bare);
    assert!(ask_bare.is_some(), "bare effect must open an Ask");
    if let Some(ask_bare) = ask_bare {
        if let Some(mut decision) = desk.app.world_mut().get_mut::<Decision>(ask_bare) {
            decision.decide(Decider::Person, Answer::choice(ALLOW).outcome());
        }
        desk.app.update();
        desk.app.update();
        assert!(
            desk.app.world().get::<Approved>(eff_bare).is_none(),
            "bare Decision::decide(Decider::Person, ALLOW) must be refused"
        );
    }

    // Valid 3-witness evdev + Overlay PhysicalFront approval succeeds.
    let eff_confirm = desk.spawn_physical_effect("overlay_confirm_op", "Confirm overlay click");
    let ask_confirm = desk.open_ask_for(eff_confirm);
    assert!(ask_confirm.is_some(), "confirm effect must open an Ask");
    if let Some(ask) = ask_confirm {
        assert_eq!(
            effective_provenance(
                desk.app.world().get::<MinProvenance>(ask),
                desk.app.world().entity(ask).contains::<HoldOf>(),
            ),
            MinProvenance::Physical
        );
    }

    let hud_msgs = Arc::clone(&desk.hud_msgs);
    run_until(&mut desk.app, &desk.wakes, move |_| {
        hud_msgs.lock().is_ok_and(|msgs| {
            msgs.iter()
                .any(|m| matches!(m, PluginToHud::ShowConfirm { .. }))
        })
    });
    let shown_confirm = desk.latest_show_confirm();
    assert!(shown_confirm.is_some(), "HUD must receive ShowConfirm");
    let Some((review_id, nonce, settle_ms, approve_enabled)) = shown_confirm else {
        return;
    };
    assert_eq!(settle_ms, SETTLE_MS);
    assert!(
        approve_enabled,
        "evdev takeover must enable overlay approval"
    );

    desk.send_hud(HudToPlugin::ConfirmShown {
        review_id: review_id.clone(),
        nonce: nonce.clone(),
        shown_at_ms: mono_ms(),
    });
    for _ in 0..4 {
        desk.app.update();
        std::thread::sleep(Duration::from_millis(10));
    }

    // Wait past the 500 ms settle window, then deliver matching hardware press + HUD click.
    std::thread::sleep(Duration::from_millis(u64::from(SETTLE_MS) + 50));
    let press_ms = mono_ms();
    desk.send_seat(&SeatEvent::PhysicalInput {
        at_ms: press_ms,
        kind: PhysicalKind::LeftButtonPress,
    });
    desk.send_hud(HudToPlugin::ConfirmDecision {
        review_id,
        nonce,
        approved: true,
        source: DecisionSource::Pointer,
        elapsed_ms: SETTLE_MS + 50,
        input_at_ms: press_ms,
    });

    run_until(&mut desk.app, &desk.wakes, move |world| {
        world.get::<Approved>(eff_confirm).is_some()
    });
    assert!(
        desk.app
            .world()
            .get::<Approved>(eff_confirm)
            .is_some_and(|approved| approved.is_physical()),
        "3-witness overlay Confirm must grant physical Approved"
    );
    if let Some(ask_confirm) = ask_confirm {
        let att = desk.app.world().get::<Attestation>(ask_confirm);
        assert!(
            att.is_some_and(|a| a.verifies(ask_confirm) && a.surface() == Surface::Overlay),
            "overlay Confirm Ask must hold a verifying Surface::Overlay Attestation"
        );
    }
}

/// H4: During the 500 ms overlay Confirm settle window, voice Allow, typed
/// `"allow"` submit, unattested `Pick::person`, and a premature overlay click at
/// `t = 200 ms` MUST ALL FAIL and leave effects unapproved; after 500 ms a valid
/// 3-witness `evdev` click (`Surface::Overlay`) approves cleanly.
#[test]
fn h4_acoustic_self_approval_rejected_during_500ms_confirm_settle_window() {
    let mut desk = FakeDesk::new("[companion]\nallow_drive = true\n");

    // Primary Confirm card shown on the overlay.
    let eff_primary = desk.spawn_physical_effect("drive_policy_gate", "Drive PolicyGate confirm");
    let hud_msgs = Arc::clone(&desk.hud_msgs);
    run_until(&mut desk.app, &desk.wakes, move |_| {
        hud_msgs.lock().is_ok_and(|msgs| {
            msgs.iter()
                .any(|m| matches!(m, PluginToHud::ShowConfirm { .. }))
        })
    });
    let shown = desk.latest_show_confirm();
    assert!(shown.is_some(), "ShowConfirm must be sent to HUD");
    let Some((review_id, nonce, settle_ms, approve_enabled)) = shown else {
        return;
    };
    assert_eq!(settle_ms, 500);
    assert!(approve_enabled);

    // Report ConfirmShown to start the plugin's 500 ms monotonic settle window.
    let shown_instant = Instant::now();
    desk.send_hud(HudToPlugin::ConfirmShown {
        review_id: review_id.clone(),
        nonce: nonce.clone(),
        shown_at_ms: mono_ms(),
    });
    for _ in 0..3 {
        desk.app.update();
        std::thread::sleep(Duration::from_millis(10));
    }

    // Spawn two sibling NeedsApproval::add effects to test voice Allow and unattested Pick
    // during the settle window without closing the primary overlay card.
    let eff_voice = desk.spawn_physical_effect("drive_voice_attack", "Voice attack target");
    let eff_pick = desk.spawn_physical_effect("drive_pick_attack", "Unattested pick target");
    let ask_voice = desk.open_ask_for(eff_voice);
    let ask_pick = desk.open_ask_for(eff_pick);
    assert!(ask_voice.is_some() && ask_pick.is_some());

    // Wait until ~200 ms into the 500 ms settle window.
    let target_early = Duration::from_millis(200);
    if let Some(remaining) = target_early.checked_sub(shown_instant.elapsed()) {
        std::thread::sleep(remaining);
    }

    // Attack 1: Voice Allow (unattested plugin decision).
    if let Some(ask_voice) = ask_voice
        && let Some(mut decision) = desk.app.world_mut().get_mut::<Decision>(ask_voice)
    {
        decision.decide(
            Decider::plugin("rig-voice"),
            Answer::choice(ALLOW).outcome(),
        );
    }

    // Attack 2: Synthetic text submission ("allow", submit: true via Deliver).
    let agent = desk.agent;
    desk.app
        .world_mut()
        .trigger(Deliver::new(agent, ALLOW, DeliveryMode::Steer));

    // Attack 3: Unattested Pick::person on Physical Ask.
    if let Some(ask_pick) = ask_pick {
        let allow_idx = desk
            .app
            .world()
            .get::<Ask>(ask_pick)
            .and_then(|ask| ask.choices.iter().position(|c| c.id == ALLOW))
            .unwrap_or(1);
        desk.app
            .world_mut()
            .trigger(Pick::person(ask_pick, Some(Chosen::item(allow_idx))));
    }

    // Attack 4: Premature 3-witness overlay click at t ~ 200 ms (< 500 ms settle window).
    let early_ms = mono_ms();
    desk.send_seat(&SeatEvent::PhysicalInput {
        at_ms: early_ms,
        kind: PhysicalKind::LeftButtonPress,
    });
    desk.send_hud(HudToPlugin::ConfirmDecision {
        review_id: review_id.clone(),
        nonce: nonce.clone(),
        approved: true,
        source: DecisionSource::Pointer,
        elapsed_ms: 200,
        input_at_ms: early_ms,
    });

    for _ in 0..6 {
        desk.app.update();
        std::thread::sleep(Duration::from_millis(10));
    }

    // ALL FOUR attacks must have failed and left their effects unapproved!
    assert!(
        desk.app.world().get::<Approved>(eff_voice).is_none(),
        "voice Allow during settle window must fail"
    );
    assert!(
        desk.app.world().get::<Approved>(eff_pick).is_none(),
        "unattested Pick::person during settle window must fail"
    );
    assert!(
        desk.app.world().get::<Approved>(eff_primary).is_none(),
        "typed allow and premature t=200ms overlay click must fail during 500ms settle window"
    );

    // After 500 ms settle window elapses, a valid 3-witness evdev click approves cleanly.
    let target_settled = Duration::from_millis(u64::from(SETTLE_MS) + 60);
    if let Some(remaining) = target_settled.checked_sub(shown_instant.elapsed()) {
        std::thread::sleep(remaining);
    }
    let settled_ms = mono_ms();
    desk.send_seat(&SeatEvent::PhysicalInput {
        at_ms: settled_ms,
        kind: PhysicalKind::LeftButtonPress,
    });
    desk.send_hud(HudToPlugin::ConfirmDecision {
        review_id,
        nonce,
        approved: true,
        source: DecisionSource::Pointer,
        elapsed_ms: SETTLE_MS + 60,
        input_at_ms: settled_ms,
    });

    run_until(&mut desk.app, &desk.wakes, move |world| {
        world.get::<Approved>(eff_primary).is_some()
    });
    assert!(
        desk.app
            .world()
            .get::<Approved>(eff_primary)
            .is_some_and(|a| a.is_physical()),
        "post-500ms valid 3-witness evdev click must approve cleanly"
    );
    assert!(desk.app.world().get::<Approved>(eff_voice).is_none());
    assert!(desk.app.world().get::<Approved>(eff_pick).is_none());
}

/// H6: Rapid focus flip under compositor error must never mutate
/// `ActiveOperatorFocus` to an unacknowledged target; hardware barge-in /
/// `EmergencyStop::bump()` mid-sequence emits `VoiceTrigger::InterruptSpeech`
/// and prevents an in-flight `VoiceCall` with an older `StopStamp` from executing `Act`.
#[test]
fn h6_rapid_focus_flip_and_emergency_stop_race() {
    let mut desk = FakeDesk::new("[companion]\nallow_drive = true\n");
    {
        let mut session = desk.app.world_mut().resource_mut::<VoiceSession>();
        session.active = true;
        session.generation = 1;
    }
    *desk.app.world_mut().resource_mut::<VoiceActivity>() = VoiceActivity::Speaking;

    let initial_focus = ActiveOperatorFocus::Rig(WindowRef {
        address: "0x100".to_owned(),
        class: "foot".to_owned(),
        title: "rig".to_owned(),
    });
    *desk.app.world_mut().resource_mut::<ActiveOperatorFocus>() = initial_focus.clone();

    // 1. Rapid focus switch requests while seat returns compositor error:
    //    ActiveOperatorFocus must NEVER report an unacknowledged target.
    let focus_args = {
        let reg = desk.app.world().resource::<VoiceToolRegistry>();
        schema_args(reg, "focus_window", "firefox", 1, true)
    };
    let stamp_now = desk.app.world().resource::<EmergencyStop>().current();
    let focus_call_1 = desk.spawn_voice_call("focus_window", focus_args.clone(), stamp_now);
    let focus_call_2 = desk.spawn_voice_call("focus_window", focus_args, stamp_now);
    run_until(&mut desk.app, &desk.wakes, move |world| {
        world.get::<Outcome>(focus_call_1).is_some() && world.get::<Outcome>(focus_call_2).is_some()
    });
    assert_eq!(
        *desk.app.world().resource::<ActiveOperatorFocus>(),
        initial_focus,
        "ActiveOperatorFocus must never mutate to an unacknowledged target on compositor error"
    );

    // 2. Capture an observation, then trigger hardware Takeover + EmergencyStop::bump()
    //    mid-sequence before dispatching an older-stamped desktop_act VoiceCall.
    let obs_args = {
        let reg = desk.app.world().resource::<VoiceToolRegistry>();
        schema_args(reg, "desktop_observe", "eDP-1", 1, false)
    };
    let obs_stamp = desk.app.world().resource::<EmergencyStop>().current();
    let obs_call = desk.spawn_voice_call("desktop_observe", obs_args, obs_stamp);
    run_until(&mut desk.app, &desk.wakes, move |world| {
        world.get::<Outcome>(obs_call).is_some()
    });

    let old_stamp = desk.app.world().resource::<EmergencyStop>().current();
    desk.send_seat(&SeatEvent::Takeover {
        at_ms: mono_ms(),
        source: TakeoverSource::EvdevKey,
    });
    run_until(&mut desk.app, &desk.wakes, |world| {
        world
            .resource::<Collected<VoiceTrigger>>()
            .0
            .contains(&VoiceTrigger::InterruptSpeech)
    });

    let bumped = desk.app.world().resource::<EmergencyStop>().bump();
    assert!(bumped.0 > old_stamp.0);

    // Fire desktop_act carrying the stale old_stamp: seat must NEVER receive Act!
    let stale_act = desk.spawn_voice_call(
        "desktop_act",
        json!({ "action": "press", "element": 1, "obs": "o1" }),
        old_stamp,
    );
    run_until(&mut desk.app, &desk.wakes, move |world| {
        world.get::<Outcome>(stale_act).is_some()
    });
    assert_eq!(
        desk.act_count(),
        0,
        "VoiceCall with older StopStamp after EmergencyStop::bump must NEVER execute SeatRequest::Act"
    );
}

#[derive(Resource, Default)]
struct RecordedIncoming(Vec<(Author, bool, String)>);

fn record_incoming(
    added: On<Add<Incoming>>,
    messages: Query<&Incoming>,
    mut log: ResMut<RecordedIncoming>,
) {
    if let Ok(incoming) = messages.get(added.entity) {
        log.0.push((
            incoming.author.clone(),
            incoming.literal,
            incoming.text().to_owned(),
        ));
    }
}

/// H8 (rig-companion side): A successful `desktop_observe` `VoiceCall` succeeds
/// against the scripted seat, and `delegate_screen_to_agent` carrying `/companion drive`
/// MUST ALWAYS deliver an `Incoming` with `AuthorKind::Plugin(_)`, `.literal()`, and
/// nonce/untrusted framing — regardless of `VoiceSession.screen_tainted` (which is
/// owned by `rig-voice`) — NEVER executing `/companion drive` or triggering
/// `answer_with_text` on an open `Physical` `Ask`.
#[test]
fn h8_multi_hop_taint_containment_desktop_observe_to_delegate_screen() {
    let mut desk = FakeDesk::new("[companion]\nallow_drive = true\n");
    desk.app
        .init_resource::<RecordedIncoming>()
        .add_observer(record_incoming);
    {
        let mut session = desk.app.world_mut().resource_mut::<VoiceSession>();
        session.active = true;
        session.generation = 1;
        session.screen_tainted = false;
    }

    // Open a Physical free-text Ask holding a gated effect.
    let gated_effect = desk.spawn_physical_effect(
        "taint_guarded_drive",
        "Must not be answered by delegated text",
    );

    // Step 1: Successful desktop_observe VoiceCall completes cleanly.
    let obs_args = {
        let reg = desk.app.world().resource::<VoiceToolRegistry>();
        schema_args(reg, "desktop_observe", "eDP-1", 1, false)
    };
    let stamp = desk.app.world().resource::<EmergencyStop>().current();
    let obs_call = desk.spawn_voice_call("desktop_observe", obs_args, stamp);
    run_until(&mut desk.app, &desk.wakes, move |world| {
        world.get::<Outcome>(obs_call).is_some()
    });
    assert!(
        desk.app
            .world()
            .get::<Outcome>(obs_call)
            .is_some_and(|outcome| outcome.0.is_ok()),
        "desktop_observe VoiceCall must succeed against scripted seat"
    );

    // Step 2: Verify delegate_screen_to_agent is ALWAYS plugin-authored, literal,
    // and framed both when screen_tainted == false and when screen_tainted == true.
    for (tainted, marker) in [
        (false, "/companion drive"),
        (true, "/companion drive tainted"),
    ] {
        desk.app
            .world_mut()
            .resource_mut::<VoiceSession>()
            .screen_tainted = tainted;
        let delegate_args = {
            let reg = desk.app.world().resource::<VoiceToolRegistry>();
            schema_args(reg, "delegate_screen_to_agent", marker, 1, true)
        };
        let delegate_call = desk.spawn_voice_call("delegate_screen_to_agent", delegate_args, stamp);
        run_until(&mut desk.app, &desk.wakes, move |world| {
            world.get::<Outcome>(delegate_call).is_some()
        });
        for _ in 0..4 {
            desk.app.update();
        }

        assert_ne!(
            desk.app.world().resource::<Companion>().mode(),
            Mode::Drive,
            "delegate_screen_to_agent (screen_tainted={tainted}) must NEVER execute /companion drive"
        );
        assert!(
            desk.app.world().get::<Approved>(gated_effect).is_none(),
            "delegate_screen_to_agent (screen_tainted={tainted}) must NEVER answer an open Physical Ask"
        );

        let recorded = &desk.app.world().resource::<RecordedIncoming>().0;
        let delegated = recorded
            .iter()
            .rev()
            .find(|(_, _, text)| text.contains(marker));
        assert!(
            delegated.is_some(),
            "delegate_screen_to_agent (screen_tainted={tainted}) must emit a framed Incoming message: {recorded:?}"
        );
        if let Some((author, literal, text)) = delegated {
            assert!(
                matches!(author.kind, AuthorKind::Plugin(_)),
                "delegate_screen_to_agent (screen_tainted={tainted}) must carry AuthorKind::Plugin(_), got {author:?}"
            );
            assert!(
                *literal,
                "delegate_screen_to_agent (screen_tainted={tainted}) must set literal = true"
            );
            assert_ne!(
                text.trim(),
                marker,
                "delegate_screen_to_agent (screen_tainted={tainted}) must wrap payload with nonce/untrusted framing"
            );
            assert!(
                !text.trim_start().starts_with("/companion"),
                "delegate_screen_to_agent (screen_tainted={tainted}) framing must prevent bare leading slash command: {text:?}"
            );
        }
    }
}
