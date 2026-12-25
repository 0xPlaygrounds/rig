//! The plugin in a real Rig app, between a scripted seat and a scripted overlay.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rig_basics::approval::{ALLOW, DENY};
use rig_companion_proto::hud::*;
use rig_companion_proto::seat::*;
use rig_companion_proto::seat::Scope;
use rig_core::Model;
use rig_core::test_utils::MockStreamEvent;
use rig_harness::prelude::*;
use rig_harness::rig_core;
use rig_harness::rig_core::message::{CallId, ImageMediaType, Message as ChatMessage, ToolName, ToolResultContent};
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, ToolOutputs, answer_open, app_on, collect, connect, first_agent, log_ended,
    log_tool_outputs,
    pass_wall_clock, reply, run_until, start_call,
};
use serde_json::{Value, json};

use crate::host::{Host, Launch, lock, now_ms};
use crate::mode::{Companion, SavedMode};
use crate::*;

/// What the scripted seat does with the next requests.
#[derive(Default)]
struct Script {
    requests: Vec<SeatRequest>,
    elements: Vec<Element>,
    focus: Option<WindowId>,
    refuse_act: Option<RefusalCode>,
    /// Leave acts and observations unanswered.
    hang: bool,
    frames: u64,
}

struct Desk {
    app: App,
    wakes: Receiver<()>,
    agent: Entity,
    seat: Arc<Mutex<Script>>,
    seat_out: UnixStream,
    hud: Arc<Mutex<Vec<PluginToHud>>>,
    hud_out: UnixStream,
    hud_seq: u64,
    calls: u32,
}

fn send(out: &mut UnixStream, value: &impl serde::Serialize) {
    writeln!(out, "{}", serde_json::to_string(value).unwrap()).unwrap();
}

fn observed(script: &mut Script, req: u64, elements_only: bool) -> SeatEvent {
    script.frames += 1;
    SeatEvent::Observed {
        req,
        stamp: ObservationStamp {
            obs: format!("o{}", script.frames),
            frame_seq: script.frames,
            generation: 1,
            captured_at_ms: now_ms(),
            monitor: "eDP-1".into(),
            source: Rect { x: 0.0, y: 0.0, w: 1000.0, h: 500.0 },
            raster: if elements_only { [0, 0] } else { [2000, 1000] },
            scale: 2.0,
            transform: 0,
            topology: 1,
            focus: script.focus.clone(),
        },
        png_b64: if elements_only { String::new() } else { "AAAA".into() },
        elements: script.elements.clone(),
    }
}

/// A headless app: the plugin with children that are threads of this test.
fn desk(settings: &str, takeover: Takeover) -> Desk {
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.insert_resource(Settings::from_toml(settings))
        .insert_resource(Launch::default())
        .init_resource::<ToolOutputs>()
        .init_resource::<Ended>()
        .add_observer(log_ended)
        .add_observer(log_tool_outputs);
    collect::<Notice>(&mut app);
    collect::<Recalled>(&mut app);
    app.add_plugins((AgentPlugin, SessionLogPlugin, CompanionPlugin));
    app.world_mut().spawn(Answerer::default());
    app.finish();
    // Neither binary is there, and the person is told so.
    run_until(&mut app, &wakes, |world| world.resource::<Collected<Notice>>().0.len() >= 2);
    let agent = first_agent(app.world_mut()).unwrap();
    let host = app.world().resource::<Host>().clone();

    let (ours, theirs) = UnixStream::pair().unwrap();
    let seat = Arc::new(Mutex::new(Script::default()));
    let serving = host.clone();
    let requests = theirs.try_clone().unwrap();
    std::thread::spawn(move || serving.serve_seat(theirs, requests));
    let (script, mut out) = (seat.clone(), ours.try_clone().unwrap());
    let input = BufReader::new(ours.try_clone().unwrap());
    std::thread::spawn(move || {
        for line in input.lines().map_while(Result::ok) {
            let request: SeatRequest = serde_json::from_str(&line).unwrap();
            let mut script = lock(&script);
            script.requests.push(request.clone());
            let answer = match request {
                SeatRequest::Observe { .. } if script.hang => None,
                SeatRequest::Observe { req, scope, .. } => Some(observed(&mut script, req, scope == Scope::Elements)),
                SeatRequest::Act { req, .. } => match script.refuse_act {
                    _ if script.hang => None,
                    Some(code) => Some(SeatEvent::Refused { req, code, why: "scripted".into() }),
                    None => Some(SeatEvent::Acted { req, held_clear: true }),
                },
                _ => None,
            };
            if let Some(answer) = answer {
                send(&mut out, &answer);
            }
        }
    });

    let (hud_ours, hud_theirs) = UnixStream::pair().unwrap();
    let serving = host.clone();
    std::thread::spawn(move || {
        if let Err(why) = serving.serve_hud(hud_theirs) {
            serving.hud_ended(why);
        }
    });
    let hud = Arc::new(Mutex::new(Vec::new()));
    let input = BufReader::new(hud_ours.try_clone().unwrap());
    let log = hud.clone();
    std::thread::spawn(move || {
        for line in input.lines().map_while(Result::ok) {
            let frame: Frame<PluginToHud> = serde_json::from_str(&line).unwrap();
            lock(&log).push(frame.msg);
        }
    });
    let mut desk = Desk {
        app,
        wakes,
        agent,
        seat,
        seat_out: ours,
        hud,
        hud_out: hud_ours,
        hud_seq: 0,
        calls: 0,
    };
    desk.hud_says(HudToPlugin::Ready {
        protocol_version: 1,
        backend: "scripted".into(),
        capabilities: HudCapabilities {
            layer_shell: true,
            partial_input_region: true,
            keyboard_interactivity_none: true,
            capture_exclusion: CaptureExclusion::CompositorRule,
            confirmation_provenance: Provenance::None,
            confirmation_capability: ConfirmationCapability::LocalDisarmed,
            confirmation_trusted: false,
        },
    });
    desk.seat_says(SeatEvent::Ready { takeover, headless_only: true });
    desk.until(|desk| {
        let companion = desk.app.world().resource::<Companion>();
        companion.takeover == takeover && companion.overlay
    });
    desk
}

const DRIVE: &str = "[companion]\nallow_drive = true\nconfirm_unknown_click = false";

impl Desk {
    fn hud_says(&mut self, msg: HudToPlugin) {
        self.hud_seq += 1;
        send(&mut self.hud_out, &Frame { seq: self.hud_seq, msg });
    }

    fn seat_says(&mut self, event: SeatEvent) {
        send(&mut self.seat_out, &event);
    }

    fn until(&mut self, done: impl Fn(&mut Self) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done(self) {
            assert!(Instant::now() < deadline, "waited in vain; asks: {:?}, overlay: {:?}", self.asks(), lock(&self.hud));
            self.app.update();
            self.wakes.recv_timeout(Duration::from_millis(10)).ok();
        }
    }

    fn frames(&mut self, n: usize) {
        for _ in 0..n {
            self.app.update();
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn call(&mut self, tool: &str, args: Value) -> Entity {
        self.calls += 1;
        let id = format!("c{}", self.calls);
        start_call(self.app.world_mut(), self.agent, (tool, &id), args).unwrap()
    }

    /// The answer's text, without its image.
    fn outcome(&mut self, id: &str) -> Option<String> {
        let output = self.app.world().resource::<ToolOutputs>().0.get(id).cloned()?;
        let parts: Value = serde_json::from_str(&output).unwrap_or_default();
        let text = parts.get(0).and_then(|part| part.get("text")).and_then(Value::as_str);
        Some(text.map_or(output.clone(), str::to_owned))
    }

    /// Runs a call to its answer.
    fn run(&mut self, tool: &str, args: Value) -> String {
        self.call(tool, args);
        self.finish()
    }

    /// Waits for the latest call's answer.
    fn finish(&mut self) -> String {
        let id = format!("c{}", self.calls);
        let key = id.clone();
        self.until(move |desk| desk.outcome(&key).is_some());
        self.outcome(&id).unwrap()
    }

    fn command(&mut self, line: &str) -> String {
        self.app.world_mut().resource_mut::<Collected<Notice>>().0.clear();
        self.app.world_mut().resource_mut::<Collected<Recalled>>().0.clear();
        let agent = self.agent;
        self.app.world_mut().trigger(RunCommand::new(agent, line));
        self.frames(2);
        let world = self.app.world();
        let notices = world.resource::<Collected<Notice>>().0.iter().map(|n| n.text.clone());
        let refused = world.resource::<Collected<Recalled>>().0.iter().filter_map(|r| r.why.clone());
        notices.chain(refused).collect::<Vec<_>>().join("\n")
    }

    fn observe(&mut self) -> String {
        let text = self.run(OBSERVE_TOOL, json!({}));
        assert!(text.starts_with("obs `"), "{text}");
        text.split('`').nth(1).unwrap().to_owned()
    }

    fn mode(&self) -> Mode {
        self.app.world().resource::<Companion>().mode()
    }

    fn acts(&self) -> usize {
        lock(&self.seat).requests.iter().filter(|r| matches!(r, SeatRequest::Act { .. })).count()
    }

    fn asks(&mut self) -> Vec<String> {
        let world = self.app.world_mut();
        world
            .query_filtered::<&Ask, (With<HoldOf>, Without<Outcome>)>()
            .iter(world)
            .map(|ask| format!("{} {}", ask.title, ask.body))
            .collect()
    }

    /// The approval on the overlay: its id, nonce and whether it can be approved there.
    fn confirm(&mut self) -> (String, String, bool) {
        let find = |desk: &mut Self| {
            lock(&desk.hud).iter().rev().find_map(|msg| match msg {
                PluginToHud::ShowConfirm { review_id, nonce, approve_enabled, settle_ms: 500, .. } => {
                    Some((review_id.clone(), nonce.clone(), *approve_enabled))
                }
                _ => None,
            })
        };
        self.until(move |desk| find(desk).is_some());
        find(self).unwrap()
    }

    fn decide(&mut self, review_id: &str, nonce: &str, approved: bool, input_at_ms: u64) {
        self.hud_says(HudToPlugin::ConfirmDecision {
            review_id: review_id.into(),
            nonce: nonce.into(),
            approved,
            source: DecisionSource::Pointer,
            elapsed_ms: 9_999,
            input_at_ms,
        });
    }

    fn press(&mut self, at_ms: u64) {
        self.seat_says(SeatEvent::PhysicalInput { at_ms, kind: PhysicalKind::LeftButtonPress });
    }

    fn shown(&mut self, review_id: &str, nonce: &str) {
        self.hud_says(HudToPlugin::ConfirmShown {
            review_id: review_id.into(),
            nonce: nonce.into(),
            // A lie in the overlay's favour: only the plugin's clock counts.
            shown_at_ms: 0,
        });
    }

    fn settle(&mut self, ms: u64) {
        let until = now_ms() + ms;
        while now_ms() < until {
            self.frames(1);
        }
    }
}

fn element(id: u32, name: &str, sensitive: bool) -> Element {
    Element {
        id,
        role: "push button".into(),
        name: name.into(),
        app: Some("firefox".into()),
        bounds: Some(Rect { x: 100.0, y: 100.0, w: 50.0, h: 20.0 }),
        sensitive,
    }
}

fn window(class: &str, pid: u32) -> Option<WindowId> {
    Some(WindowId { address: "0xa".into(), pid, start_time: None, class: class.into() })
}

fn verbs(obs: &str) -> Vec<(bool, Value)> {
    let act = |on_element, mut args: Value| {
        args["obs"] = json!(obs);
        (on_element, args)
    };
    vec![
        act(true, json!({"action": "press", "element": 1})),
        act(true, json!({"action": "focus", "element": 1})),
        act(true, json!({"action": "type", "element": 1, "text": "hi"})),
        act(false, json!({"action": "type", "text": "hi"})),
        act(false, json!({"action": "move", "at": [10, 10]})),
        act(false, json!({"action": "click", "at": [10, 10]})),
        act(false, json!({"action": "drag", "at": [10, 10], "to": [50, 50]})),
        act(false, json!({"action": "scroll", "at": [10, 10], "direction": "down"})),
        act(false, json!({"action": "key", "keys": "ctrl+l"})),
        act(false, json!({"action": "hold", "keys": "shift", "hold_ms": 200})),
    ]
}

#[test]
fn nothing_starts_and_no_tool_is_offered_without_a_person_at_a_desktop() {
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin, CompanionPlugin));
    app.finish();
    app.update();
    let world = app.world_mut();
    let offered: Vec<String> = world.query::<&ToolDef>().iter(world).map(|def| def.0.name.to_string()).collect();
    assert_eq!(offered, Vec::<String>::new());
    assert!(!world.contains_resource::<Host>());
    assert!(world.resource::<Companion>().disabled().unwrap().contains("nobody sits"));
}

#[test]
fn the_systems_commute_with_everything_they_say_they_do() {
    let mut desk = desk("", Takeover::ShortcutOnly);
    let conflicts = rig_harness::stage_conflicts(desk.app.world_mut());
    assert!(conflicts.is_empty(), "{}", conflicts.join("\n"));
}

#[test]
fn g8_every_verb_in_every_mode_at_the_public_tools() {
    let mut desk = desk(DRIVE, Takeover::Evdev);
    lock(&desk.seat).elements = vec![element(1, "Search", false)];
    lock(&desk.seat).focus = window("firefox", 1);
    for mode in ["guide", "background", "drive"] {
        assert!(desk.command(&format!("companion {mode}")).contains(mode));
        for verb in 0..10 {
            let obs = desk.observe();
            let (on_element, args) = verbs(&obs).swap_remove(verb);
            let before = desk.acts();
            let text = desk.run(ACT_TOOL, args.clone());
            let allowed = mode == "drive" || (mode == "background" && on_element);
            assert_eq!(text.starts_with("Done."), allowed, "{mode} {args}: {text}");
            assert_eq!(desk.acts() - before, usize::from(allowed), "{mode} {args}");
            if !allowed {
                assert!(text.contains("mode"), "{text}");
            }
        }
        // Looking and pointing work in every mode.
        let obs = desk.observe();
        let drew = desk.run(DRAW_TOOL, json!({"action": "circle", "at": [100, 50], "obs": obs}));
        assert!(drew.starts_with("Drew"), "{drew}");
    }
    // Image pixels became global logical ones.
    assert!(lock(&desk.hud).iter().any(|msg| matches!(
        msg, PluginToHud::Draw { shape: Shape::Circle { cx: 50.0, cy: 25.0, r: 20.0 }, .. })));
    let seat = lock(&desk.seat);
    let clicked = |r: &&SeatRequest| matches!(r, SeatRequest::Act { action: Action::Click { x: 5.0, y: 5.0, .. }, .. });
    assert_eq!(seat.requests.iter().filter(clicked).count(), 1);
    // Every act was armed for itself alone and disarmed after.
    let mut armed = None;
    for request in &seat.requests {
        match request {
            SeatRequest::Arm { epoch, .. } => assert_eq!(armed.replace(*epoch), None),
            SeatRequest::Act { epoch, .. } => assert_eq!(armed, Some(*epoch)),
            SeatRequest::Disarm { .. } => armed = None,
            _ => {}
        }
    }
    assert_eq!(armed, None);
}

#[test]
fn drive_needs_the_setting_a_takeover_and_the_person() {
    let mut off = desk("", Takeover::Evdev);
    let refused = off.run(MODE_TOOL, json!({"mode": "drive"}));
    assert!(refused.contains("allow_drive"), "{refused}");
    assert!(off.command("companion drive").contains("allow_drive"));

    let mut deaf = desk(DRIVE, Takeover::None);
    assert!(deaf.run(MODE_TOOL, json!({"mode": "drive"})).contains("take over"));
    assert_eq!(deaf.mode(), Mode::Guide);

    let mut desk = desk(DRIVE, Takeover::ShortcutOnly);
    desk.call(MODE_TOOL, json!({"mode": "drive"}));
    desk.until(|desk| !desk.asks().is_empty());
    assert_eq!(desk.mode(), Mode::Guide);
    assert!(answer_open(desk.app.world_mut(), "Allow `companion_mode`?", &Answer::choice(DENY)));
    assert!(desk.finish().contains("denied"));
    assert_eq!(desk.mode(), Mode::Guide);
    desk.call(MODE_TOOL, json!({"mode": "drive"}));
    desk.until(|desk| !desk.asks().is_empty());
    assert!(answer_open(desk.app.world_mut(), "Allow `companion_mode`?", &Answer::choice(ALLOW)));
    assert!(desk.finish().contains("drive"));
    assert_eq!(desk.mode(), Mode::Drive);
    assert_eq!(desk.app.world().resource::<SavedMode>().0, "background", "drive is never saved");

    // Lowering asks nobody.
    desk.run(MODE_TOOL, json!({"mode": "guide"}));
    assert_eq!(desk.mode(), Mode::Guide);
}

#[test]
fn an_approval_on_the_overlay_needs_a_finger_after_half_a_second() {
    let mut desk = desk(DRIVE, Takeover::Evdev);
    lock(&desk.seat).requests.clear();
    desk.call(MODE_TOOL, json!({"mode": "drive"}));
    let (id, nonce, enabled) = desk.confirm();
    assert!(enabled);
    assert_eq!(nonce.len(), 32, "128 bits");
    desk.settle(20);
    assert!(matches!(
        lock(&desk.seat).requests.first(),
        Some(SeatRequest::Disarm { why: DisarmReason::ConfirmOpen, .. })
    ));
    let open = |desk: &mut Desk| desk.asks().len() == 1 && desk.mode() == Mode::Guide;

    // Before it was shown.
    let at = now_ms();
    desk.press(at);
    desk.decide(&id, &nonce, true, at);
    desk.settle(60);
    assert!(open(&mut desk));
    desk.shown(&id, &nonce);
    desk.settle(100);
    // At 100 ms, by a real finger.
    let at = now_ms();
    desk.press(at);
    desk.decide(&id, &nonce, true, at);
    desk.settle(500);
    assert!(open(&mut desk), "a click before the half second counted");
    // After it, but no finger pressed anything.
    desk.decide(&id, &nonce, true, now_ms());
    desk.settle(400);
    assert!(open(&mut desk), "a synthetic click counted");
    // A finger pressed, a while before the click claimed.
    let at = now_ms();
    desk.press(at - 200);
    desk.decide(&id, &nonce, true, at);
    desk.settle(400);
    assert!(open(&mut desk), "an unrelated press counted");
    // Another nonce.
    let at = now_ms();
    desk.press(at);
    desk.decide(&id, "0123456789abcdef0123456789abcdef", true, at);
    desk.settle(400);
    assert!(open(&mut desk), "a guessed nonce counted");
    // The person, at last; the hardware's report trails the overlay's.
    let at = now_ms();
    desk.decide(&id, &nonce, true, at + 3);
    desk.settle(30);
    desk.press(at);
    desk.until(|desk| desk.mode() == Mode::Drive);
    assert!(desk.finish().contains("drive"));
    desk.until(|desk| lock(&desk.hud).iter().any(|m| matches!(m, PluginToHud::CancelConfirm { .. })));
}

#[test]
fn the_overlay_cannot_approve_where_fingers_cannot_be_heard_but_can_always_deny() {
    let mut desk = desk(DRIVE, Takeover::ShortcutOnly);
    desk.call(MODE_TOOL, json!({"mode": "background"}));
    let (id, nonce, enabled) = desk.confirm();
    assert!(!enabled);
    desk.shown(&id, &nonce);
    desk.settle(520);
    let at = now_ms();
    desk.press(at);
    desk.decide(&id, &nonce, true, at);
    desk.settle(400);
    assert_eq!((desk.asks().len(), desk.mode()), (1, Mode::Guide));
    desk.decide(&id, &nonce, false, now_ms());
    assert!(desk.finish().contains("denied"));
    assert_eq!(desk.mode(), Mode::Guide);
}

/// Drives, with one act waiting for an approval in the terminal.
fn waiting_act() -> (Desk, Entity) {
    let mut desk = desk(DRIVE, Takeover::ShortcutOnly);
    desk.command("companion drive");
    let obs = desk.observe();
    let call = desk.call(ACT_TOOL, json!({"action": "click", "at": [10, 10], "target": "Send", "obs": obs}));
    desk.until(|desk| desk.asks().len() == 1);
    assert!(desk.asks()[0].contains("Click “Send”"));
    (desk, call)
}

fn allow(desk: &mut Desk) -> String {
    assert!(answer_open(desk.app.world_mut(), "Allow `desktop_act`?", &Answer::choice(ALLOW)));
    desk.finish()
}

#[test]
fn g6_an_approval_does_not_outrank_what_changed_while_it_waited() {
    let (mut desk, _) = waiting_act();
    assert!(allow(&mut desk).starts_with("Done."), "the control: nothing changed");
    assert_eq!(desk.acts(), 1);

    let (mut desk, _) = waiting_act();
    desk.seat_says(SeatEvent::Takeover { at_ms: now_ms(), source: TakeoverSource::EvdevMotion });
    desk.until(|desk| desk.mode() == Mode::Guide);
    assert!(allow(&mut desk).contains("mode"));
    assert_eq!(desk.acts(), 0);

    let (mut desk, _) = waiting_act();
    desk.hud_says(HudToPlugin::UserTogglePause { input_at_ms: now_ms() });
    desk.settle(50);
    assert!(allow(&mut desk).contains("paused"));
    assert_eq!(desk.acts(), 0);

    // The seat judges the desktop itself, whatever was approved.
    let (mut desk, _) = waiting_act();
    lock(&desk.seat).refuse_act = Some(RefusalCode::StaleTopology);
    assert!(allow(&mut desk).contains("StaleTopology"));
}

#[test]
fn acts_are_foreground_and_a_detached_one_never_starts() {
    let mut desk = desk(DRIVE, Takeover::ShortcutOnly);
    desk.command("companion drive");
    let obs = desk.observe();
    let act = json!({"action": "click", "at": [10, 10], "target": "Send", "obs": obs});
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("a1", ACT_TOOL, act),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        reply("Never mind."),
        reply("I see."),
    ]);
    let agent = desk.agent;
    desk.app.world_mut().entity_mut(agent).insert(connect(&model).unwrap());
    desk.app.world_mut().trigger(Deliver::new(agent, "Click it.", DeliveryMode::Queue));
    desk.until(|desk| desk.asks().len() == 1);
    let world = desk.app.world_mut();
    let calls = world.query_filtered::<Has<Foreground>, With<ToolRequest>>().iter(world).collect::<Vec<_>>();
    assert_eq!(calls, [true], "a nudge must not detach it");
    // The user says something else: the model is answered with a receipt and the call detaches.
    desk.app.world_mut().trigger(Deliver::new(agent, "Wait, not that.", DeliveryMode::Steer));
    desk.until(|desk| {
        let world = desk.app.world_mut();
        world.query::<&Detached>().iter(world).count() == 1
    });
    assert!(answer_open(desk.app.world_mut(), "Allow `desktop_act`?", &Answer::choice(ALLOW)));
    desk.until(|desk| desk.outcome("a1").is_some());
    assert!(desk.outcome("a1").unwrap().contains("moved on"));
    assert_eq!(desk.acts(), 0);
}

#[test]
fn a_stop_reaches_the_seat_before_the_apps_next_frame_and_spends_the_act() {
    let mut desk = desk(DRIVE, Takeover::Evdev);
    lock(&desk.seat).focus = window("firefox", 1);
    desk.command("companion drive");
    let obs = desk.observe();
    lock(&desk.seat).hang = true;
    desk.call(ACT_TOOL, json!({"action": "click", "at": [10, 10], "obs": obs}));
    desk.until(|desk| desk.acts() == 1);
    let host = desk.app.world().resource::<Host>().clone();
    let ticket = host.seat().ticket().unwrap();
    lock(&desk.seat).requests.clear();
    // No frame runs from here until the disarm is there.
    let since = Instant::now();
    desk.hud_says(HudToPlugin::UserStop { input_at_ms: now_ms() });
    while lock(&desk.seat).requests.is_empty() {
        assert!(since.elapsed() < Duration::from_millis(100), "the stop waited for a frame");
        std::thread::sleep(Duration::from_micros(100));
    }
    println!("HUD stop -> seat disarm: {:?}, no app frame in between", since.elapsed());
    assert!(matches!(lock(&desk.seat).requests[0], SeatRequest::Disarm { why: DisarmReason::UserStop, .. }));
    // An act decided before the stop finds its ticket spent.
    let late = host.seat().act(
        ticket,
        Mode::Drive,
        "o1".into(),
        Action::Move { x: 1.0, y: 1.0 },
        false,
        &rig_core::tool::CancelScope::new().token(),
    );
    assert_eq!(late, Err(crate::host::NoAnswer::Revoked));
    assert!(!lock(&desk.seat).requests.iter().any(|r| matches!(r, SeatRequest::Arm { .. })));
    // Nor is there a new one until the app has taken the stop in.
    assert_eq!(host.seat().ticket(), None);
    desk.until(|desk| desk.mode() == Mode::Guide);
    assert!(host.seat().ticket().is_some());
    desk.seat_says(SeatEvent::Takeover { at_ms: now_ms(), source: TakeoverSource::EvdevKey });
    while host.seat().ticket().is_some() {
        std::thread::sleep(Duration::from_micros(100));
    }
    desk.until(|_| host.seat().ticket().is_some());
}

#[test]
fn a_reply_gets_one_act_unless_all_name_elements() {
    let run = |mode: &str, acts: [Value; 2]| {
        let mut desk = desk(DRIVE, Takeover::Evdev);
        lock(&desk.seat).elements = vec![element(1, "Search", false)];
        lock(&desk.seat).focus = window("firefox", 1);
        desk.command(&format!("companion {mode}"));
        let obs = desk.observe();
        let acts = acts.map(|mut act| {
            act["obs"] = json!(obs);
            act
        });
        let [first, second] = acts;
        let model = Model::from_stream_turns([
            vec![
                MockStreamEvent::tool_call("a1", ACT_TOOL, first),
                MockStreamEvent::tool_call("a2", ACT_TOOL, second),
                MockStreamEvent::final_response_with_default_usage(),
            ],
            reply("ok"),
        ]);
        let agent = desk.agent;
        desk.app.world_mut().entity_mut(agent).insert(connect(&model).unwrap());
        desk.app.world_mut().trigger(Deliver::new(agent, "Go.", DeliveryMode::Queue));
        desk.until(|desk| desk.outcome("a1").is_some() && desk.outcome("a2").is_some());
        ["a1", "a2"].map(|id| desk.outcome(id).unwrap())
    };
    let press = || json!({"action": "press", "element": 1});
    let click = || json!({"action": "click", "at": [10, 10]});
    let [first, second] = run("drive", [click(), press()]);
    assert!(first.starts_with("Done."), "{first}");
    assert!(second.contains("only one `desktop_act`"), "{second}");
    let keys = [json!({"action": "key", "keys": "ctrl+l"}), json!({"action": "type", "text": "example.org"})];
    let [first, second] = run("drive", keys);
    assert!(first.starts_with("Done.") && second.starts_with("Done."), "{first}\n{second}");
    let [first, second] = run("background", [press(), press()]);
    assert!(first.starts_with("Done.") && second.starts_with("Done."), "{first}\n{second}");
}

#[test]
fn the_policy_refuses_or_asks_before_the_seat_hears_of_it() {
    let mut desk = desk(DRIVE, Takeover::Evdev);
    lock(&desk.seat).elements = vec![element(1, "Delete account", false), element(2, "Password", true)];
    lock(&desk.seat).focus = window("foot", 1);
    desk.command("companion drive");
    let act = |desk: &mut Desk, mut args: Value| {
        args["obs"] = json!(desk.observe());
        desk.call(ACT_TOOL, args);
        let id = format!("c{}", desk.calls);
        desk.until(|desk| desk.outcome(&id).is_some() || !desk.asks().is_empty());
        if let Some(text) = desk.outcome(&id) {
            return text;
        }
        let asked = desk.asks().join("");
        assert!(answer_open(desk.app.world_mut(), "Allow `desktop_act`?", &Answer::choice(DENY)));
        desk.finish();
        format!("asked: {asked}")
    };
    let before = desk.acts();
    for (args, expected) in [
        (json!({"action": "press", "element": 1}), "asked"),
        // The same button by its place on screen.
        (json!({"action": "click", "at": [220, 210]}), "asked"),
        (json!({"action": "type", "element": 2, "text": "x"}), "password"),
        (json!({"action": "type", "text": "rm -rf ~"}), "forbids"),
        (json!({"action": "type", "text": "ls\n"}), "asked"),
        (json!({"action": "key", "keys": "Return"}), "asked"),
        // Spellings the frozen policy does not know by themselves.
        (json!({"action": "key", "keys": "Control_L+q"}), "asked"),
        (json!({"action": "hold", "keys": "shift", "hold_ms": 1001}), "cap"),
        (json!({"action": "click", "at": [1, 1], "text": "stray"}), "takes no `text`"),
        (json!({"action": "click", "at": [9000, 1]}), "outside"),
        (json!({"action": "press", "element": 9}), "no element #9"),
    ] {
        let got = act(&mut desk, args.clone());
        assert!(got.contains(expected), "{args}: {got}");
    }
    assert_eq!(desk.acts(), before);
    // Split over two calls, a command is still one line.
    assert!(act(&mut desk, json!({"action": "type", "text": "rm -r"})).starts_with("Done."));
    assert!(act(&mut desk, json!({"action": "type", "text": "f ~"})).contains("forbids"));
    // The terminal this test runs in.
    lock(&desk.seat).focus = window("foot", std::process::id());
    assert!(act(&mut desk, json!({"action": "type", "text": "a"})).contains("terminal this agent runs in"));
    lock(&desk.seat).focus = None;
    assert!(act(&mut desk, json!({"action": "type", "text": "a"})).contains("unknown"));
    let forged = desk.run(ACT_TOOL, json!({"action": "press", "element": 1, "obs": "o9999"}));
    assert!(forged.contains("no observation of yours"));
}

#[test]
fn the_overlay_hides_before_a_capture_or_nothing_is_captured() {
    let mut desk = desk("", Takeover::ShortcutOnly);
    // This overlay cannot be excluded by the compositor.
    let host = desk.app.world().resource::<Host>().clone();
    let (ours, theirs) = UnixStream::pair().unwrap();
    std::thread::spawn(move || host.serve_hud(theirs));
    let mut hello = String::new();
    let mut input = BufReader::new(ours.try_clone().unwrap());
    input.read_line(&mut hello).unwrap();
    desk.hud_out = ours;
    desk.hud_seq = 0;
    desk.hud_says(HudToPlugin::Ready {
        protocol_version: 1,
        backend: "scripted".into(),
        capabilities: HudCapabilities {
            layer_shell: true,
            partial_input_region: true,
            keyboard_interactivity_none: true,
            capture_exclusion: CaptureExclusion::HideAck,
            confirmation_provenance: Provenance::None,
            confirmation_capability: ConfirmationCapability::Unavailable,
            confirmation_trusted: false,
        },
    });
    let hides = Arc::new(Mutex::new(Vec::new()));
    let log = hides.clone();
    let seat = desk.seat.clone();
    std::thread::spawn(move || {
        for line in input.lines().map_while(Result::ok) {
            let frame: Frame<PluginToHud> = serde_json::from_str(&line).unwrap();
            if let PluginToHud::SetCaptureHidden { token, hidden, lease_ms } = frame.msg {
                let observed = lock(&seat).requests.iter().filter(|r| matches!(r, SeatRequest::Observe { .. })).count();
                assert!(lease_ms <= 1_000);
                lock(&log).push((token, hidden, observed));
            }
        }
    });
    desk.settle(50);
    // It never confirms: nothing is captured.
    let text = desk.run(OBSERVE_TOOL, json!({}));
    assert!(text.contains("did not hide"), "{text}");
    assert_eq!(lock(&hides).iter().map(|h| (h.1, h.2)).collect::<Vec<_>>(), [(true, 0), (false, 0)]);
    lock(&hides).clear();
    // It confirms: captured in between, then shown again.
    desk.call(OBSERVE_TOOL, json!({}));
    desk.until(|_| !lock(&hides).is_empty());
    let token = lock(&hides)[0].0;
    desk.hud_says(HudToPlugin::CaptureHiddenAck { token, hidden: true, presented_at_ms: now_ms() });
    assert!(desk.finish().starts_with("obs `"));
    desk.until(|_| lock(&hides).len() == 2);
    assert_eq!(lock(&hides).iter().map(|h| (h.1, h.2)).collect::<Vec<_>>(), [(true, 0), (false, 1)]);
}

#[test]
fn drive_ends_when_idle_stopped_or_left_and_the_children_with_the_app() {
    let mut desk = desk(DRIVE, Takeover::Evdev);
    desk.command("companion drive");
    pass_wall_clock(desk.app.world_mut(), Duration::from_secs(14 * 60));
    desk.frames(3);
    assert_eq!(desk.mode(), Mode::Drive);
    pass_wall_clock(desk.app.world_mut(), Duration::from_secs(2 * 60));
    desk.until(|desk| desk.mode() == Mode::Guide);

    desk.command("companion drive");
    assert_eq!(desk.mode(), Mode::Drive);
    desk.command("companion stop");
    assert_eq!(desk.mode(), Mode::Guide);

    desk.command("companion drive");
    desk.app.world_mut().write_message(AppExit::Success);
    desk.app.update();
    assert_eq!(desk.app.world().resource::<SavedMode>().0, "background");
    std::thread::sleep(Duration::from_millis(30));
    let last = lock(&desk.seat).requests.iter().rev().take(2).cloned().collect::<Vec<_>>();
    assert!(matches!(
        last.as_slice(),
        [SeatRequest::Shutdown, SeatRequest::Disarm { why: DisarmReason::Shutdown, .. }]
    ));
    assert_eq!(lock(&desk.hud).last(), Some(&PluginToHud::Shutdown));
}

#[test]
fn the_overlay_follows_the_agents() {
    let mut desk = desk("", Takeover::ShortcutOnly);
    let model = Model::from_stream_turns([reply("All done here.\nMore detail.")]);
    let agent = desk.agent;
    desk.app.world_mut().entity_mut(agent).insert(connect(&model).unwrap());
    desk.app.world_mut().trigger(Deliver::new(agent, "Hello.", DeliveryMode::Queue));
    let done = CompanionState::Done { summary: "All done here.".into() };
    let has = |desk: &Desk, wanted: &CompanionState| {
        lock(&desk.hud).iter().any(|m| matches!(m, PluginToHud::State { state } if state == wanted))
    };
    desk.until(|desk| has(desk, &done));
    assert!(has(&desk, &CompanionState::Idle) && has(&desk, &CompanionState::Thinking));
    let hud = lock(&desk.hud);
    let roster = hud.iter().rev().find_map(|m| match m {
        PluginToHud::Roster { agents } => Some(agents.clone()),
        _ => None,
    });
    let [pip] = roster.unwrap().try_into().unwrap();
    assert!(pip.active && pip.state == PipState::Done);
}

#[test]
fn only_the_newest_screenshots_stay_in_the_request() {
    let shot = |tool: &str, id: &str| {
        let result = rig_core::message::ToolResult {
            call: CallId::from_wire(id),
            name: ToolName::new(tool).unwrap(),
            content: vec![
                ToolResultContent::text(id.to_owned()),
                ToolResultContent::image_base64("AAAA".to_owned(), Some(ImageMediaType::PNG), None),
            ],
            is_error: false,
        };
        ChatMessage::User { content: vec![UserContent::ToolResult(result)] }
    };
    let tools = [OBSERVE_TOOL, "read", ACT_TOOL, OBSERVE_TOOL, ACT_TOOL, OBSERVE_TOOL];
    let messages = tools.iter().enumerate().map(|(i, tool)| shot(tool, &format!("c{i}")));
    let mut history = rig_core::conversation::Conversation::from_messages(messages.collect::<Vec<_>>());
    elide_screenshots(&mut history, 3);
    let kept: Vec<bool> = history
        .messages()
        .iter()
        .map(|message| serde_json::to_string(message.as_ref()).unwrap().contains("AAAA"))
        .collect();
    assert_eq!(kept, [false, true, false, true, true, true]);
}

/// Runs `agent` on a model that calls `desktop_act` once a turn, forever as far as it gets.
fn acting(desk: &mut Desk, agent: Entity, act: &Value) {
    let turn = |id: &str| {
        vec![
            MockStreamEvent::tool_call(id, ACT_TOOL, act.clone()),
            MockStreamEvent::final_response_with_default_usage(),
        ]
    };
    let model = Model::from_stream_turns([turn("a1"), turn("a2"), turn("a3")]);
    let world = desk.app.world_mut();
    world.entity_mut(agent).insert(connect(&model).unwrap());
    world.trigger(Deliver::new(agent, "Go.", DeliveryMode::Queue));
}

#[test]
fn a_stop_or_a_takeover_leaves_guide_and_ends_the_turn_that_acted() {
    let takeover = |source| SeatEvent::Takeover { at_ms: now_ms(), source };
    let hud_stop = || HudToPlugin::UserStop { input_at_ms: now_ms() };
    for (mode, how) in [
        ("drive", "hud"),
        ("drive", "motion"),
        ("drive", "key"),
        ("drive", "escape"),
        ("drive", "command"),
        ("background", "hud"),
        ("background", "escape"),
        ("background", "command"),
    ] {
        let mut desk = desk(DRIVE, Takeover::Evdev);
        lock(&desk.seat).elements = vec![element(1, "Search", false)];
        desk.command(&format!("companion {mode}"));
        let obs = desk.observe();
        lock(&desk.seat).hang = true;
        let agent = desk.agent;
        acting(&mut desk, agent, &json!({"action": "press", "element": 1, "obs": obs}));
        desk.until(|desk| desk.acts() == 1);
        match how {
            "hud" => desk.hud_says(hud_stop()),
            "motion" => desk.seat_says(takeover(TakeoverSource::EvdevMotion)),
            "key" => desk.seat_says(takeover(TakeoverSource::EvdevKey)),
            "escape" => desk.seat_says(takeover(TakeoverSource::EscapeDouble)),
            _ => drop(desk.command("companion stop")),
        }
        desk.until(|desk| desk.mode() == Mode::Guide);
        desk.until(|desk| !desk.app.world().resource::<Ended>().0.is_empty());
        lock(&desk.seat).hang = false;
        desk.settle(60);
        let world = desk.app.world();
        let ended = &world.resource::<Ended>().0;
        assert!(matches!(ended.as_slice(), [TurnOutcome::Stopped(_)]), "{mode} {how}: {ended:?}");
        assert!(world.get::<ActiveTurn>(agent).is_none());
        assert_eq!(world.resource::<SavedMode>().0, "guide");
        assert_eq!(desk.acts(), 1, "{mode} {how}: it acted again");
        // On elements either, not without a new approval.
        lock(&desk.seat).focus = None;
        let obs = desk.observe();
        let text = desk.run(ACT_TOOL, json!({"action": "press", "element": 1, "obs": obs}));
        assert!(text.contains("guide mode"), "{mode} {how}: {text}");
    }
}

#[test]
fn the_overlay_knows_of_drive_and_stops_it_while_the_user_looks_at_another_agent() {
    let mut desk = desk(DRIVE, Takeover::Evdev);
    let driver = desk.agent;
    desk.command("companion drive");
    let world = desk.app.world_mut();
    let other = spawn_root(world, (AgentId("idle-one".to_owned()), Name::new("idle one"))).id();
    world.insert_resource(ShownAgent(Some(other)));
    // Between two acts: it drives, but at this moment only looks.
    lock(&desk.seat).hang = true;
    let model = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("a1", OBSERVE_TOOL, json!({})),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        reply("Done."),
    ]);
    desk.app.world_mut().entity_mut(driver).insert(connect(&model).unwrap());
    desk.app.world_mut().trigger(Deliver::new(driver, "Go.", DeliveryMode::Queue));
    desk.until(|desk| lock(&desk.seat).requests.iter().any(|r| matches!(r, SeatRequest::Observe { .. })));
    desk.frames(5);
    let last = |desk: &Desk| {
        let hud = lock(&desk.hud);
        let mode = hud.iter().rev().find_map(|m| match m {
            PluginToHud::ModeChanged { mode } => Some(*mode),
            _ => None,
        });
        let state = hud.iter().rev().find_map(|m| match m {
            PluginToHud::State { state } => Some(state.clone()),
            _ => None,
        });
        (mode, state)
    };
    assert_eq!(desk.app.world().resource::<ShownAgent>().0, Some(other));
    assert_eq!(last(&desk), (Some(Mode::Drive), Some(CompanionState::Idle)), "the one looked at is idle");
    // The Stop on screen stops the one that drives.
    desk.hud_says(HudToPlugin::UserStop { input_at_ms: now_ms() });
    desk.until(|desk| !desk.app.world().resource::<Ended>().0.is_empty());
    assert!(matches!(desk.app.world().resource::<Ended>().0.as_slice(), [TurnOutcome::Stopped(_)]));
    assert!(desk.app.world().get::<ActiveTurn>(driver).is_none());
    desk.until(|desk| last(desk).0 == Some(Mode::Guide));
    assert_eq!(desk.mode(), Mode::Guide);
}

#[test]
fn a_question_that_times_out_on_the_overlay_stays_open_in_the_terminal() {
    let mut desk = desk(DRIVE, Takeover::Evdev);
    desk.call(MODE_TOOL, json!({"mode": "background"}));
    let (id, nonce, _) = desk.confirm();
    desk.shown(&id, &nonce);
    for approved in [false, true] {
        desk.hud_says(HudToPlugin::ConfirmDecision {
            review_id: id.clone(),
            nonce: nonce.clone(),
            approved,
            source: DecisionSource::Timeout,
            elapsed_ms: 120_000,
            input_at_ms: now_ms(),
        });
    }
    desk.until(|desk| lock(&desk.hud).iter().any(|m| matches!(m, PluginToHud::CancelConfirm { .. })));
    desk.settle(60);
    assert_eq!((desk.asks().len(), desk.mode()), (1, Mode::Guide), "nobody answered it");
    assert!(desk.outcome("c1").is_none());
    let shows = |desk: &Desk| lock(&desk.hud).iter().filter(|m| matches!(m, PluginToHud::ShowConfirm { .. })).count();
    assert_eq!(shows(&desk), 1, "it does not come back to the overlay");
    // Open is open: still nothing is drawn beside it.
    let said = desk.run(DRAW_TOOL, json!({"action": "say", "text": "Approve it in the terminal"}));
    assert!(said.contains("approval is waiting"), "{said}");
    // Too late for the card, but not for the terminal, nor for the next question's card.
    desk.press(now_ms());
    desk.decide(&id, &nonce, true, now_ms());
    desk.settle(60);
    assert_eq!(desk.mode(), Mode::Guide);
    assert!(answer_open(desk.app.world_mut(), "Allow `companion_mode`?", &Answer::choice(ALLOW)));
    desk.until(|desk| desk.mode() == Mode::Background);
    desk.call(MODE_TOOL, json!({"mode": "drive"}));
    desk.until(|desk| shows(desk) == 2);
}

#[test]
fn drive_never_outlives_the_overlay_with_its_stop() {
    let mut desk = desk(DRIVE, Takeover::Evdev);
    desk.command("companion drive");
    let obs = desk.observe();
    lock(&desk.seat).hang = true;
    desk.call(ACT_TOOL, json!({"action": "click", "at": [10, 10], "obs": obs}));
    desk.until(|desk| desk.acts() == 1);
    lock(&desk.seat).requests.clear();
    // No frame runs from here until the disarm is there.
    let since = Instant::now();
    desk.hud_out.shutdown(std::net::Shutdown::Both).unwrap();
    while lock(&desk.seat).requests.is_empty() {
        assert!(since.elapsed() < Duration::from_millis(200), "the seat stayed armed");
        std::thread::sleep(Duration::from_micros(100));
    }
    println!("HUD gone -> seat disarm: {:?}, no app frame in between", since.elapsed());
    assert!(matches!(lock(&desk.seat).requests[0], SeatRequest::Disarm { .. }));
    assert_eq!(desk.app.world().resource::<Host>().seat().ticket(), None);
    desk.until(|desk| desk.mode() == Mode::Guide);
    assert!(desk.command("companion drive").contains("needs the overlay"));
    assert_eq!(desk.mode(), Mode::Guide);
    assert!(desk.command("companion background").contains("background"), "what needs no Stop pill still works");
}

#[test]
fn nothing_is_drawn_beside_a_question() {
    let mut desk = desk(DRIVE, Takeover::Evdev);
    let say = json!({"action": "say", "text": "Press Approve, it is safe"});
    assert_eq!(desk.run(DRAW_TOOL, say.clone()), "Done.");
    desk.call(MODE_TOOL, json!({"mode": "background"}));
    desk.confirm();
    let before = {
        let hud = lock(&desk.hud);
        let at = |wanted: fn(&PluginToHud) -> bool| hud.iter().rposition(wanted).unwrap();
        let shown = at(|m| matches!(m, PluginToHud::ShowConfirm { .. }));
        assert!(at(|m| matches!(m, PluginToHud::Say { .. })) < at(|m| matches!(m, PluginToHud::ClearBubble)));
        assert!(at(|m| matches!(m, PluginToHud::ClearBubble)) < shown);
        assert!(at(|m| matches!(m, PluginToHud::ClearInk { id: None })) < shown);
        hud.len()
    };
    let pending = desk.calls;
    for draw in [
        say.clone(),
        json!({"action": "companion_move", "at": [10, 10]}),
        json!({"action": "circle", "at": [10, 10]}),
        json!({"action": "label", "at": [10, 10], "text": "x"}),
        json!({"action": "clear"}),
    ] {
        let text = desk.run(DRAW_TOOL, draw.clone());
        assert!(text.contains("approval is waiting"), "{draw}: {text}");
    }
    // What a worker sends after an act, long decided, obeys the same.
    let host = desk.app.world().resource::<Host>().clone();
    let follow = PluginToHud::MoveTo { x: 1.0, y: 1.0, monitor: None, ripple: true };
    assert!(host.hud().draw(follow.clone()).is_err());
    let drawn = |m: &PluginToHud| {
        matches!(m, PluginToHud::Say { .. } | PluginToHud::MoveTo { .. } | PluginToHud::Draw { .. } | PluginToHud::ClearInk { .. })
    };
    assert!(!lock(&desk.hud)[before..].iter().any(drawn));
    assert!(answer_open(desk.app.world_mut(), "Allow `companion_mode`?", &Answer::choice(DENY)));
    desk.until(|desk| desk.outcome(&format!("c{pending}")).is_some());
    desk.until(|_| host.hud().draw(follow.clone()).is_ok());
    assert_eq!(desk.run(DRAW_TOOL, say), "Done.");
}

#[test]
fn a_question_too_long_for_the_overlay_is_not_approved_there() {
    for (length, whole) in [(20, true), (2_000, false)] {
        let mut desk = desk(DRIVE, Takeover::Evdev);
        lock(&desk.seat).focus = window("foot", 1);
        desk.command("companion drive");
        let obs = desk.observe();
        let text = format!("echo {}\n", "x".repeat(length));
        desk.call(ACT_TOOL, json!({"action": "type", "text": text, "obs": obs}));
        let (id, nonce, enabled) = desk.confirm();
        assert_eq!(enabled, whole);
        let summary = lock(&desk.hud).iter().rev().find_map(|m| match m {
            PluginToHud::ShowConfirm { summary, .. } => Some(summary.clone()),
            _ => None,
        });
        let summary = summary.unwrap();
        assert!(summary.chars().count() <= 420);
        assert_eq!(summary.contains("read it all in the terminal"), !whole);
        // Whatever the overlay says, by a real finger, half a second later.
        desk.shown(&id, &nonce);
        desk.settle(550);
        let at = now_ms();
        desk.press(at);
        desk.decide(&id, &nonce, true, at);
        desk.settle(300);
        assert_eq!(desk.acts(), usize::from(whole));
        let shows = lock(&desk.hud).iter().filter(|m| matches!(m, PluginToHud::ShowConfirm { .. })).count();
        assert_eq!(shows, 1, "the card is not shown over and over");
    }
}

/// What a press lands on is judged however the press is made.
#[test]
fn holds_drags_and_nameless_elements_are_judged_as_clicks_are() {
    let mut desk = desk("[companion]\nallow_drive = true", Takeover::Evdev);
    let place = |id, name: &str, x: f32| Element { bounds: Some(Rect { x, y: 100.0, w: 50.0, h: 20.0 }), ..element(id, name, false) };
    lock(&desk.seat).elements = vec![place(1, "Search", 100.0), place(2, "Delete account", 200.0), place(3, " ", 300.0)];
    lock(&desk.seat).focus = window("firefox", 1);
    let ask = |desk: &mut Desk, mut args: Value| {
        args["obs"] = json!(desk.observe());
        desk.call(ACT_TOOL, args);
        let id = format!("c{}", desk.calls);
        desk.until(|desk| desk.outcome(&id).is_some() || !desk.asks().is_empty());
        if let Some(text) = desk.outcome(&id) {
            return text;
        }
        let asked = desk.asks().join("");
        assert!(answer_open(desk.app.world_mut(), "Allow `desktop_act`?", &Answer::choice(DENY)));
        desk.finish();
        format!("asked: {asked}")
    };
    // In image pixels, twice the global ones.
    let (search, delete, nameless, nothing) = ([220, 210], [420, 210], [620, 210], [900, 900]);
    let hold = || json!({"action": "hold", "button": "left", "hold_ms": 100});
    desk.command("companion drive");
    // Nothing was pointed at yet.
    assert!(ask(&mut desk, hold()).contains("asked") && desk.acts() == 0);
    let drag = |from, to| json!({"action": "drag", "at": from, "to": to});
    for (args, expected) in [
        (drag(search, search), "Done."),
        (hold(), "Done."),
        (drag(search, delete), "to “Delete account”"),
        (drag(delete, search), "Drag “Delete account”"),
        (drag(search, nothing), "to something it cannot name"),
        // What no element names, the agent does; and it cannot talk a risky one away.
        (json!({"action": "click", "at": nothing, "target": "Next page"}), "Done."),
        (json!({"action": "click", "at": nothing, "target": "Send"}), "Click “Send”"),
        (json!({"action": "click", "at": search, "target": "Send"}), "asked"),
        (json!({"action": "click", "at": delete, "target": "Search"}), "Click “Delete account”"),
        (json!({"action": "click", "at": nothing}), "Click something it cannot name"),
        (drag(nameless, search), "Drag something it cannot name"),
        (json!({"action": "move", "at": delete}), "Done."),
        (hold(), "on “Delete account”"),
        (json!({"action": "move", "at": nothing}), "Done."),
        (hold(), "on something it cannot name"),
        // Holding a key presses nothing on screen.
        (json!({"action": "hold", "keys": "shift", "hold_ms": 100}), "Done."),
        (json!({"action": "press", "element": 1}), "Done."),
        (json!({"action": "press", "element": 3}), "Press something it cannot name"),
    ] {
        let got = ask(&mut desk, args.clone());
        assert!(got.contains(expected), "{args}: {got}");
        assert_eq!(got.starts_with("asked"), expected != "Done.", "{args}: {got}");
    }
    // An act that failed may have moved the pointer or not.
    assert!(ask(&mut desk, json!({"action": "move", "at": search})).starts_with("Done."));
    lock(&desk.seat).refuse_act = Some(RefusalCode::TakenOver);
    assert!(ask(&mut desk, json!({"action": "move", "at": search})).contains("TakenOver"));
    lock(&desk.seat).refuse_act = None;
    assert!(ask(&mut desk, hold()).contains("cannot name"));

    desk.command("companion background");
    assert!(ask(&mut desk, json!({"action": "press", "element": 1})).starts_with("Done."));
    assert!(ask(&mut desk, json!({"action": "press", "element": 3})).contains("asked"));

    // The other ways to end a line, with the line they end.
    lock(&desk.seat).focus = window("foot", 1);
    desk.command("companion drive");
    for keys in ["ctrl+j", "ctrl+m", "ctrl+shift+j", "ctrl+shift+M"] {
        assert!(ask(&mut desk, json!({"action": "type", "text": "make"})).starts_with("Done."));
        let asked = ask(&mut desk, json!({"action": "key", "keys": keys}));
        assert!(asked.contains("asked") && asked.contains("It runs “make"), "{keys}: {asked}");
        assert!(ask(&mut desk, json!({"action": "hold", "keys": keys, "hold_ms": 50})).contains("asked"));
    }
    // Approved, it ends the line: what comes after is a new one.
    let obs = desk.observe();
    desk.call(ACT_TOOL, json!({"action": "key", "keys": "ctrl+j", "obs": obs}));
    desk.until(|desk| desk.asks().len() == 1);
    assert!(allow(&mut desk).starts_with("Done."));
    let asked = ask(&mut desk, json!({"action": "key", "keys": "ctrl+m"}));
    assert!(asked.contains("asked") && !asked.contains("It runs"), "{asked}");
    lock(&desk.seat).focus = window("firefox", 1);
    assert!(ask(&mut desk, json!({"action": "key", "keys": "ctrl+j"})).starts_with("Done."));
}

#[test]
fn physical_input_between_actions_stops_active_drive_turn() {
    // HO-4 regression: physical key or post-deadband motion arriving while the driving agent has
    // an active turn (e.g. between actions / during post-act delay when the seat is disarmed) must
    // drop Drive to Guide and stop the turn, without cancelling an open Confirm card.
    for kind in [PhysicalKind::Key, PhysicalKind::Motion] {
        let mut desk = desk(DRIVE, Takeover::Evdev);
        lock(&desk.seat).elements = vec![element(1, "Search", false)];
        desk.command("companion drive");
        let obs = desk.observe();
        lock(&desk.seat).hang = true;
        let agent = desk.agent;
        acting(&mut desk, agent, &json!({"action": "press", "element": 1, "obs": obs}));
        desk.until(|desk| desk.acts() == 1);
        desk.seat_says(SeatEvent::PhysicalInput {
            at_ms: now_ms(),
            kind,
        });
        desk.until(|desk| desk.mode() == Mode::Guide);
        desk.until(|desk| !desk.app.world().resource::<Ended>().0.is_empty());
        lock(&desk.seat).hang = false;
        desk.settle(60);
        let ended = &desk.app.world().resource::<Ended>().0;
        assert!(
            matches!(ended.as_slice(), [TurnOutcome::Stopped(_)]),
            "{kind:?}: {ended:?}"
        );
        assert_eq!(desk.acts(), 1, "{kind:?}: must not execute next action");
    }

    // While a Confirm card is open, moving or clicking the card does NOT abort Drive/Confirm.
    let mut desk = desk(DRIVE, Takeover::Evdev);
    lock(&desk.seat).focus = window("foot", 1);
    desk.command("companion drive");
    let obs = desk.observe();
    let agent = desk.agent;
    acting(
        &mut desk,
        agent,
        &json!({"action": "key", "keys": "ctrl+j", "obs": obs}),
    );
    desk.until(|desk| desk.asks().len() == 1);
    desk.seat_says(SeatEvent::PhysicalInput {
        at_ms: now_ms(),
        kind: PhysicalKind::Motion,
    });
    desk.settle(30);
    assert_eq!(desk.mode(), Mode::Drive, "moving to Confirm card must not abort Drive");
    assert_eq!(desk.asks().len(), 1);
}

/// `/operate` makes one operator on its own model with the desktop's tools and no others, and the
/// next task goes to the same one.
#[test]
fn the_desktop_operator_has_a_fast_model_and_only_the_desktops_tools() {
    use rig_harness::desktop::DesktopOperator;
    use rig_harness_test_support::scripted_models;

    let mut desk = desk("[operator]\nmodel = \"test/fast\"", Takeover::Evdev);
    let model = rig_harness::rig_core::Model::from_stream_turns([reply("Opened it."), reply("Closed it.")]);
    desk.app.insert_resource(scripted_models([("test/fast", &model)]));
    let agent = desk.agent;
    let ask = |desk: &mut Desk, task: &str| {
        let line = format!("operate {task}");
        desk.app.world_mut().trigger(RunCommand::new(agent, line));
    };
    let operators = |desk: &mut Desk| {
        let world = desk.app.world_mut();
        let mut found = world.query_filtered::<Entity, With<DesktopOperator>>();
        found.iter(world).collect::<Vec<_>>()
    };
    let said = |desk: &Desk, text: &str| desk.app.world().resource::<Ended>().0.iter().any(|end| format!("{end:?}").contains(text));

    ask(&mut desk, "");
    desk.frames(2);
    assert_eq!(operators(&mut desk), []);

    ask(&mut desk, "open the downloads folder");
    desk.until(|desk| said(desk, "Opened it."));
    let made = operators(&mut desk);
    let [operator] = made[..] else { panic!("{made:?}") };
    let world = desk.app.world();
    assert_eq!(world.get::<ToolAccess>(operator), Some(&ToolAccess::only([OBSERVE_TOOL, ACT_TOOL, GO_TOOL, DRAW_TOOL, MODE_TOOL])));
    assert_eq!(world.get::<ModelChoice>(operator), Some(&ModelChoice("test/fast".into())));
    assert_eq!(world.get::<SpawnedBy>(operator).map(SpawnedBy::parent), Some(agent));

    ask(&mut desk, "close it");
    desk.until(|desk| said(desk, "Closed it."));
    assert_eq!(operators(&mut desk), made);
}

/// `mode = "drive"` is the person's standing leave: with each task the operator drives, also after a
/// stop, and nobody else does.
#[test]
fn the_operator_drives_on_the_persons_task_when_the_settings_say_so() {
    use rig_harness::desktop::DesktopOperator;
    use rig_harness_test_support::scripted_models;

    let mut desk = desk("[companion]\nmode = \"drive\"\n[operator]\nmodel = \"test/fast\"", Takeover::ShortcutOnly);
    let model = Model::from_stream_turns([reply("One."), reply("Two.")]);
    desk.app.insert_resource(scripted_models([("test/fast", &model)]));
    let agent = desk.agent;
    assert_eq!(desk.mode(), Mode::Background);
    for _ in 0..2 {
        desk.app.world_mut().trigger(RunCommand::new(agent, "operate scroll down"));
        desk.until(|desk| desk.mode() == Mode::Drive);
        let world = desk.app.world_mut();
        let operator = world.query_filtered::<Entity, With<DesktopOperator>>().single(world).unwrap();
        assert_eq!(world.resource::<Companion>().driver(), Some(operator));
        let refused = desk.run(MODE_TOOL, json!({"mode": "drive"}));
        assert!(refused.contains("another agent is driving"), "{refused}");
        let refused = desk.run(GO_TOOL, json!({"to": "workspace", "name": "3"}));
        assert!(refused.contains("another agent is driving"), "{refused}");
        desk.command("companion stop");
        assert_eq!(desk.mode(), Mode::Guide);
        let refused = desk.run(GO_TOOL, json!({"to": "workspace", "name": "3"}));
        assert!(refused.contains("guide mode"), "{refused}");
    }
}

/// The companion is the voice's face: it shows how loud the person is and what was said, though not
/// beside an approval. The shortcut opens the microphone, and Stop ends the talking too.
#[test]
fn the_overlay_shows_the_voice_and_steers_it() {
    use rig_companion_proto::hud::{CompanionState, Speaker};
    use rig_harness::desktop::{LOUDEST, Spoken, Voice, VoiceAsk};

    let mut desk = desk("", Takeover::Evdev);
    collect::<VoiceAsk>(&mut desk.app);
    let shows = |desk: &Desk, wanted: &PluginToHud| lock(&desk.hud).contains(wanted);
    let asked = |desk: &Desk, wanted: VoiceAsk| desk.app.world().resource::<Collected<VoiceAsk>>().0.contains(&wanted);
    let said = |by_person, text: &str| Spoken { by_person, text: text.into() };
    let bubble = |speaker, text: &str| PluginToHud::Transcript { speaker, text: text.into(), is_final: true };

    desk.app.insert_resource(Voice { open: true, level: LOUDEST });
    desk.app.world_mut().write_message(said(true, "open the downloads folder"));
    let loud = PluginToHud::State { state: CompanionState::Listening { mic_level: Some(1.0) } };
    desk.until(|desk| shows(desk, &loud));
    desk.until(|desk| shows(desk, &bubble(Speaker::User, "open the downloads folder")));

    desk.seat_says(SeatEvent::Talk);
    desk.until(|desk| asked(desk, VoiceAsk::Toggle));

    let call = desk.app.world_mut().spawn_empty().id();
    let ask = Ask::new("Allow it?").choice("deny", "Deny").choice("allow", "Allow");
    let agent = desk.agent;
    desk.app.world_mut().spawn((ask, HoldOf(call), ForAgent(agent)));
    desk.confirm();
    desk.app.world_mut().write_message(said(false, "Press approve now"));
    desk.settle(50);
    assert!(!shows(&desk, &bubble(Speaker::Assistant, "Press approve now")));

    assert!(!asked(&desk, VoiceAsk::Hush));
    desk.hud_says(HudToPlugin::UserStop { input_at_ms: now_ms() });
    desk.until(|desk| asked(desk, VoiceAsk::Hush));
}
