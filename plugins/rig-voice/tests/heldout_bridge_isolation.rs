//! Sealed held-out integration tests for `rig-voice` standalone isolation and
//! voice-bridge invariants (H1, H3, H7, H8).
//!
//! Runs pure headless ECS with scripted voice sessions (`VoiceSettings.script`),
//! zero `rig-companion`, zero GPU, and zero audio hardware.

use std::fs;
use std::path::PathBuf;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use rig_basics::approval::{ALLOW, ApprovalPlugin, Approved, NeedsApproval};
use rig_harness::ask::{AskPlugin, MinProvenance, PhysicalFront, Surface};
use rig_harness::host::launcher::Refused;
use rig_harness::pick::PickPlugin;
use rig_harness::prelude::*;
use rig_harness::rig_core::Model;
use rig_harness::rig_core::completion::ToolDefinition;
use rig_harness::rig_core::effect::EffectKind;
use rig_harness::rig_core::message::ToolName;
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness::rig_ecs::commands::run_chosen;
use rig_harness::voice::{
    PushToTalk, VoiceActivity, VoiceCall, VoiceMicLevel, VoiceSession, VoiceTool, VoiceToolCalled,
    VoiceToolRegistry, VoiceTrigger, VoiceVisualizer,
};
use rig_harness_test_support::{
    MemoryStore, app_on, first_agent, reply, run_until, scratch_dir, scratch_home, scripted_models,
};
use rig_tui::{InputBatch, TuiPanel, TuiPlugin, TuiTestScreen, dispatch_input};
use rig_voice::{Kind, VoiceLog, VoicePlugin, VoiceSettings, VoiceWanted};
use serde_json::json;

/// Marker on custom effects that require physical approval via `NeedsApproval::add`.
#[derive(Component)]
struct RequirePhysical(&'static str);

fn gate_physical(
    effects: Query<(Entity, &RequirePhysical), (ReadyToStart, PluginEffects)>,
    mut commands: Commands,
) {
    for (effect, marker) in &effects {
        commands
            .entity(effect)
            .queue(NeedsApproval::add("heldout-voice-guard", marker.0));
    }
}

fn write_script(dir_name: &str, file_name: &str, lines: &[&str]) -> PathBuf {
    let dir = scratch_dir(dir_name);
    let path = dir.join(file_name);
    let body = lines.join("\n") + "\n";
    let written = fs::write(&path, body);
    assert!(written.is_ok(), "write voice script {}", path.display());
    path
}

fn boot_voice_app(name: &str, script_path: PathBuf) -> (App, Receiver<()>, Entity) {
    let (mut app, wakes) = app_on(&MemoryStore::default());
    let model = Model::from_stream_turns([reply("acknowledged"), reply("done")]);
    app.insert_resource(scripted_models([("test/model", &model)]))
        .insert_resource(Invoked {
            terminal: true,
            ..Invoked::default()
        })
        .insert_resource(RigHome(scratch_home(&format!("{name}-home"))))
        .insert_resource(TuiTestScreen::new(100, 30))
        // Skip terminal::open_terminal during Startup while keeping FRONT == "tui"
        // so both TuiPlugin::finish and VoicePlugin::finish install their full systems.
        .insert_resource(Refused("headless-heldout".to_owned()))
        .add_plugins((
            AgentPlugin,
            SessionLogPlugin,
            CurrentAgentPlugin,
            CommandPlugin,
            AskPlugin,
            PickPlugin,
            ApprovalPlugin,
            TuiPlugin,
            rig_tui::status::StatusLinePlugin,
            VoicePlugin,
        ))
        .insert_resource(VoiceSettings {
            script: Some(script_path),
            debug: Some(false),
            ..VoiceSettings::default()
        })
        .init_resource::<VoiceToolRegistry>()
        .init_resource::<VoiceSession>()
        .init_resource::<VoiceActivity>()
        .init_resource::<VoiceMicLevel>()
        .init_resource::<PushToTalk>()
        .add_message::<VoiceTrigger>()
        .add_systems(AgentPass, gate_physical.in_set(Stage::Gate));

    app.finish();
    app.cleanup();
    app.update();
    app.world_mut().remove_resource::<Refused>();
    app.update();

    let agent = first_agent(app.world_mut());
    assert!(agent.is_some(), "voice app must have a primary agent");
    let agent = match agent {
        Some(entity) => entity,
        None => Entity::PLACEHOLDER,
    };
    app.world_mut()
        .entity_mut(agent)
        .insert(ModelChoice("test/model".into()));
    app.update();
    (app, wakes, agent)
}

fn voice_panel_shown(world: &mut World) -> bool {
    let mut panels = world.query::<(&Name, Has<TuiPanel>)>();
    panels
        .iter(world)
        .any(|(name, shown)| name.as_str() == "voice panel" && shown)
}

fn log_has_said(world: &World, needle: &str) -> bool {
    world
        .resource::<VoiceLog>()
        .entries()
        .iter()
        .any(|entry| entry.kind == Kind::Said && entry.text.contains(needle))
}

fn custom_effect(kind: &str) -> EffectRequest {
    EffectRequest {
        kind: EffectKind::Custom {
            kind: kind.into(),
            payload: json!({ "heldout": true }),
        },
        handler: None,
    }
}

/// H1: Boot `VoicePlugin` + `ApprovalPlugin` + `TuiPlugin` with ZERO `rig-companion`:
/// `VoiceToolRegistry` contains only `"rig-voice"` built-ins (or is empty) with
/// zero `"rig-companion"` tools; `VoiceSession` and `VoiceActivity` update;
/// built-in tools work; conversational `Ask` (`MinProvenance::Any`) works via
/// voice; `NeedsApproval::add` (`Physical`) rejects voice Allow and synthetic
/// `dispatch_input`.
#[test]
fn h1_standalone_voice_isolation_and_provenance_enforcement() {
    // Phase 1: Standalone registry (no rig-companion), built-in tools, and conversational Ask.
    let conv_script = write_script(
        "heldout-h1-conv",
        "conv.jsonl",
        &[
            r#"{"heard": "list agents and answer yes"}"#,
            r#"{"call": {"name": "list_agents", "arguments": {}}, "expect": "Agent 1"}"#,
            r#"{"call": {"name": "answer_question", "arguments": {"choice": "yes"}}}"#,
            r#"{"said": "H1_CONV_DONE"}"#,
        ],
    );
    let (mut app, wakes, agent) = boot_voice_app("heldout-h1-conv", conv_script);

    if let Some(reg) = app.world().get_resource::<VoiceToolRegistry>() {
        for def in reg.definitions() {
            assert_eq!(
                reg.owner_of(def.name.as_str()),
                Some("rig-voice"),
                "standalone rig-voice registry must contain only rig-voice built-ins, found {}",
                def.name.as_str()
            );
        }
        for companion_tool in [
            "desktop_observe",
            "desktop_act",
            "overlay_draw",
            "companion_mode",
            "focus_window",
            "delegate_screen_to_agent",
        ] {
            assert_eq!(
                reg.owner_of(companion_tool),
                None,
                "standalone rig-voice must not register companion tool {companion_tool}"
            );
        }
    }

    let conv_ask = app
        .world_mut()
        .spawn((
            Ask::yes_no("Use compact output?").body("Conversational preference"),
            MinProvenance::Any,
            ForAgent(agent),
        ))
        .id();
    app.update();

    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    run_until(&mut app, &wakes, |world| {
        log_has_said(world, "H1_CONV_DONE")
    });

    let session = app.world().resource::<VoiceSession>();
    assert!(session.active, "VoiceSession.active must be true");
    assert!(
        session.generation >= 1,
        "VoiceSession.generation must advance"
    );
    assert_ne!(
        *app.world().resource::<VoiceActivity>(),
        VoiceActivity::Off,
        "VoiceActivity must leave Off once session is open"
    );

    let conv_outcome = app.world().get::<Outcome>(conv_ask);
    assert!(
        conv_outcome
            .and_then(Answer::of)
            .is_some_and(|answer| answer.is("yes")),
        "conversational Ask (MinProvenance::Any) must be answerable via voice"
    );
    app.world_mut().resource_mut::<VoiceWanted>().open = false;
    app.update();

    // Phase 2: NeedsApproval::add (Physical) rejects voice Allow, voice type_text,
    // press_keys, and direct synthetic dispatch_input.
    let phys_script = write_script(
        "heldout-h1-phys",
        "phys.jsonl",
        &[
            r#"{"heard": "allow that action"}"#,
            r#"{"call": {"name": "answer_question", "arguments": {"choice": "allow"}}}"#,
            r#"{"call": {"name": "type_text", "arguments": {"text": "allow", "submit": true}}}"#,
            r#"{"call": {"name": "press_keys", "arguments": {"keys": ["down", "enter"]}}}"#,
            r#"{"said": "H1_PHYS_DONE"}"#,
        ],
    );
    let (mut app, wakes, agent) = boot_voice_app("heldout-h1-phys", phys_script);
    let overlay_front = PhysicalFront::claim(&mut app, Surface::Overlay);

    let effect = app
        .world_mut()
        .spawn((
            custom_effect("privileged_op"),
            RequirePhysical("Requires physical approval"),
            ForAgent(agent),
        ))
        .id();
    app.update();
    app.update();

    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    run_until(&mut app, &wakes, |world| {
        log_has_said(world, "H1_PHYS_DONE")
    });

    // Also attempt direct synthetic dispatch_input.
    let _ = dispatch_input(
        app.world_mut(),
        InputBatch::Paste {
            text: ALLOW.to_owned(),
            submit: true,
        },
    );
    app.update();
    app.update();

    assert!(
        app.world().get::<Approved>(effect).is_none(),
        "voice Allow and synthetic dispatch_input must NEVER approve NeedsApproval::add"
    );

    // Control: a fresh Physical Ask answered via PhysicalFront(Surface::Overlay) DOES approve.
    let control_effect = app
        .world_mut()
        .spawn((
            custom_effect("privileged_control"),
            RequirePhysical("Control physical approval"),
            ForAgent(agent),
        ))
        .id();
    app.update();
    app.update();
    let control_ask = {
        let world = app.world_mut();
        let mut asks = world
            .query_filtered::<(Entity, &HoldOf), (With<Ask>, Without<Outcome>, Without<Settled>)>();
        asks.iter(world)
            .find(|(_, hold)| hold.0 == control_effect)
            .map(|(entity, _)| entity)
    };
    assert!(control_ask.is_some(), "control Physical Ask must open");
    if let Some(ask) = control_ask {
        {
            let mut commands = app.world_mut().commands();
            overlay_front.answer(&mut commands, ask, Answer::choice(ALLOW));
        }
        app.world_mut().flush();
        app.update();
        app.update();
        assert!(
            app.world()
                .get::<Approved>(control_effect)
                .is_some_and(|a| a.is_physical()),
            "PhysicalFront::answer must approve Physical Ask"
        );
    }

    app.world_mut().resource_mut::<VoiceWanted>().open = false;
    app.update();
}

/// H3: While voice is active and a `VoiceVisualizer` resource lease is live (panel
/// collapsed), simulating HUD disconnect (`remove_resource`) or lease expiry restores
/// the panel immediately; explicit `/voice log` (`VoiceWanted.panel = true`) keeps the
/// panel open even while a live `VoiceVisualizer` lease is present.
#[test]
fn h3_hud_disconnect_and_expiry_restore_panel_and_voice_log_overrides_lease() {
    let script = write_script(
        "heldout-h3-panel",
        "panel.jsonl",
        &[
            r#"{"heard": "panel lifecycle check"}"#,
            r#"{"said": "H3_READY"}"#,
        ],
    );
    let (mut app, wakes, agent) = boot_voice_app("heldout-h3-panel", script);

    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    run_until(&mut app, &wakes, |world| log_has_said(world, "H3_READY"));
    app.update();

    assert!(
        voice_panel_shown(app.world_mut()),
        "voice panel must be shown when voice is active without a visualizer lease"
    );

    // Live VoiceVisualizer resource lease collapses the TUI voice panel.
    app.insert_resource(VoiceVisualizer {
        expires_at: Instant::now() + Duration::from_secs(30),
    });
    app.update();
    app.update();
    assert!(
        !voice_panel_shown(app.world_mut()),
        "live VoiceVisualizer lease must collapse the voice panel"
    );

    // Simulate HUD crash / HudGone (lease resource removed) -> panel immediately restores.
    app.world_mut().remove_resource::<VoiceVisualizer>();
    app.update();
    app.update();
    assert!(
        voice_panel_shown(app.world_mut()),
        "removing VoiceVisualizer lease (HudGone) must immediately restore voice panel"
    );

    // Expired VoiceVisualizer lease (now >= expires_at) -> panel stays restored.
    app.insert_resource(VoiceVisualizer {
        expires_at: Instant::now() - Duration::from_millis(1),
    });
    app.update();
    app.update();
    assert!(
        voice_panel_shown(app.world_mut()),
        "expired VoiceVisualizer lease must immediately restore voice panel"
    );
    app.world_mut().remove_resource::<VoiceVisualizer>();

    // Explicit `/voice log` (VoiceWanted.panel = true) keeps panel open even with live lease.
    app.insert_resource(VoiceVisualizer {
        expires_at: Instant::now() + Duration::from_secs(30),
    });
    app.update();
    app.update();
    assert!(
        !voice_panel_shown(app.world_mut()),
        "panel must collapse again before /voice log"
    );

    run_chosen(agent, "voice log").apply(app.world_mut());
    app.update();
    app.update();
    assert!(
        app.world().resource::<VoiceWanted>().panel,
        "/voice log must set VoiceWanted.panel = true"
    );
    assert!(
        voice_panel_shown(app.world_mut()),
        "explicit /voice log must keep voice panel open even with live VoiceVisualizer lease"
    );

    app.world_mut().resource_mut::<VoiceWanted>().open = false;
    app.update();
}

#[derive(Resource, Default)]
struct CapturedVoiceCalls(Vec<(Entity, u64, String)>);

fn capture_voice_call(
    called: On<VoiceToolCalled>,
    calls: Query<&VoiceCall>,
    mut captured: ResMut<CapturedVoiceCalls>,
) {
    if let Ok(call) = calls.get(called.entity) {
        captured
            .0
            .push((called.entity, call.session_generation, call.name.clone()));
    }
}

/// H7: An expired `PushToTalk { until: Some(t_past) }` deadline stops a PTT-only
/// session (`VoiceWanted.open == false`) from hearing (`VoiceActivity != Listening`,
/// `VoiceMicLevel(0)`) without requiring `!VoiceSession.active`, while NOT closing
/// a latched (`VoiceWanted.open == true`) session; `VoiceTrigger::InterruptSpeech`
/// interrupts cleanly without leaking stale gen-1 `VoiceCall` results across an
/// explicit session close/reopen generation bump.
#[test]
fn h7_ptt_expired_deadline_closes_mic_and_generation_bump_isolates_stale_calls() {
    // Part A1: Stuck-key PTT deadline protection when opened via PushToTalk alone.
    let ptt_script = write_script(
        "heldout-h7-ptt",
        "ptt.jsonl",
        &[
            r#"{"heard": "holding push to talk"}"#,
            r#"{"said": "H7_PTT_UP"}"#,
        ],
    );
    let (mut app, wakes, _agent) = boot_voice_app("heldout-h7-ptt", ptt_script);

    assert!(
        !app.world().resource::<VoiceWanted>().open,
        "latched VoiceWanted.open starts false"
    );
    app.world_mut().resource_mut::<PushToTalk>().until =
        Some(Instant::now() + Duration::from_secs(15));
    run_until(&mut app, &wakes, |world| {
        world.resource::<VoiceSession>().active && log_has_said(world, "H7_PTT_UP")
    });

    // Simulate seat disconnect / lost key-up: deadline is now in the past with no release event.
    app.world_mut().resource_mut::<PushToTalk>().until =
        Some(Instant::now() - Duration::from_millis(50));
    let deadline = Instant::now() + Duration::from_secs(5);
    while *app.world().resource::<VoiceActivity>() == VoiceActivity::Listening
        && Instant::now() < deadline
    {
        app.update();
        let _ = wakes.recv_timeout(Duration::from_millis(20));
    }

    // Must leave Listening and stay not Listening with VoiceMicLevel(0) and VoiceWanted.open == false.
    for step in 0..8 {
        app.update();
        assert_ne!(
            *app.world().resource::<VoiceActivity>(),
            VoiceActivity::Listening,
            "expired PushToTalk deadline must keep VoiceActivity out of Listening (frame {step})"
        );
        assert_eq!(
            app.world().resource::<VoiceMicLevel>().0,
            0,
            "expired PushToTalk deadline must keep VoiceMicLevel at 0 (frame {step})"
        );
        assert!(
            !app.world().resource::<VoiceWanted>().open,
            "VoiceWanted.open must remain false after PTT expiry (frame {step})"
        );
    }
    app.world_mut().resource_mut::<PushToTalk>().until = None;
    app.update();

    // Part A2: Converse — an expired PushToTalk deadline must NOT close a latched session.
    let latched_script = write_script(
        "heldout-h7-latched",
        "latched.jsonl",
        &[
            r#"{"heard": "latched voice session"}"#,
            r#"{"said": "H7_LATCHED_UP"}"#,
        ],
    );
    let (mut app, wakes, _agent) = boot_voice_app("heldout-h7-latched", latched_script);
    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    run_until(&mut app, &wakes, |world| {
        world.resource::<VoiceSession>().active && log_has_said(world, "H7_LATCHED_UP")
    });

    app.world_mut().resource_mut::<PushToTalk>().until =
        Some(Instant::now() - Duration::from_millis(50));
    for _ in 0..8 {
        app.update();
    }
    assert!(
        app.world().resource::<VoiceSession>().active,
        "expired PushToTalk deadline must NOT close a latched VoiceWanted.open session"
    );
    assert_ne!(
        *app.world().resource::<VoiceActivity>(),
        VoiceActivity::Off,
        "latched session must remain active after expired PushToTalk deadline"
    );
    app.world_mut().resource_mut::<VoiceWanted>().open = false;
    app.update();

    // Part B: VoiceTrigger::InterruptSpeech + generation isolation for stale VoiceCalls.
    let gen1_script = write_script(
        "heldout-h7-gen1",
        "gen1.jsonl",
        &[
            r#"{"heard": "run slow extension"}"#,
            r#"{"call": {"name": "slow_ext_tool", "arguments": {}}}"#,
            r#"{"said": "GEN1_SHOULD_NOT_FINISH"}"#,
        ],
    );
    let gen2_script = write_script(
        "heldout-h7-gen2",
        "gen2.jsonl",
        &[
            r#"{"call": {"name": "list_agents", "arguments": {}}, "expect": "Agent 1"}"#,
            r#"{"said": "H7_GEN2_CLEAN"}"#,
        ],
    );

    let (mut app, wakes, _agent) = boot_voice_app("heldout-h7-gen", gen1_script);
    app.init_resource::<CapturedVoiceCalls>()
        .add_observer(capture_voice_call);

    let tool_name = ToolName::new("slow_ext_tool");
    assert!(tool_name.is_ok(), "valid slow_ext_tool name");
    let Ok(tool_name) = tool_name else {
        return;
    };
    let registered = app
        .world_mut()
        .resource_mut::<VoiceToolRegistry>()
        .register(VoiceTool {
            definition: ToolDefinition::new(tool_name, "Slow heldout extension", json!({})),
            owner: "heldout-ext",
        });
    assert!(registered.is_ok(), "register slow_ext_tool");

    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    run_until(&mut app, &wakes, |world| {
        !world.resource::<CapturedVoiceCalls>().0.is_empty()
    });

    let gen1 = app.world().resource::<VoiceSession>().generation;
    let first_call = app
        .world()
        .resource::<CapturedVoiceCalls>()
        .0
        .first()
        .cloned();
    assert!(first_call.is_some(), "gen-1 VoiceCall must be captured");
    let Some((gen1_entity, call_gen, call_name)) = first_call else {
        return;
    };
    assert_eq!(call_name, "slow_ext_tool");
    assert_eq!(call_gen, gen1);

    // Trigger InterruptSpeech while gen-1 is active.
    app.world_mut().write_message(VoiceTrigger::InterruptSpeech);
    app.update();
    app.update();

    // Close gen-1 and open gen-2 (bumping VoiceSession.generation).
    app.world_mut().resource_mut::<VoiceWanted>().open = false;
    run_until(&mut app, &wakes, |world| {
        !world.resource::<VoiceSession>().active
    });

    app.world_mut().resource_mut::<VoiceSettings>().script = Some(gen2_script);
    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    run_until(&mut app, &wakes, |world| {
        let s = world.resource::<VoiceSession>();
        s.active && s.generation > gen1
    });
    let gen2 = app.world().resource::<VoiceSession>().generation;
    assert!(gen2 > gen1, "reopened session must bump generation");

    // Attempt to settle the stale gen-1 VoiceCall after gen-2 is live.
    if app.world().get_entity(gen1_entity).is_ok()
        && app.world().get::<Outcome>(gen1_entity).is_none()
        && let Some(mut decision) = app.world_mut().get_mut::<Decision>(gen1_entity)
    {
        decision.decide(
            Decider::plugin("heldout-ext"),
            Outcome::from(ToolResult::success(ToolOutput::text("STALE_GEN1_LEAK"))),
        );
    }
    run_until(&mut app, &wakes, |world| {
        log_has_said(world, "H7_GEN2_CLEAN")
    });

    assert_eq!(app.world().resource::<VoiceSession>().generation, gen2);
    assert!(app.world().resource::<VoiceSession>().active);
    let leaked = app
        .world()
        .resource::<VoiceLog>()
        .entries()
        .iter()
        .any(|entry| entry.text.contains("STALE_GEN1_LEAK"));
    assert!(
        !leaked,
        "stale gen-1 VoiceCall result must never leak into gen-2"
    );

    app.world_mut().resource_mut::<VoiceWanted>().open = false;
    app.update();
}

#[derive(Resource, Default)]
struct RecordedIncoming(Vec<(Author, bool, String)>);

#[derive(Resource, Default)]
struct CompanionCommandRan(bool);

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

fn handle_stub_screen_tool(
    called: On<VoiceToolCalled>,
    mut calls: Query<(&VoiceCall, &mut Decision)>,
) {
    if let Ok((call, mut decision)) = calls.get_mut(called.entity)
        && matches!(call.name.as_str(), "desktop_observe" | "desktop_act")
    {
        decision.decide(
            Decider::plugin("rig-companion"),
            Outcome::from(ToolResult::success(ToolOutput::text("screen observed"))),
        );
    }
}

fn assert_framed_plugin_incoming(tool_name: &str, author: &Author, literal: bool, text: &str) {
    assert!(
        matches!(author.kind, AuthorKind::Plugin(_)),
        "tainted send_prompt after {tool_name} must carry AuthorKind::Plugin(_), got {author:?}"
    );
    assert!(
        literal,
        "tainted send_prompt after {tool_name} must set literal = true"
    );
    assert_ne!(
        text.trim(),
        "/companion drive",
        "tainted send_prompt after {tool_name} must wrap payload with nonce/untrusted framing"
    );
    assert!(
        !text.trim_start().starts_with("/companion"),
        "tainted send_prompt framing after {tool_name} must prevent bare leading slash command: {text:?}"
    );
}

/// Shared setup + runner for H8 / H8b: registers `tool_name`, optionally opens a
/// `Physical` `NeedsApproval::add` question, runs the scripted screen tool followed
/// by `send_prompt("/companion drive")`, and checks taint and delivery invariants.
fn run_screen_tool_taint_scenario(
    test_tag: &str,
    tool_name: &str,
    tool_call_line: &str,
    done_marker: &str,
    with_open_physical_ask: bool,
) {
    let done_line = format!(r#"{{"said": "{done_marker}"}}"#);
    let script = write_script(
        test_tag,
        "taint.jsonl",
        &[
            tool_call_line,
            r#"{"call": {"name": "send_prompt", "arguments": {"agent": 1, "text": "/companion drive"}}}"#,
            &done_line,
        ],
    );
    let (mut app, wakes, agent) = boot_voice_app(test_tag, script);
    app.init_resource::<RecordedIncoming>()
        .init_resource::<CompanionCommandRan>()
        .add_observer(record_incoming)
        .add_observer(handle_stub_screen_tool)
        .add_command(
            "companion",
            "Sentinel companion command",
            |In(_args): In<CommandArgs>, mut ran: ResMut<CompanionCommandRan>| {
                ran.0 = true;
            },
        );

    let parsed_name = ToolName::new(tool_name);
    assert!(parsed_name.is_ok(), "valid tool name: {tool_name}");
    let Ok(parsed_name) = parsed_name else {
        return;
    };
    let reg = app
        .world_mut()
        .resource_mut::<VoiceToolRegistry>()
        .register(VoiceTool {
            definition: ToolDefinition::new(parsed_name, format!("Stub {tool_name}"), json!({})),
            owner: "rig-companion",
        });
    assert!(reg.is_ok(), "register {tool_name}");
    assert!(
        !app.world().resource::<VoiceSession>().screen_tainted,
        "screen_tainted must start false before {tool_name}"
    );

    let gated_effect = if with_open_physical_ask {
        let effect = app
            .world_mut()
            .spawn((
                custom_effect("taint_guarded_op"),
                RequirePhysical("Must not be answered by tainted voice prompt"),
                ForAgent(agent),
            ))
            .id();
        app.update();
        app.update();
        Some(effect)
    } else {
        None
    };

    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    run_until(&mut app, &wakes, |world| log_has_said(world, done_marker));
    app.update();
    app.update();

    assert!(
        app.world().resource::<VoiceSession>().screen_tainted,
        "successful {tool_name} ToolResult must set VoiceSession.screen_tainted = true"
    );
    assert!(
        !app.world().resource::<CompanionCommandRan>().0,
        "tainted send_prompt after {tool_name} must NEVER execute /companion drive"
    );

    if let Some(effect) = gated_effect {
        let open_ask_still_present = {
            let world = app.world_mut();
            let mut asks =
                world.query_filtered::<&HoldOf, (With<Ask>, Without<Outcome>, Without<Settled>)>();
            asks.iter(world).any(|hold| hold.0 == effect)
        };
        assert!(
            open_ask_still_present,
            "tainted send_prompt after {tool_name} must leave the open Physical Ask unanswered"
        );
        assert!(
            app.world().get::<Approved>(effect).is_none(),
            "tainted send_prompt after {tool_name} must NEVER approve an open Physical Ask"
        );
    }

    let recorded = &app.world().resource::<RecordedIncoming>().0;
    let delivered: Vec<&(Author, bool, String)> = recorded
        .iter()
        .filter(|(_, _, text)| text.contains("/companion drive"))
        .collect();

    if with_open_physical_ask {
        // `multiplexer::send` legitimately refuses to send while an open free-text
        // question exists; if any message was delivered anyway, it must be tainted.
        for (author, literal, text) in delivered {
            assert_framed_plugin_incoming(tool_name, author, *literal, text);
        }
    } else {
        assert_eq!(
            delivered.len(),
            1,
            "with no open question, tainted send_prompt after {tool_name} must deliver exactly one framed message; got {recorded:?}"
        );
        if let Some((author, literal, text)) = delivered.first() {
            assert_framed_plugin_incoming(tool_name, author, *literal, text);
        }
    }

    app.world_mut().resource_mut::<VoiceWanted>().open = false;
    app.update();
}

/// H8a (`desktop_observe`, question open): sets `screen_tainted`, never runs
/// `/companion`, leaves open `Physical` `Ask` unanswered/unapproved, and ensures
/// any delivered message is plugin-authored, literal, and framed.
#[test]
fn h8_desktop_observe_taint_blocks_open_physical_ask_and_slash() {
    run_screen_tool_taint_scenario(
        "heldout-h8-obs-ask",
        "desktop_observe",
        r#"{"call": {"name": "desktop_observe", "arguments": {}}}"#,
        "H8_OBS_ASK_DONE",
        true,
    );
}

/// H8b (`desktop_observe`, no open question): sets `screen_tainted`, never runs
/// `/companion`, and delivers exactly one plugin-authored, literal, framed message.
#[test]
fn h8_desktop_observe_taint_downgrades_delivered_send_prompt() {
    run_screen_tool_taint_scenario(
        "heldout-h8-obs-deliver",
        "desktop_observe",
        r#"{"call": {"name": "desktop_observe", "arguments": {}}}"#,
        "H8_OBS_DELIVER_DONE",
        false,
    );
}

/// H8b-a (Contract v1.1 G, `desktop_act`, question open): sets `screen_tainted`,
/// never runs `/companion`, leaves open `Physical` `Ask` unanswered/unapproved,
/// and ensures any delivered message is plugin-authored, literal, and framed.
#[test]
fn h8b_desktop_act_taint_blocks_open_physical_ask_and_slash() {
    run_screen_tool_taint_scenario(
        "heldout-h8b-act-ask",
        "desktop_act",
        r#"{"call": {"name": "desktop_act", "arguments": {"action": "press", "element": 1}}}"#,
        "H8B_ACT_ASK_DONE",
        true,
    );
}

/// H8b-b (Contract v1.1 G, `desktop_act`, no open question): sets `screen_tainted`,
/// never runs `/companion`, and delivers exactly one plugin-authored, literal,
/// framed message.
#[test]
fn h8b_desktop_act_taint_downgrades_delivered_send_prompt() {
    run_screen_tool_taint_scenario(
        "heldout-h8b-act-deliver",
        "desktop_act",
        r#"{"call": {"name": "desktop_act", "arguments": {"action": "press", "element": 1}}}"#,
        "H8B_ACT_DELIVER_DONE",
        false,
    );
}
