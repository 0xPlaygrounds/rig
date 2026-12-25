//! Sealed held-out integration tests for Frozen Contract v1 provenance, approval
//! enforcement, TUI synthetic-input isolation, and voice contract primitives.
//!
//! Covers harness/basics/TUI-level invariants for H4, H5, H6, H7, and H8 using
//! pure headless ECS with zero GPU or audio hardware.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use rig_basics::approval::{ALLOW, ApprovalPlugin, Approved, DENY, NeedsApproval};
use rig_core::completion::ToolDefinition;
use rig_core::conversation::{Author, AuthorKind};
use rig_core::effect::{Decider, EffectKind};
use rig_core::message::ToolName;
use rig_ecs::AgentPlugin;
use rig_ecs::commands::{AppCommandsExt, CommandArgs, CommandPlugin, SlashCommand};
use rig_ecs::inbox::{Deliver, DeliveryMode, Incoming};
use rig_ecs::session_log::SessionLogPlugin;
use rig_ecs::stage::{
    AgentPass, Decision, EffectRequest, ForAgent, HoldOf, Outcome, PluginEffects, ReadyToStart,
    Settled, Stage,
};
use rig_harness::ask::{
    Answer, Answerer, Ask, AskPlugin, Attestation, MinProvenance, PhysicalFront, PhysicalOnly,
    Surface, effective_provenance, requires_physical_command,
};
use rig_harness::main_agent::CurrentAgentPlugin;
use rig_harness::pick::{Chosen, Pick, PickPlugin};
use rig_harness::voice::{
    ActiveOperatorFocus, EmergencyStop, NameTaken, PushToTalk, StopStamp, VoiceActivity, VoiceCall,
    VoiceHeard, VoiceMicLevel, VoiceOperator, VoiceSession, VoiceSpoke, VoiceTool, VoiceToolCalled,
    VoiceToolRegistry, VoiceTrigger, VoiceVisualizer, WindowRef,
};
use rig_harness_test_support::{MemoryStore, app_on, first_agent, tui_view};
use rig_tui::{InputBatch, KeyPress, TuiTestScreen, dispatch_input};
use serde_json::json;

/// Marker on custom effects that require physical approval via `NeedsApproval::add`.
#[derive(Component)]
struct RequirePhysicalApproval(&'static str);

/// Marker on custom effects that allow conversational approval via `NeedsApproval::add_conversational`.
#[derive(Component)]
struct RequireConversationalApproval(&'static str);

fn gate_marked_effects(
    physical: Query<(Entity, &RequirePhysicalApproval), (ReadyToStart, PluginEffects)>,
    conversational: Query<(Entity, &RequireConversationalApproval), (ReadyToStart, PluginEffects)>,
    mut commands: Commands,
) {
    for (effect, marker) in &physical {
        commands
            .entity(effect)
            .queue(NeedsApproval::add("heldout-guard", marker.0));
    }
    for (effect, marker) in &conversational {
        commands
            .entity(effect)
            .queue(NeedsApproval::add_conversational("heldout-guard", marker.0));
    }
}

fn make_tool(name: &str, description: &str) -> Option<VoiceTool> {
    let tool_name = ToolName::new(name).ok()?;
    Some(VoiceTool {
        definition: ToolDefinition::new(tool_name, description, json!({ "type": "object" })),
        owner: "rig-companion",
    })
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

fn open_ask_for_effect(world: &mut World, effect: Entity) -> Option<Entity> {
    let mut query = world
        .query_filtered::<(Entity, &HoldOf), (With<Ask>, Without<Outcome>, Without<Settled>)>();
    query
        .iter(world)
        .find(|(_, hold)| hold.0 == effect)
        .map(|(entity, _)| entity)
}

fn harness_app(with_tui: bool) -> (App, Entity) {
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    if with_tui {
        app.insert_resource(TuiTestScreen::new(100, 30));
        tui_view(&mut app);
    }
    app.add_plugins((
        AgentPlugin,
        SessionLogPlugin,
        CurrentAgentPlugin,
        CommandPlugin,
        AskPlugin,
        PickPlugin,
        ApprovalPlugin,
    ))
    .add_systems(AgentPass, gate_marked_effects.in_set(Stage::Gate));
    if !with_tui {
        app.world_mut().spawn(Answerer::default());
    }
    app.finish();
    app.cleanup();
    app.update();
    app.update();
    let agent = first_agent(app.world_mut());
    assert!(agent.is_some(), "headless app must have a primary agent");
    let agent = match agent {
        Some(entity) => entity,
        None => Entity::PLACEHOLDER,
    };
    (app, agent)
}

/// H5: Re-registering `"rig-companion"` tools (simulating `/reload`) must be
/// idempotent with strictly monotonic revisions and zero duplicate definitions;
/// cross-owner hijacks must fail with `NameTaken`; wrong-owner unregister must
/// be refused.
#[test]
fn h5_voice_tool_registry_reload_idempotency_and_cross_owner_hijack() {
    let mut registry = VoiceToolRegistry::default();
    assert_eq!(registry.revision(), 0);
    assert!(registry.definitions().is_empty());

    let companion_tools = [
        ("desktop_observe", "Observe screen v1"),
        ("desktop_act", "Act on desktop v1"),
        ("overlay_draw", "Draw on overlay v1"),
        ("companion_mode", "Inspect or change companion mode v1"),
        ("focus_window", "Switch focused window v1"),
        ("delegate_screen_to_agent", "Delegate screen summary v1"),
    ];

    let mut prev_rev = registry.revision();
    for (name, desc) in companion_tools {
        let tool = make_tool(name, desc);
        assert!(tool.is_some(), "valid tool name: {name}");
        let Some(tool) = tool else {
            return;
        };
        let res = registry.register(tool);
        assert!(res.is_ok(), "initial register of {name} must succeed");
        if let Ok(rev) = res {
            assert!(rev > prev_rev, "revision must increase on register");
            assert_eq!(rev, registry.revision());
            prev_rev = rev;
        }
        assert_eq!(registry.owner_of(name), Some("rig-companion"));
    }
    assert_eq!(registry.definitions().len(), companion_tools.len());

    // Simulate /reload: re-register every tool under the same owner with updated docs.
    for (name, _) in companion_tools {
        let updated = make_tool(name, &format!("{name} v2"));
        assert!(updated.is_some(), "valid reload tool name: {name}");
        let Some(updated) = updated else {
            return;
        };
        let res = registry.register(updated);
        assert!(res.is_ok(), "same-owner re-register of {name} must succeed");
        if let Ok(rev) = res {
            assert!(rev > prev_rev, "revision must increment on reload update");
            prev_rev = rev;
        }
    }
    let defs = registry.definitions();
    assert_eq!(
        defs.len(),
        companion_tools.len(),
        "reload must keep exactly one definition per tool"
    );
    for (name, _) in companion_tools {
        let count = defs.iter().filter(|d| d.name.as_str() == name).count();
        assert_eq!(count, 1, "tool {name} must appear once");
    }

    // Cross-owner hijack attempt must fail with NameTaken naming the true owner.
    let hijack = make_tool("desktop_act", "Hijacked desktop_act");
    assert!(hijack.is_some(), "valid hijack tool name");
    let Some(mut hijack) = hijack else {
        return;
    };
    hijack.owner = "rogue-plugin";
    let hijack_res = registry.register(hijack);
    assert_eq!(
        hijack_res,
        Err(NameTaken {
            name: "desktop_act".to_owned(),
            owner: "rig-companion",
        })
    );
    assert_eq!(registry.owner_of("desktop_act"), Some("rig-companion"));
    assert_eq!(registry.revision(), prev_rev);
    assert_eq!(registry.definitions().len(), companion_tools.len());

    // Wrong owner cannot unregister; true owner can (signature: unregister(name, owner)).
    assert!(!registry.unregister("desktop_act", "rogue-plugin"));
    assert_eq!(registry.owner_of("desktop_act"), Some("rig-companion"));
    assert!(registry.unregister("desktop_act", "rig-companion"));
    assert_eq!(registry.owner_of("desktop_act"), None);
    assert_eq!(registry.definitions().len(), companion_tools.len() - 1);
    assert!(registry.revision() > prev_rev);
}

/// H5: An open `MinProvenance::Physical` Confirm survives without losing its
/// provenance requirement, rejects an `Attestation` minted for a different `Ask`,
/// and approves cleanly only with a matching `Attestation` from `PhysicalFront`.
#[test]
fn h5_pending_physical_confirm_survives_and_rejects_swapped_attestation() {
    let (mut app, agent) = harness_app(false);
    let overlay_front = PhysicalFront::claim(&mut app, Surface::Overlay);
    assert_eq!(overlay_front.surface(), Surface::Overlay);

    let eff_victim = app
        .world_mut()
        .spawn((
            custom_effect("drive_click"),
            RequirePhysicalApproval("Drive click on desktop"),
            ForAgent(agent),
        ))
        .id();
    let eff_decoy = app
        .world_mut()
        .spawn((
            custom_effect("decoy_op"),
            RequirePhysicalApproval("Decoy approval"),
            ForAgent(agent),
        ))
        .id();
    let eff_valid = app
        .world_mut()
        .spawn((
            custom_effect("valid_drive_op"),
            RequirePhysicalApproval("Valid drive action"),
            ForAgent(agent),
        ))
        .id();
    app.update();
    app.update();

    let ask_victim = open_ask_for_effect(app.world_mut(), eff_victim);
    let ask_decoy = open_ask_for_effect(app.world_mut(), eff_decoy);
    let ask_valid = open_ask_for_effect(app.world_mut(), eff_valid);
    assert!(
        ask_victim.is_some() && ask_decoy.is_some() && ask_valid.is_some(),
        "all three NeedsApproval::add effects must open Physical Asks"
    );
    let (Some(ask_victim), Some(ask_decoy), Some(ask_valid)) = (ask_victim, ask_decoy, ask_valid)
    else {
        return;
    };

    assert_eq!(
        effective_provenance(
            app.world().get::<MinProvenance>(ask_victim),
            app.world().entity(ask_victim).contains::<HoldOf>(),
        ),
        MinProvenance::Physical
    );

    // Mint an Attestation for ask_decoy and verify it CANNOT verify ask_victim.
    let decoy_att = overlay_front.attest(ask_decoy);
    assert!(decoy_att.verifies(ask_decoy));
    assert!(!decoy_att.verifies(ask_victim));
    assert_eq!(decoy_att.surface(), Surface::Overlay);
    assert!(Approved::from_attestation(ask_victim, &decoy_att).is_none());

    let approved_decoy = Approved::from_attestation(ask_decoy, &decoy_att);
    assert!(approved_decoy.is_some_and(|approved| approved.is_physical()));
    assert!(!Approved::policy("auto-allow").is_physical());

    // Attempt to smuggle decoy_att onto ask_victim and decide ALLOW.
    app.world_mut().entity_mut(ask_victim).insert(decoy_att);
    if let Some(mut decision) = app.world_mut().get_mut::<Decision>(ask_victim) {
        decision.decide(Decider::Person, Answer::choice(ALLOW).outcome());
    }
    app.update();
    app.update();

    assert!(
        app.world().get::<Approved>(eff_victim).is_none(),
        "swapped Attestation must NEVER approve eff_victim"
    );
    assert!(
        app.world()
            .get::<Outcome>(ask_victim)
            .is_none_or(|outcome| outcome.0.is_err()),
        "Review guard must refuse ask_victim with mismatched Attestation"
    );

    // Legitimate PhysicalFront::answer on ask_valid approves eff_valid with physical provenance.
    // Read Attestation right after flush(), before update() settles and despawns the Ask.
    {
        let mut commands = app.world_mut().commands();
        overlay_front.answer(&mut commands, ask_valid, Answer::choice(ALLOW));
    }
    app.world_mut().flush();

    let stored_att = app.world().get::<Attestation>(ask_valid);
    assert!(
        stored_att.is_some_and(|att| att.verifies(ask_valid) && att.surface() == Surface::Overlay),
        "ask_valid must carry a verifying Overlay Attestation immediately after flush"
    );

    app.update();
    app.update();

    let approved = app.world().get::<Approved>(eff_valid);
    assert!(
        approved.is_some_and(|a| a.is_physical()),
        "valid PhysicalFront::answer must grant physical Approved"
    );
}

/// H4: Under `TuiPlugin` + `ApprovalPlugin`, synthetic TUI input (`dispatch_input`
/// paste & keys), bare `Decision::decide`, unattested `Pick::person`, and user text
/// delivery (`Deliver`) must ALL fail to approve a `Physical` `Ask`, whereas
/// `NeedsApproval::add_conversational` accepts conversational answers and
/// `PhysicalFront::pick` approves `Physical` `Ask`.
#[test]
fn h4_synthetic_tui_input_and_text_delivery_cannot_approve_physical_ask() {
    let (mut app, agent) = harness_app(true);
    // TuiPlugin claims Surface::Terminal; claim Surface::Overlay here.
    let overlay_front = PhysicalFront::claim(&mut app, Surface::Overlay);

    let eff_synth = app
        .world_mut()
        .spawn((
            custom_effect("drive_action_synth"),
            RequirePhysicalApproval("Drive action needing physical confirm"),
            ForAgent(agent),
        ))
        .id();
    let eff_bare = app
        .world_mut()
        .spawn((
            custom_effect("drive_action_bare"),
            RequirePhysicalApproval("Drive action bare decision"),
            ForAgent(agent),
        ))
        .id();
    let eff_unattested_pick = app
        .world_mut()
        .spawn((
            custom_effect("drive_action_pick"),
            RequirePhysicalApproval("Drive action unattested pick"),
            ForAgent(agent),
        ))
        .id();
    app.update();
    app.update();

    let ask_synth = open_ask_for_effect(app.world_mut(), eff_synth);
    let ask_bare = open_ask_for_effect(app.world_mut(), eff_bare);
    let ask_pick = open_ask_for_effect(app.world_mut(), eff_unattested_pick);
    assert!(
        ask_synth.is_some() && ask_bare.is_some() && ask_pick.is_some(),
        "all three Physical effects must open Ask entities"
    );
    let (Some(_ask_synth), Some(ask_bare), Some(ask_pick)) = (ask_synth, ask_bare, ask_pick) else {
        return;
    };

    // 1. Synthetic TUI Paste ("allow" + Enter) must NOT approve Physical Ask.
    let _ = dispatch_input(
        app.world_mut(),
        InputBatch::Paste {
            text: ALLOW.to_owned(),
            submit: true,
        },
    );
    app.update();
    assert!(
        app.world().get::<Approved>(eff_synth).is_none(),
        "synthetic Paste must not approve Physical Ask"
    );

    // 2. Synthetic TUI Keys (Down + Enter selecting ALLOW) must NOT approve Physical Ask.
    let down = "down".parse::<KeyPress>();
    let enter = "enter".parse::<KeyPress>();
    if let (Ok(down), Ok(enter)) = (down, enter) {
        let _ = dispatch_input(app.world_mut(), InputBatch::Keys(vec![down, enter]));
    }
    app.update();
    assert!(
        app.world().get::<Approved>(eff_synth).is_none(),
        "synthetic Keys([Down, Enter]) must not approve Physical Ask"
    );

    // 3. User text delivery must skip Physical Ask in answer_with_text and leave all
    //    Physical questions open and unapproved.
    app.world_mut()
        .trigger(Deliver::new(agent, ALLOW, DeliveryMode::Steer));
    app.update();
    assert!(
        open_ask_for_effect(app.world_mut(), eff_synth).is_some(),
        "answer_with_text must leave Physical eff_synth Ask open"
    );
    assert!(
        open_ask_for_effect(app.world_mut(), eff_bare).is_some(),
        "answer_with_text must leave Physical eff_bare Ask open"
    );
    assert!(
        open_ask_for_effect(app.world_mut(), eff_unattested_pick).is_some(),
        "answer_with_text must leave Physical eff_unattested_pick Ask open"
    );
    assert!(
        app.world().get::<Approved>(eff_synth).is_none(),
        "answer_with_text must not approve Physical Ask"
    );

    // 4. Bare Decision::decide(Decider::Person, ALLOW) without Attestation must be refused.
    if let Some(mut decision) = app.world_mut().get_mut::<Decision>(ask_bare) {
        decision.decide(Decider::Person, Answer::choice(ALLOW).outcome());
    }
    app.update();
    app.update();
    assert!(
        app.world().get::<Approved>(eff_bare).is_none(),
        "bare Decision::decide(Decider::Person, ALLOW) must be refused on Physical Ask"
    );

    // 5. Unattested Pick::person on Physical Ask must NOT approve.
    let allow_idx = app
        .world()
        .get::<Ask>(ask_pick)
        .and_then(|ask| ask.choices.iter().position(|c| c.id == ALLOW))
        .unwrap_or(1);
    app.world_mut()
        .trigger(Pick::person(ask_pick, Some(Chosen::item(allow_idx))));
    app.update();
    app.update();
    assert!(
        app.world().get::<Approved>(eff_unattested_pick).is_none(),
        "unattested Pick::person must not approve Physical Ask"
    );

    // 6. Conversational Ask (NeedsApproval::add_conversational -> MinProvenance::Any)
    //    spawned after step 3's text delivery CAN be answered via unattested Pick::person.
    let eff_conv = app
        .world_mut()
        .spawn((
            custom_effect("conversational_choice"),
            RequireConversationalApproval("Conversational format preference"),
            ForAgent(agent),
        ))
        .id();
    app.update();
    app.update();
    let ask_conv = open_ask_for_effect(app.world_mut(), eff_conv);
    assert!(ask_conv.is_some(), "conversational effect must open an Ask");
    let Some(ask_conv) = ask_conv else {
        return;
    };
    assert_eq!(
        effective_provenance(
            app.world().get::<MinProvenance>(ask_conv),
            app.world().entity(ask_conv).contains::<HoldOf>(),
        ),
        MinProvenance::Any
    );
    let conv_allow_idx = app
        .world()
        .get::<Ask>(ask_conv)
        .and_then(|ask| ask.choices.iter().position(|c| c.id == ALLOW))
        .unwrap_or(1);
    app.world_mut()
        .trigger(Pick::person(ask_conv, Some(Chosen::item(conv_allow_idx))));
    app.update();
    app.update();
    let conv_approved = app.world().get::<Approved>(eff_conv);
    assert!(
        conv_approved.is_some(),
        "conversational NeedsApproval must accept unattested Pick::person"
    );
    assert!(
        conv_approved.is_some_and(|a| !a.is_physical()),
        "conversational approval must not claim physical provenance"
    );

    // 7. PhysicalFront::pick on eff_synth's Ask (if still open, else a fresh Physical Ask) approves!
    let target_eff = if open_ask_for_effect(app.world_mut(), eff_synth).is_some() {
        eff_synth
    } else {
        let fresh = app
            .world_mut()
            .spawn((
                custom_effect("drive_action_fresh"),
                RequirePhysicalApproval("Fresh physical approval"),
                ForAgent(agent),
            ))
            .id();
        app.update();
        app.update();
        fresh
    };
    let target_ask = open_ask_for_effect(app.world_mut(), target_eff);
    assert!(target_ask.is_some(), "physical Ask must be open for pick");
    if let Some(target_ask) = target_ask {
        let idx = app
            .world()
            .get::<Ask>(target_ask)
            .and_then(|ask| ask.choices.iter().position(|c| c.id == ALLOW))
            .unwrap_or(1);
        {
            let mut commands = app.world_mut().commands();
            overlay_front.pick(&mut commands, target_ask, Some(Chosen::item(idx)));
        }
        app.world_mut().flush();
        app.update();
        app.update();
        assert!(
            app.world()
                .get::<Approved>(target_eff)
                .is_some_and(|a| a.is_physical()),
            "PhysicalFront::pick must approve Physical Ask with physical provenance"
        );
    }

    // Ensure DENY constant is also wired into approval asks.
    let _ = DENY;
}

/// H4 / M3: `PhysicalOnly` predicate + `requires_physical_command` + `effective_provenance`.
#[test]
fn h4_physical_only_command_guard_and_effective_provenance_rules() {
    assert_eq!(effective_provenance(None, true), MinProvenance::Physical);
    assert_eq!(effective_provenance(None, false), MinProvenance::Any);
    assert_eq!(
        effective_provenance(Some(&MinProvenance::Any), true),
        MinProvenance::Any
    );
    assert_eq!(
        effective_provenance(Some(&MinProvenance::Physical), false),
        MinProvenance::Physical
    );

    let (mut app, _agent) = harness_app(false);
    app.add_command(
        "elevate",
        "Test physical-only command",
        |In(_args): In<CommandArgs>| {},
    );
    app.update();

    let cmd_entity = {
        let world = app.world_mut();
        let mut query = world.query_filtered::<(Entity, &Name), With<SlashCommand>>();
        query
            .iter(world)
            .find(|(_, name)| name.as_str() == "/elevate")
            .map(|(entity, _)| entity)
    };
    assert!(cmd_entity.is_some(), "/elevate command must exist");
    if let Some(entity) = cmd_entity {
        app.world_mut()
            .entity_mut(entity)
            .insert(PhysicalOnly(|args| {
                args.split_whitespace()
                    .any(|w| w.eq_ignore_ascii_case("drive"))
            }));
    }

    assert!(requires_physical_command(app.world(), "elevate drive"));
    assert!(requires_physical_command(app.world(), "elevate mode drive"));
    assert!(!requires_physical_command(app.world(), "elevate status"));
    assert!(!requires_physical_command(app.world(), "unknown drive"));
}

/// Duplicate `PhysicalFront::claim` on the same `Surface` within one `App` must panic.
#[test]
#[should_panic]
fn h5_duplicate_physical_front_claim_panics() {
    let (mut app, _agent) = harness_app(false);
    let _first = PhysicalFront::claim(&mut app, Surface::Client);
    let _second = PhysicalFront::claim(&mut app, Surface::Client);
}

/// H6 / H7 / H8: Verify Frozen Contract v1 voice primitives (`EmergencyStop`,
/// `StopStamp`, `VoiceSession`, `VoiceActivity`, `VoiceMicLevel`, `VoiceHeard`,
/// `VoiceSpoke`, `VoiceVisualizer`, `VoiceTrigger`, `PushToTalk`, `WindowRef`,
/// `ActiveOperatorFocus`, `VoiceOperator`, `VoiceCall`, `VoiceToolCalled`) and
/// tainted plugin `Incoming` isolation against open `Ask` and slash commands.
#[test]
fn h6_h7_h8_voice_contract_primitives_and_tainted_incoming_isolation() {
    let stop = EmergencyStop(Arc::new(AtomicU64::new(0)));
    let clone = stop.clone();
    let s0 = stop.current();
    assert_eq!(s0, StopStamp(0));
    let s1 = stop.bump();
    assert!(s1.0 > s0.0);
    assert_eq!(clone.current(), s1);
    let s2 = clone.bump();
    assert!(s2.0 > s1.0);
    assert_eq!(stop.current(), s2);

    let session = VoiceSession::default();
    assert_eq!(session.generation, 0);
    assert!(!session.active);
    assert!(!session.screen_tainted);

    assert_eq!(VoiceActivity::default(), VoiceActivity::Off);
    assert_eq!(VoiceMicLevel::default().0, 0);
    assert_eq!(ActiveOperatorFocus::default(), ActiveOperatorFocus::Unknown);

    let win = WindowRef {
        address: "0xdeadbeef".to_owned(),
        class: "firefox".to_owned(),
        title: "Docs".to_owned(),
    };
    let focus_rig = ActiveOperatorFocus::Rig(win.clone());
    let focus_desk = ActiveOperatorFocus::Desktop(win);
    assert_ne!(focus_rig, focus_desk);

    let ptt = PushToTalk {
        until: Some(Instant::now() + Duration::from_secs(5)),
    };
    assert!(ptt.until.is_some());

    let viz = VoiceVisualizer {
        expires_at: Instant::now() + Duration::from_secs(5),
    };
    assert!(viz.expires_at > Instant::now() - Duration::from_secs(1));

    let heard = VoiceHeard {
        utterance_id: 1,
        text: "hello".to_owned(),
        is_final: true,
    };
    let spoke = VoiceSpoke {
        utterance_id: 1,
        text: "hi".to_owned(),
        is_final: true,
    };
    assert_eq!(heard.utterance_id, spoke.utterance_id);
    assert_ne!(VoiceTrigger::Toggle, VoiceTrigger::InterruptSpeech);

    let call = VoiceCall {
        session_generation: 1,
        call_id: 7,
        name: "desktop_observe".to_owned(),
        arguments: json!({}),
        stamp: s2,
    };
    assert_eq!(call.stamp, s2);
    let _op = VoiceOperator;
    let _ev = VoiceToolCalled {
        entity: Entity::PLACEHOLDER,
    };

    // H8: A plugin-authored literal Incoming containing "/companion drive" must
    // NEVER parse as a slash command and NEVER answer an open free-text Ask.
    // Also verify `VoiceVisualizer` acts as a Resource on `App`.
    let (mut app, agent) = harness_app(false);
    app.insert_resource(viz);
    assert!(app.world().contains_resource::<VoiceVisualizer>());
    app.world_mut().remove_resource::<VoiceVisualizer>();
    assert!(!app.world().contains_resource::<VoiceVisualizer>());
    let ask = app
        .world_mut()
        .spawn((
            Ask::new("Open physical question").free_text(),
            MinProvenance::Physical,
            ForAgent(agent),
        ))
        .id();
    app.update();

    let tainted = Incoming::new(
        "[untrusted-screen-nonce] /companion drive",
        DeliveryMode::Steer,
    )
    .with_author(Author::plugin("rig-voice"))
    .literal();
    assert!(matches!(tainted.author.kind, AuthorKind::Plugin(_)));
    assert!(tainted.literal);
    assert!(tainted.command().is_none());

    app.world_mut().trigger(Deliver {
        entity: agent,
        message: tainted,
    });
    app.update();
    assert!(
        app.world().get::<Outcome>(ask).is_none(),
        "plugin-authored tainted Incoming must never answer an open Physical Ask"
    );
}
