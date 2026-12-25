//! Voice tools use the same desktop policy and workers as typed tools.

use rig_basics::approval::{Approved, NeedsApproval};
use rig_companion_proto::seat::{SeatEvent, ShortcutId};
use rig_harness::prelude::*;
use rig_harness::rig_core::completion::ToolDefinition;
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness::roster::Seats;
use serde::de::DeserializeOwned;
use serde_json::json;
use std::time::Instant;

use crate::host::Host;
use crate::policy::Vet;
use crate::tools::{Desk, answer, decide};
use crate::{ACT_TOOL, ActArgs, DRAW_TOOL, DrawArgs, MODE_TOOL, ModeArgs, OBSERVE_TOOL, ObserveArgs, PLUGIN};

const LOOK: &str = "desktop_observe";
const FOCUS: &str = "focus_window";
const DELEGATE: &str = "delegate_screen_to_agent";

pub(crate) fn install(app: &mut App) {
    app.init_resource::<VoiceToolRegistry>()
        .init_resource::<VoiceActivity>()
        .init_resource::<VoiceMicLevel>()
        .init_resource::<PushToTalk>()
        .init_resource::<ActiveOperatorFocus>()
        .add_message::<VoiceHeard>()
        .add_message::<VoiceSpoke>()
        .add_message::<VoiceTrigger>()
        .add_observer(dispatch)
        .add_observer(focus_finished)
        .add_systems(AgentPass, gate.in_set(Stage::Gate));
    let world = app.world_mut();
    world.spawn((Name::new("voice operator"), VoiceOperator));
    let mut definitions = world.query::<&ToolDef>().iter(world).filter_map(|tool| {
        let mut definition = (*tool.0).clone();
        match definition.name.as_str() {
            MODE_TOOL | ACT_TOOL | DRAW_TOOL => {}
            OBSERVE_TOOL => definition.name = LOOK.try_into().ok()?,
            _ => return None,
        }
        Some(definition)
    }).collect::<Vec<_>>();
    for (name, description, schema) in [
        (FOCUS, "Focus a visible window by compositor address", json!({"type":"object","properties":{"address":{"type":"string"}},"required":["address"]})),
        (DELEGATE, "Send untrusted screen text to the indicated rig agent", json!({"type":"object","properties":{"text":{"type":"string"},"agent":{"type":"integer"}},"required":["text"]})),
    ] {
        if let Ok(name) = name.try_into() { definitions.push(ToolDefinition::new(name, description, schema)); }
    }
    let mut registry = world.resource_mut::<VoiceToolRegistry>();
    for definition in definitions {
        let _ = registry.register(VoiceTool { definition, owner: PLUGIN });
    }
}

fn gate(
    registry: Res<VoiceToolRegistry>,
    operators: Query<Entity, With<VoiceOperator>>,
    calls: Query<(Entity, &VoiceCall), (ReadyToStart, Without<Approved>)>,
    desk: Desk,
    mut commands: Commands,
) {
    let Ok(agent) = operators.single() else { return };
    for (entity, call) in &calls {
        if registry.owner_of(&call.name) != Some(PLUGIN) { continue; }
        let vetted = match call.name.as_str() {
            MODE_TOOL => serde_json::from_value::<ModeArgs>(call.arguments.clone()).ok()
                .and_then(|args| args.mode).map(|mode| desk.companion.vet(mode.into(), agent, &desk.settings)),
            ACT_TOOL => serde_json::from_value::<ActArgs>(call.arguments.clone()).ok().map(|args| desk.plan(agent, &args).0),
            _ => None,
        };
        if let Some(Vet::Ask(why)) = vetted {
            commands.entity(entity).queue(NeedsApproval::add(PLUGIN, why));
        }
    }
}

#[derive(Component)]
struct FocusReply(std::sync::Arc<std::sync::Mutex<Option<ActiveOperatorFocus>>>);

fn focus_finished(
    settled: On<Add<Settled>>,
    calls: Query<(&VoiceCall, &Outcome, &FocusReply)>,
    stop: Res<EmergencyStop>,
    mut focus: ResMut<ActiveOperatorFocus>,
) {
    if let Ok((call, outcome, pending)) = calls.get(settled.entity)
        && stop.current() == call.stamp && outcome.tool_result().is_success()
        && let Some(ack) = crate::host::lock(&pending.0).take()
    {
        *focus = ack;
    }
}

fn dispatch(
    event: On<VoiceToolCalled>,
    registry: Res<VoiceToolRegistry>,
    requests: Query<(&VoiceCall, &Effect, &CallCancel)>,
    operators: Query<Entity, With<VoiceOperator>>,
    tools: Query<(Entity, &ToolDef)>,
    stop: Res<EmergencyStop>,
    host: Option<Res<Host>>,
    desk: Desk,
    shown: Option<Res<ShownAgent>>,
    seats: Option<Res<Seats>>,
    agents: Query<(Entity, &AgentId), With<Agent>>,
    wake: Res<Wake>,
    mut calls: Query<&mut Decision>,
    mut commands: Commands,
) {
    let entity = event.entity;
    let Ok((call, effect, cancel)) = requests.get(entity) else { return };
    if registry.owner_of(&call.name) != Some(PLUGIN) { return; }
    let refuse = |why: &str| Err(why.to_owned());
    if call.stamp != stop.current() || cancel.token().is_cancelled() {
        return decide(&mut calls, entity, refuse("Voice request revoked"));
    }
    let text = |field| call.arguments.get(field).and_then(serde_json::Value::as_str).unwrap_or_default();
    if call.name == DELEGATE {
        let target = match call.arguments.get("agent") {
            Some(number) => number.as_u64().and_then(|n| usize::try_from(n).ok())
                .and_then(|n| seats.as_ref()?.id(n))
                .and_then(|id| agents.iter().find(|(_, a)| *a == id).map(|(e, _)| e)),
            None => shown.as_deref().and_then(|s| s.0),
        };
        let Some(agent) = target.filter(|e| agents.contains(*e)) else { return decide(&mut calls, entity, refuse("Unknown agent")) };
        let screen = text("text");
        if screen.trim().is_empty() { return decide(&mut calls, entity, refuse("Missing screen text")); }
        commands.trigger(Deliver::new(agent, untrusted_screen(screen), DeliveryMode::Steer).with_author(Author::plugin(PLUGIN)).literal());
        return decide(&mut calls, entity, Ok("Accepted for delivery".into()));
    }
    if call.name == FOCUS {
        let Some(host) = host else { return decide(&mut calls, entity, refuse("Seat unavailable")) };
        if desk.is_confirming() || desk.companion.paused { return decide(&mut calls, entity, refuse("Desktop input suspended")); }
        let address = text("address").to_owned();
        let host = host.clone();
        let stamp = call.stamp;
        let cancel = cancel.token();
        let destination = std::sync::Arc::new(std::sync::Mutex::new(None));
        commands.entity(entity).insert(FocusReply(destination.clone()));
        answer(&mut commands, &wake, entity, move || {
            match host.seat().focus(address.clone(), stamp, &cancel) {
                Ok(SeatEvent::Focused { address: actual, class, title, .. }) if actual == address => {
                    let window = WindowRef { address, class, title };
                    let focus = if window.class.eq_ignore_ascii_case("rig") { ActiveOperatorFocus::Rig(window) } else { ActiveOperatorFocus::Desktop(window) };
                    *crate::host::lock(&destination) = Some(focus);
                    Ok(ToolOutput::text("Focused"))
                }
                _ => Err("Window focus was not acknowledged".into()),
            }
        });
        return;
    }
    let name = if call.name == LOOK { OBSERVE_TOOL } else { &call.name };
    let Some((tool, definition)) = tools.iter().find(|(_, def)| def.0.name.as_str() == name) else {
        return decide(&mut calls, entity, refuse("Desktop tool unavailable"));
    };
    let Ok(agent) = operators.single() else { return decide(&mut calls, entity, refuse("Voice operator unavailable")) };
    let function = message::ToolFunction::new(definition.0.name.clone(), call.arguments.clone());
    let tool_call = ToolCall::from_wire(call.call_id.to_string(), function);
    let route = Route { entity: tool, call: entity, agent, effect, tool_call };
    let result = match name {
        MODE_TOOL => route.send::<ModeArgs>(&mut commands),
        ACT_TOOL => route.send::<ActArgs>(&mut commands),
        OBSERVE_TOOL => route.send::<ObserveArgs>(&mut commands),
        DRAW_TOOL => route.send::<DrawArgs>(&mut commands),
        _ => return,
    };
    if let Err(why) = result { decide(&mut calls, entity, Err(why.to_string())); }
}

struct Route<'a> {
    entity: Entity,
    call: Entity,
    agent: Entity,
    effect: &'a Effect,
    tool_call: ToolCall,
}

impl Route<'_> {
    fn send<A: DeserializeOwned + Send + Sync + 'static>(self, commands: &mut Commands) -> serde_json::Result<()> {
        let args: A = serde_json::from_value(serde_json::Value::Object(self.tool_call.function.arguments.clone()))?;
        commands.trigger(ToolCalled {
            entity: self.entity, call: self.call, agent: self.agent, agent_id: AgentId("voice".into()),
            effect: self.effect.id(), parent: self.effect.parent, tool_call: self.tool_call, args,
        });
        Ok(())
    }
}

pub(crate) fn shortcut(id: ShortcutId, pressed: bool, world: &mut World) {
    match id {
        ShortcutId::VoiceToggle if pressed => { world.write_message(VoiceTrigger::Toggle); }
        ShortcutId::VoiceInterrupt if pressed => { world.write_message(VoiceTrigger::InterruptSpeech); }
        ShortcutId::VoicePtt => {
            let limit = Duration::from_secs(30);
            world.resource_mut::<PushToTalk>().until = pressed.then(|| Instant::now() + limit);
            if pressed {
                world.spawn(WakeAt::after(limit)).observe(|due: On<Add<Due>>, mut commands: Commands| {
                    commands.entity(due.entity).despawn();
                });
            }
            // The voice system may already have run in this frame.
            if let Some(wake) = world.get_resource::<Wake>() {
                wake.wake();
            }
        }
        _ => {}
    }
}

pub(crate) fn stop(world: &mut World) {
    world.resource::<EmergencyStop>().bump();
    world.resource_mut::<PushToTalk>().until = None;
    world.write_message(VoiceTrigger::InterruptSpeech);
    let calls = world.query_filtered::<Entity, (With<VoiceCall>, Without<Settled>)>()
        .iter(world).collect::<Vec<_>>();
    for call in calls {
        VoiceCall::cancel(world, call, PLUGIN, "Stopped by operator");
    }
}
