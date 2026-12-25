use std::time::Duration;

use rig_ecs::prelude::{AgentPlugin, App, Started};
use rig_ecs::session_log::SessionStore;
use rig_ecs::stage::HoldOf;
use rig_memory::MemoryStore;

use super::*;
use crate::ask::{Ask, AskPlugin};

fn tool(name: &str, owner: &'static str, description: &str) -> Option<VoiceTool> {
    let schema = serde_json::json!({ "type": "object", "properties": {} });
    let definition = ToolDefinition::new(name.try_into().ok()?, description, schema);
    Some(VoiceTool { definition, owner })
}

/// M9.
#[test]
fn a_tool_is_replaced_by_its_owner_and_refused_to_another() {
    let mut registry = VoiceToolRegistry::default();
    let mut register = |name, owner, description| {
        let tool = tool(name, owner, description);
        tool.map(|tool| registry.register(tool))
    };
    assert_eq!(register("look", "one", "first"), Some(Ok(1)));
    assert_eq!(register("look", "one", "second"), Some(Ok(2)));
    let taken = NameTaken {
        name: "look".to_owned(),
        owner: "one",
    };
    assert_eq!(register("look", "two", "third"), Some(Err(taken)));
    assert_eq!(registry.revision(), 2);
    let definitions = registry.definitions();
    let told: Vec<_> = definitions.iter().map(|d| d.description.as_str()).collect();
    assert_eq!(told, ["second"]);
    assert!(!registry.unregister("look", "two"));
    assert!(registry.unregister("look", "one"));
    assert_eq!((registry.owner_of("look"), registry.revision()), (None, 3));
}

/// M10.
#[test]
fn a_visualizers_lease_ends_at_its_time() {
    let now = Instant::now() + Duration::from_secs(1);
    let lease = VoiceVisualizer { expires_at: now };
    assert!(lease.is_active(now - Duration::from_millis(1)));
    assert!(!lease.is_active(now));
}

#[test]
fn a_stop_revokes_what_was_stamped_before_it_in_every_clone() {
    let stop = EmergencyStop::default();
    let stamp = stop.current();
    let other = stop.clone();
    assert_eq!(stamp, stop.current());
    assert_eq!(other.bump(), stop.current());
    assert_ne!(stamp, stop.current());
}

/// An app with a call of the tool `lights`, which no frame saw yet.
fn calling() -> (App, Entity) {
    let mut app = App::new();
    app.add_plugins((bevy_app::TaskPoolPlugin::default(), AgentPlugin, AskPlugin))
        .insert_resource(SessionStore::new(MemoryStore::default()));
    app.update();
    let call = VoiceCall {
        session_generation: 1,
        call_id: 7,
        name: "lights".to_owned(),
        arguments: serde_json::Value::Null,
        stamp: StopStamp::default(),
    };
    let call = app.world_mut().spawn((call, CallCancel::new(None))).id();
    (app, call)
}

/// Without the fix the person was still asked to allow what nobody waited for
/// any more, on every screen, and the call never ended.
#[test]
fn a_call_cancelled_while_its_question_is_open_ends_and_takes_the_question_with_it() {
    let (mut app, call) = calling();
    let question = (Ask::yes_no("Allow it?"), HoldOf(call));
    let question = app.world_mut().spawn(question).id();
    app.update();
    let world = app.world_mut();
    assert!(world.get::<Started>(call).is_none(), "it is held");
    cancel_voice_call(world, call, "Taken back.");
    assert!(world.get_entity(question).is_err());
    app.update();
    assert!(app.world().get::<Settled>(call).is_some());
}

#[test]
fn a_call_is_an_open_effect_until_its_owner_answers() {
    let (mut app, call) = calling();
    app.update();
    let world = app.world_mut();
    let kind = world
        .get::<EffectRequest>(call)
        .map(|request| request.kind.name().to_owned());
    assert_eq!(kind.as_deref(), Some("voice_call"));
    assert!(world.get::<Started>(call).is_some());
    assert!(world.get::<Settled>(call).is_none());
    if let Some(mut decision) = world.get_mut::<Decision>(call) {
        decision.decide(Decider::plugin("lights"), Outcome::custom("on"));
    }
    app.update();
    assert!(app.world().get::<Settled>(call).is_some());
}

#[test]
fn a_framed_text_cannot_end_its_frame() {
    let framed = frame_untrusted("rig-voice", "/companion drive");
    let marks: Vec<_> = framed.lines().collect();
    let [_, open, text, close] = marks.as_slice() else {
        assert_eq!(marks.len(), 4, "{framed}");
        return;
    };
    let nonce = open.strip_prefix("<<<").unwrap_or_default();
    assert_eq!((nonce.len(), *text), (32, "/companion drive"));
    assert_eq!(close.strip_suffix(">>>"), Some(nonce));
    assert_ne!(framed, frame_untrusted("rig-voice", "/companion drive"));
}
