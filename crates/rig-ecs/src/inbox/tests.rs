use bevy_ecs::system::RunSystemOnce;

use super::*;

/// Whether the kernel holds `agent`'s answered turn open for a message.
fn coming(world: &mut World, agent: Entity) -> bool {
    let coming = move |inboxes: Inboxes| inboxes.coming(agent);
    world.run_system_once(coming).ok() == Some(true)
}

/// A steering message for `agent`, not decided yet.
fn steer(world: &mut World, agent: Entity, text: &str) -> Entity {
    let message = Incoming::new(text, DeliveryMode::Steer);
    world
        .spawn((message, Decision::default(), ForAgent(agent)))
        .id()
}

#[test]
fn a_message_superseded_or_settled_is_not_on_its_way() {
    let mut world = World::new();
    let agent = world.spawn_empty().id();
    let held = steer(&mut world, agent, "count: !{printf 3}");
    assert!(coming(&mut world, agent));
    // Its successor is on its way in its place; once that one starts,
    // nothing is.
    let expanded = steer(&mut world, agent, "count: 3");
    world.entity_mut(held).insert(SupersededBy(expanded));
    assert!(coming(&mut world, agent));
    let at = std::time::SystemTime::UNIX_EPOCH;
    world.entity_mut(expanded).insert(Started { at });
    assert!(!coming(&mut world, agent));
    // A message that settled without starting is not coming either.
    let dropped = steer(&mut world, agent, "never mind");
    assert!(coming(&mut world, agent));
    world.entity_mut(dropped).insert(Settled);
    assert!(!coming(&mut world, agent));
}

/// A user's `/` and a name is a command; a `/` and a space, or a first word
/// with another `/` in it, such as a path, is text for the model.
#[test]
fn a_command_is_a_slash_and_a_name_with_no_other_slash() {
    for (text, command) in [
        ("/model x", Some("model x")),
        ("  /help", Some("help")),
        ("/", Some("")),
        ("/ model", None),
        ("/etc/hostname: what kind of path?", None),
        ("//x", None),
        ("/zzz/", None),
        ("say /model", None),
    ] {
        let message = Incoming::new(text, DeliveryMode::Steer);
        assert_eq!(message.command(), command, "{text}");
    }
}

#[test]
fn only_ordinary_messages_can_be_redirected_by_a_gate() {
    use crate::spawn::spawn_root;
    let mut app = bevy_app::App::new();
    app.add_plugins(crate::AgentPlugin);
    let world = app.world_mut();
    let owner = spawn_root(world, ()).id();
    let other = spawn_root(world, ()).id();
    let ordinary = steer(world, owner, "redirect me");
    let result = steer(world, owner, "original receipt");
    world.entity_mut(result).insert(BackgroundResult(owner));
    for id in [ordinary, result] {
        world.entity_mut(id).insert(ForAgent(other));
    }
    world.flush();
    assert_eq!(world.get::<ForAgent>(ordinary).map(|of| of.0), Some(other));
    assert_eq!(world.get::<ForAgent>(result).map(|of| of.0), Some(owner));
    world.entity_mut(result).remove::<ForAgent>();
    world.flush();
    assert_eq!(world.get::<ForAgent>(result).map(|of| of.0), Some(owner));
    world.despawn(owner);
    assert!(world.get_entity(result).is_err());
}

/// What goes back to the input is what its author wrote, in every text part,
/// without the notes added about files, though it looks like one itself.
#[test]
fn what_goes_back_to_the_input_has_no_notes_about_files() {
    let note = "<unattached path=\"a.txt\">\nno such file\n</unattached>";
    let file = "<file path=\"a.txt\">\nhello</file>";
    assert!(is_attachment_text(note) && is_attachment_text(file));
    for (parts, typed) in [
        (vec!["see @a.txt", note], "see @a.txt"),
        (vec!["one", "two", note], "one\ntwo"),
        (vec![file, note], file),
    ] {
        let mut message = Incoming::new("", DeliveryMode::Steer);
        let texts = parts.iter().map(|text| MessagePart::Text((*text).to_owned()));
        message.parts = texts.collect();
        assert_eq!(message.typed(), typed);
    }
}
