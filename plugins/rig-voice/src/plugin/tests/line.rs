//! A call is a conversation with agent 33: what is said lands in it, and
//! what comes in for 33 meanwhile is said on the line.
use super::*;

/// A session on a call with 33.
fn on_call(fresh: bool, store: &MemoryStore) -> Result<(App, Receiver<()>, Entity), String> {
    let (mut app, wakes) = open(store, fresh, true);
    let me = orchestrator::find(app.world_mut()).ok_or("no 33")?;
    Ok((app, wakes, me))
}

/// The live model's side does `up`.
fn live(app: &mut App, up: Up) -> Result<(), String> {
    let sent = app.world().resource::<Line>().0.send(up);
    sent.map_err(|why| why.to_string())?;
    app.update();
    Ok(())
}

fn calls(name: &str, arguments: Value) -> Up {
    Up::Call {
        id: 1,
        name: name.into(),
        arguments: arguments.to_string(),
    }
}

/// What was said to and by `agent`, a line each.
fn said(world: &World, agent: Entity) -> String {
    let said = tools::conversation(world, agent);
    let lines: Vec<_> = said
        .iter()
        .map(|(who, text)| format!("{who}: {text}"))
        .collect();
    lines.join("\n")
}

/// 33 at work on a typed message, with something heard meanwhile.
fn heard_during_a_turn(store: &MemoryStore) -> Result<(App, Receiver<()>, Entity), String> {
    let (mut app, wakes, me) = on_call(true, store)?;
    app.add_systems(
        AgentPass,
        rig_harness_test_support::hold_turn_calls.in_set(Stage::Gate),
    );
    app.world_mut().resource_mut::<Live>().phase = Phase::Connecting;
    let typed = Deliver::new(me, "typed before", DeliveryMode::Steer);
    app.world_mut().trigger(typed);
    app.update();
    live(&mut app, Up::Listening)?;
    live(&mut app, Up::Heard("heard meanwhile".into()))?;
    let world = app.world();
    assert!(world.get::<ActiveTurn>(me).is_some());
    let text = said(world, me);
    assert!(text.contains("typed before"), "{text}");
    assert!(!text.contains("heard meanwhile"), "{text}");
    Ok((app, wakes, me))
}

#[test]
fn what_is_said_is_kept_in_order_and_survives_a_restart() -> Result<(), String> {
    let store = MemoryStore::default();
    let (mut app, _, me) = on_call(true, &store)?;
    live(&mut app, Up::Heard("how is the build".into()))?;
    live(&mut app, calls("list_agents", json!({})))?;
    // A model speaks of a result once it has it.
    app.update();
    app.update();
    live(&mut app, Up::Said("all green".into()))?;
    live(&mut app, Up::Heard("thanks".into()))?;
    let before = said(app.world(), me);
    let places: Vec<_> = [
        "User: how is the build",
        "rig \"voice\": ",
        "list_agents → Agents:",
        "Agent: all green",
        "User: thanks",
    ]
    .iter()
    .map(|text| before.find(text))
    .collect();
    assert!(
        places.iter().all(Option::is_some) && places.is_sorted(),
        "{before}"
    );
    drop(app);

    let (mut app, _, me) = on_call(false, &store)?;
    app.update();
    assert_eq!(said(app.world(), me), before);
    // Nothing said is owed an answer, and the agent nobody used is there.
    assert!(app.world().get::<ActiveTurn>(me).is_none());
    roster::resolve(app.world_mut(), Some(1))?;
    Ok(())
}

#[test]
fn what_is_typed_or_told_to_33_is_said_on_the_line() -> Result<(), String> {
    let (mut app, _, me) = on_call(true, &MemoryStore::default())?;
    let typed = Deliver::new(me, "typed words", DeliveryMode::Steer);
    let news = Deliver::new(me, "agent news", DeliveryMode::Steer);
    app.world_mut().trigger(typed);
    app.world_mut()
        .trigger(news.with_author(Author::plugin(orchestrator::NAME)));
    app.update();
    app.update();
    let world = app.world();
    let told = notes(world);
    // As one note, since each is answered, and each part says whose it is.
    assert_eq!(told.len(), 1, "{told:?}");
    let parts: Vec<&str> = told.iter().flat_map(|note| note.split("\n\n")).collect();
    assert_eq!(parts.first(), Some(&"[Typed by the user] typed words"));
    assert!(
        parts
            .get(1)
            .is_some_and(|part| part.starts_with(FROM_RIG) && part.ends_with("\nagent news")),
        "{told:?}"
    );
    assert!(world.get::<ActiveTurn>(me).is_none());
    let text = said(world, me);
    let (first, second) = (text.find("User: typed words"), text.find("agent news"));
    assert!(first.zip(second).is_some_and(|(a, b)| a < b), "{text}");
    assert!(!text.contains("typed answer"), "{text}");

    let alone = Deliver::new(me, "one more", DeliveryMode::Steer);
    app.world_mut().trigger(alone);
    app.update();
    app.update();
    assert_eq!(notes(app.world()), ["one more"]);
    Ok(())
}

#[test]
fn with_no_call_what_is_typed_starts_a_turn() -> Result<(), String> {
    let (mut app, wakes, me) = on_call(true, &MemoryStore::default())?;
    live(&mut app, Up::Heard("said before".into()))?;
    app.insert_resource(Live::default());
    let typed = Deliver::new(me, "typed words", DeliveryMode::Steer);
    app.world_mut().trigger(typed);
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("Agent: typed answer")
    });
    let text = said(app.world(), me);
    assert!(text.contains("User: said before"), "{text}");
    Ok(())
}

#[test]
fn what_a_call_leaves_unanswered_33s_own_model_answers() -> Result<(), String> {
    let (mut app, wakes, me) = on_call(true, &MemoryStore::default())?;
    let typed = Deliver::new(me, "typed words", DeliveryMode::Steer);
    app.world_mut().trigger(typed);
    app.update();
    // The session ended before it could answer, or even read it.
    live(&mut app, Up::Ended(Ok(())))?;
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("Agent: typed answer")
    });
    let text = said(app.world(), me);
    assert_eq!(text.matches("User: typed words").count(), 1, "{text}");
    Ok(())
}

#[test]
fn what_comes_in_as_a_call_ends_goes_to_33s_own_model() -> Result<(), String> {
    let (mut app, wakes, me) = on_call(true, &MemoryStore::default())?;
    // The session is over, and says so in the frame the message comes.
    let sent = app.world().resource::<Line>().0.send(Up::Expired);
    sent.map_err(|why| why.to_string())?;
    let typed = Deliver::new(me, "answer me", DeliveryMode::Steer);
    app.world_mut().trigger(typed);
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("Agent: typed answer")
    });
    let text = said(app.world(), me);
    assert_eq!(text.matches("User: answer me").count(), 1, "{text}");
    assert!(notes(app.world()).is_empty());
    Ok(())
}

#[test]
fn an_answer_said_before_a_message_is_kept_before_it() -> Result<(), String> {
    let (mut app, _, me) = on_call(true, &MemoryStore::default())?;
    let sent = app
        .world()
        .resource::<Line>()
        .0
        .send(Up::Said("first answer".into()));
    sent.map_err(|why| why.to_string())?;
    let typed = Deliver::new(me, "second question", DeliveryMode::Steer);
    app.world_mut().trigger(typed);
    app.update();
    let text = said(app.world(), me);
    let (answer, question) = (text.find("Agent: first answer"), text.find("User: second"));
    assert!(answer.zip(question).is_some_and(|(a, q)| a < q), "{text}");
    Ok(())
}

#[test]
fn a_call_that_answered_leaves_nothing_to_33s_own_model() -> Result<(), String> {
    let (mut app, _, me) = on_call(true, &MemoryStore::default())?;
    let typed = Deliver::new(me, "typed words", DeliveryMode::Steer);
    app.world_mut().trigger(typed);
    app.update();
    live(&mut app, Up::Said("spoken answer".into()))?;
    // Only to be known: nothing is said of it, and nothing is owed for it.
    let known = Deliver::new(me, "agent 2 was stopped", DeliveryMode::Inform);
    app.world_mut()
        .trigger(known.with_author(Author::plugin(orchestrator::NAME)));
    app.update();
    assert_eq!(notes(app.world()), ["typed words"]);
    assert!(said(app.world(), me).contains("agent 2 was stopped"));
    live(&mut app, Up::Ended(Ok(())))?;
    app.update();
    assert!(app.world().get::<ActiveTurn>(me).is_none());
    Ok(())
}

#[test]
fn work_given_by_voice_is_33s_and_its_end_is_told_on_the_line() -> Result<(), String> {
    let (mut app, wakes, me) = on_call(true, &MemoryStore::default())?;
    let main = roster::resolve(app.world_mut(), Some(1))?;
    let work = json!({"agent": 1, "text": "build it"});
    live(&mut app, calls("send_prompt", work))?;
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("finished its turn")
    });
    let world = app.world();
    let work = said(world, main);
    assert!(work.starts_with("agent orchestrator"), "{work}");
    assert!(work.contains("build it"), "{work}");
    let told = notes(world);
    let end = |note: &String| note.starts_with(FROM_RIG) && note.contains("compiled cleanly");
    assert!(told.iter().any(end), "{told:?}");
    assert!(world.get::<ActiveTurn>(me).is_none());
    Ok(())
}

#[test]
fn nothing_is_written_during_a_turn_and_a_closed_call_loses_nothing() -> Result<(), String> {
    let (mut app, wakes, me) = heard_during_a_turn(&MemoryStore::default())?;
    app.insert_resource(Live::default());
    app.world_mut().trigger(StopTurn::new(me));
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("User: heard meanwhile")
    });
    assert!(app.world().get::<ActiveTurn>(me).is_none());
    Ok(())
}

#[test]
fn what_waits_for_a_turn_survives_a_restart() -> Result<(), String> {
    let store = MemoryStore::default();
    drop(heard_during_a_turn(&store)?);
    let (mut app, wakes, me) = on_call(false, &store)?;
    run_until(&mut app, &wakes, |world| {
        said(world, me).contains("User: heard meanwhile")
    });
    assert_eq!(said(app.world(), me).matches("heard meanwhile").count(), 1);
    Ok(())
}

#[test]
fn a_switch_by_voice_is_not_told_again() -> Result<(), String> {
    let (mut app, _, _) = on_call(true, &MemoryStore::default())?;
    create(app.world_mut(), "api", 2)?;
    multiplexer::select(app.world_mut(), 1);
    app.update();
    notes(app.world());
    live(&mut app, calls("switch_agent", json!({"agent": 2})))?;
    app.update();
    assert_eq!(roster::selection(app.world()), "Selected: agent 2 (api).");
    assert_eq!(notes(app.world()), Vec::<String>::new());
    Ok(())
}

#[test]
fn the_live_model_is_told_what_33_is_then_how_to_speak() -> Result<(), String> {
    let (mut app, _, me) = on_call(true, &MemoryStore::default())?;
    let world = app.world_mut();
    let main = roster::resolve(world, Some(1))?;
    let rules = PromptSection::new(PromptSection::ORDER_PROJECT, "rules", "Never push.");
    world.spawn(rules);
    let other = PromptSection::new(PromptSection::ORDER_ROLE, "other", "You are a tester.");
    world.spawn((other, SectionOf(main)));
    world
        .entity_mut(me)
        .insert(SystemPrompt("Own words.".into()));
    let text = instructions(world, me, Some("Call me Sam."));
    let places: Vec<_> = [
        "Own words.",
        "You are 33, the orchestrator",
        "<rules>\nNever push.",
        "You are on a call",
        "Call me Sam.",
        "Briefing",
    ]
    .iter()
    .map(|part| text.find(part))
    .collect();
    assert!(
        places.iter().all(Option::is_some) && places.is_sorted(),
        "{text}"
    );
    assert!(!text.contains("You are a tester."), "{text}");
    Ok(())
}

/// What a call did, and its model was not told, is known to the next session, also after a
/// crash. The session goes on only once that is saved.
#[test]
fn an_untold_call_outlives_its_session() -> Result<(), String> {
    use rig_harness::rig_core::calls::{Act, Approval, Asked, Calls, End, Habits, Kind};
    use std::time::Duration;

    let now = Duration::ZERO;
    let mut record = Calls::new(Habits::default());
    let asked = Asked {
        reply: 1,
        call: "c1".into(),
        tool: "new_agent".into(),
        args: json!({"name": "Ada"}),
        quotes: None,
    };
    let id = record.asked(now, asked, Kind::changes(Approval::NotNeeded));
    let saves = |record: &mut Calls| match record.next(now) {
        Some(Act::Save(steps)) => Ok(steps),
        other => Err(format!("{other:?}")),
    };
    let saved = |app: &App| {
        let downs = app.world().resource::<Line>().1.lock();
        downs.is_ok_and(|downs| downs.try_iter().any(|down| matches!(down, Down::Saved)))
    };
    let store = MemoryStore::default();
    let (mut app, _, _) = on_call(true, &store)?;
    live(&mut app, Up::Heard("make an agent".into()))?;
    live(&mut app, Up::Save(saves(&mut record)?))?;
    assert!(!saved(&app), "not before the frame is saved");
    app.update();
    assert!(saved(&app));
    drop(app);

    // The program ended while it ran: nobody knows.
    let (mut app, _, _) = on_call(false, &store)?;
    let kept = |app: &App| {
        app.world()
            .resource::<OpenCalls>()
            .0
            .values()
            .cloned()
            .collect::<Vec<_>>()
    };
    let mut next = Calls::restored(Habits::default(), kept(&app), now);
    let facts = next.facts(now).join(" ");
    assert!(
        facts.contains("Ada") && facts.contains("unknown"),
        "{facts}"
    );

    // Its result came, and the model of the first session is told: nothing is left to say.
    record.saved();
    assert!(matches!(record.next(now), Some(Act::Run(_))));
    assert!(
        record
            .ended(now, id, End::Done("Agent 3 is Ada.".into()))
            .is_ok()
    );
    live(&mut app, Up::Save(saves(&mut record)?))?;
    let mut next = Calls::restored(Habits::default(), kept(&app), now);
    assert!(next.facts(now).join(" ").contains("Agent 3 is Ada."));
    live(&mut app, Up::Save(saves(&mut next)?))?;
    assert!(kept(&app).is_empty());
    Ok(())
}

/// A call that is spoken goes through the kernel, with its gates: one that a gate denies is not
/// run, and the live model is told that.
#[test]
fn a_spoken_call_is_gated_as_a_typed_one() -> Result<(), String> {
    fn deny(mut calls: Query<(&ToolRequest, &mut Decision), ReadyToStart>) {
        for (request, mut decision) in &mut calls {
            if request.call.function.name.as_str() == "new_agent" {
                decision.decide(
                    Decider::plugin("guard"),
                    Outcome::refused("Not on this line."),
                );
            }
        }
    }
    let (mut app, _, me) = on_call(true, &MemoryStore::default())?;
    app.add_systems(AgentPass, deny.in_set(Stage::Gate));
    let agents = |app: &mut App| {
        let world = app.world_mut();
        world.query::<&Agent>().iter(world).count()
    };
    let before = agents(&mut app);
    live(&mut app, calls("new_agent", json!({"name": "Ada"})))?;
    for _ in 0..4 {
        app.update();
    }
    assert_eq!(agents(&mut app), before);
    let downs = app.world().resource::<Line>().1.lock();
    let downs: Vec<_> = downs
        .map(|downs| downs.try_iter().collect())
        .unwrap_or_default();
    let refused = |down: &Down| matches!(down, Down::NotRun { id: 1, why } if why.contains("Not on this line"));
    assert!(downs.iter().any(refused), "{downs:?}");
    assert!(!downs.iter().any(|down| matches!(down, Down::Result { .. })));
    // It is kept in the conversation of 33.
    assert!(said(app.world(), me).contains("new_agent"));
    Ok(())
}
