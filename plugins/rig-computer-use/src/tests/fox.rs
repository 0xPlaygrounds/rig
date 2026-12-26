//! Agent 33's fox, used as a person does, in Rig with a scripted agent 33.

use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use rig_core::Model;
use rig_harness::prelude::*;
use rig_harness::rig_ecs::spawn::spawn;
use rig_harness::roster::{ORCHESTRATOR_ID, RosterPlugin};
use rig_harness_test_support::{
    Collected, Ended, MemoryStore, ToolOutputs, app_on, calls, collect, connect, log_ended,
    log_tool_outputs, reply, run_until,
};
use serde_json::json;

use super::agent::{camera, fox, keep};
use super::until;
use crate::COMPUTER_TOOL;
use crate::fox::SIDE;
use crate::input::{Button, Input, chord};
use crate::screen::{Picture, lock, rows};
use crate::system::Host;
use crate::{computer, face};

/// Whether there is a box beside her.
fn boxed(picture: &Picture) -> bool {
    let Some([x, y]) = fox(picture) else {
        return false;
    };
    let (pixels, [width, _]) = picture.shown();
    // Between the box's edge and her ear there is always some of it, without text.
    let beside = [x - 60, y - 4, 24, 8];
    let ours = |[blue, green, red, _]: &[u8; 4]| {
        (24..40).contains(red) && red.checked_sub(*blue).is_some_and(|by| by > 6) && red > green
    };
    let found = rows(&pixels, width, beside).flatten();
    found.filter(|pixel| ours(pixel)).count() > 40
}

/// Someone at their computer, who works in an editor.
pub struct Person<'a> {
    pub input: &'a Mutex<Input>,
    /// The editor's title.
    pub title: &'a str,
    /// What it saves, and the shortcut for that.
    pub file: &'a Path,
    pub save: &'a str,
    /// The key that calls her, where there is one without the person's doing.
    pub key: Option<&'a str>,
}

impl Person<'_> {
    pub fn click(&self, at: [u32; 2]) {
        assert_eq!(lock(self.input).click(at, Button::Left, 1), Ok(()));
    }

    fn types(&self, text: &str) {
        assert_eq!(lock(self.input).type_text(text, 20), Ok(()));
    }

    fn presses(&self, keys: &str) {
        let keys = chord(keys).unwrap_or_default();
        assert_eq!(lock(self.input).press(&keys, 50), Ok(()));
    }

    /// Saves, and waits until that is `expected`.
    fn has(&self, expected: &str) {
        self.presses(self.save);
        let read = || fs::read_to_string(self.file).unwrap_or_default();
        for _ in 0..250 {
            if read() == expected {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(read(), expected);
    }
}

/// The person calls agent 33 on `host` and writes to it, it uses their computer, and `hand`, their
/// touch, stops it.
pub fn calls_33(host: &Host, person: &Person<'_>, hand: &(dyn Fn() + Sync)) {
    let computer = |id: &str, args| calls(id, COMPUTER_TOOL, args);
    let answer = "Done, Zoë: you are unsubscribed from this newsletter, and from the two others \
                  they send.\n\nAnything else?";
    let model = Model::from_stream_turns([
        computer("look", json!({"action": "look"})),
        reply(answer),
        computer("again", json!({"action": "look"})),
        computer("long", json!({"action": "type", "text": "x".repeat(4_000)})),
        reply("Never said."),
    ]);
    let (mut app, wakes) = app_on(&MemoryStore::default());
    app.add_plugins((AgentPlugin, SessionLogPlugin, RosterPlugin));
    computer::add(&mut app, host.clone());
    face::add(&mut app, host.clone());
    app.init_resource::<Ended>()
        .init_resource::<ToolOutputs>()
        .add_observer(log_ended)
        .add_observer(log_tool_outputs);
    collect::<Notice>(&mut app);
    app.finish();
    app.cleanup();
    app.update();
    assert!(
        fox(&camera(host)).is_none(),
        "without agent 33 she is not there"
    );
    let spec = AgentSpec {
        name: "orchestrator".into(),
        id: Some(ORCHESTRATOR_ID.clone()),
        ..Default::default()
    };
    let made = spawn(app.world_mut(), Origin::Root, spec);
    assert!(made.is_ok(), "{:?}", made.err());
    let (Ok(agent), Some(model)) = (made, connect(&model)) else {
        return;
    };
    app.world_mut().entity_mut(agent).insert(model);
    app.update();

    let see = |what: &str, wanted: &dyn Fn(&Picture) -> bool| {
        until(what, || Some(camera(host)).filter(|seen| wanted(seen)))
    };
    let resting = see("the fox", &|seen| fox(seen).is_some());
    keep("20-resting.png", &resting);
    let at = fox(&resting).unwrap_or_default();
    let open = || {
        person.click(at);
        see("the line", &boxed);
    };
    // What was said to agent 33 and by it.
    let said = |app: &App| -> Vec<String> {
        let conversation = app.world().get::<Conversation>(agent);
        let entries = conversation.into_iter().flat_map(|all| all.entries());
        entries
            .filter_map(|entry| entry.message.rag_text())
            .collect()
    };
    let ended = |world: &World| world.resource::<Ended>().0.len();

    // Written, and answered.
    open();
    person.types("Unsubscribe me from ça, Zoë");
    thread::sleep(Duration::from_millis(300));
    keep("21-the-line.png", &camera(host));
    assert!(said(&app).is_empty());
    person.presses("Return");
    run_until(&mut app, &wakes, |world| ended(world) == 1);
    let heard = said(&app);
    let [about, wrote] = heard.as_slice() else {
        assert_eq!(heard.len(), 2, "{heard:?}");
        return;
    };
    println!("{about}");
    assert!(about.starts_with("[Output of plugin fox, not the user's words]"));
    assert!(about.contains(person.title), "{about}");
    assert_eq!(wrote, "Unsubscribe me from ça, Zoë");
    let output = |app: &App, id: &str| {
        let outputs = app.world().resource::<ToolOutputs>();
        outputs.0.get(id).cloned().unwrap_or_default()
    };
    let looked = output(&app, "look");
    let mut lines = looked.lines();
    let front = lines.find(|line| line.ends_with("in front"));
    assert!(
        front.is_some_and(|line| line.contains(person.title)),
        "it began at once, with the editor in front: {looked:.500}"
    );
    app.update();
    let answered = see("the answer", &boxed);
    keep("22-the-answer.png", &answered);

    // The keys are the editor's again, which got none of the line.
    person.types("mine");
    person.has("mine");
    // It goes by itself.
    thread::sleep(Duration::from_secs(5));
    see("the answer to go", &|seen| {
        fox(seen).is_some() && !boxed(seen)
    });

    // Escape sends nothing.
    match person.key {
        Some(key) => {
            person.presses(key);
            see("the line, by its key", &boxed);
        }
        None => open(),
    }
    person.types("never mind");
    person.presses("escape");
    see("the line to go", &|seen| {
        fox(seen).is_some() && !boxed(seen)
    });
    for _ in 0..5 {
        app.update();
        thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(ended(app.world()), 1);
    assert!(!said(&app).iter().any(|text| text.contains("never mind")));
    person.types(" too");
    person.has("mine too");

    // It begins right after Enter, and a later touch stops it.
    open();
    person.types("Write");
    person.presses("Return");
    thread::scope(|scope| {
        scope.spawn(|| {
            thread::sleep(Duration::from_secs(4));
            keep("23-at-work.png", &camera(host));
            hand();
        });
        run_until(&mut app, &wakes, |world| ended(world) == 2);
    });
    assert!(output(&app, "again").contains(person.title));
    run_until(&mut app, &wakes, |world| {
        let notices = world.resource::<Collected<Notice>>();
        format!("{:?}", notices.0).contains("your computer is yours again")
    });
    // She stays, and goes with Rig.
    thread::sleep(Duration::from_millis(1_500));
    see("the fox at rest", &|seen| {
        fox(seen).is_some_and(|[x, y]| x.abs_diff(at[0]) + y.abs_diff(at[1]) < 4)
    });
    assert!(at[0] as usize > SIDE);
    drop(app);
    see("her to go", &|seen| fox(seen).is_none());
}
