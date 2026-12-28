use rig_basics::coding_tools::ShellTool;
use rig_core::Model;
use rig_core::test_utils::{MockRuntime, MockScript, MockStreamEvent};
use rig_harness_test_support::{AnswerAsks, Answers, MemoryStore, calls, reply};
use serde_json::json;

use super::*;
use crate::test_run::Run;

/// The plugin with the real `shell` tool and someone who gives `answers`;
/// with none, nobody is there to ask.
fn start(
    store: &MemoryStore,
    model: &Model<MockScript, MockRuntime>,
    answers: Option<Answers>,
) -> Run {
    Run::new(store, "", model, |app| {
        if let Some(answers) = answers {
            app.add_plugins(AnswerAsks).insert_resource(answers);
        }
        app.add_plugins((ShellTool, ConfirmShellPlugin));
    })
}

/// A risky text, in a command that does nothing.
fn risky(id: &str) -> Vec<MockStreamEvent> {
    calls(id, TOOL, json!({ "command": "echo rm -r" }))
}

#[test]
fn always_is_asked_once_and_kept_with_the_session() {
    let store = MemoryStore::default();
    let model = Model::from_stream_turns([risky("c1"), risky("c2"), reply("Done.")]);
    let answers = Answers::new([Answer::choice(ALWAYS)]);
    let mut run = start(&store, &model, Some(answers));
    run.say("Do it twice.");
    let asked = &run.app.world().resource::<Answers>().asked;
    assert_eq!(asked, &["Run `echo rm -r`?"]);
    assert!(run.output("c1").starts_with("rm -r"));
    assert!(run.output("c2").starts_with("rm -r"));
    run.app.update();
    drop(run);

    // The session's next run, with nobody there: still allowed.
    let model = Model::from_stream_turns([risky("c3"), reply("Done.")]);
    let mut run = start(&store, &model, None);
    run.say("Again.");
    assert!(run.output("c3").starts_with("rm -r"));
}

#[test]
fn a_refusal_reaches_the_model_with_its_reason() {
    for (answers, why) in [
        (Some(Answers::new([Answer::text("not today")])), "not today"),
        (None, "nobody can answer"),
    ] {
        let model = Model::from_stream_turns([risky("c1"), reply("I will not.")]);
        let mut run = start(&MemoryStore::default(), &model, answers);
        run.say("Do it.");
        assert!(run.output("c1").contains(why), "{}", run.output("c1"));
    }
}

rig_defaults_test_support::stages_ordered_test!(ConfirmShellPlugin);
