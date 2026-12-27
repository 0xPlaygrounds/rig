use std::sync::Arc;

use rig_basics::compaction::CompactionPlugin;
use rig_core::Model;
use rig_harness_test_support::{MemoryStore, reply};

use super::*;
use crate::test_run::Run;

/// What the user said that the conversation still holds.
fn asked(run: &Run) -> Vec<String> {
    let conversation = run.app.world().get::<Conversation>(run.agent);
    let entries = conversation
        .into_iter()
        .flat_map(|conversation| conversation.entries());
    entries
        .filter(|entry| entry.is_users_own())
        .filter_map(|entry| entry.message.rag_text())
        .collect()
}

/// `/compact` drops the oldest turns at once, and so does a request near the
/// window, neither with a model call of its own.
#[test]
fn the_oldest_turns_go_on_the_command_and_near_the_window() {
    let model = Model::from_stream_turns((1..=4).map(|turn| reply(&format!("A{turn}"))));
    let settings = "[compaction]\nreserve_tokens = 0";
    let mut run = Run::new(&MemoryStore::default(), settings, &model, |app| {
        app.add_plugins(KeepLastCompactionPlugin);
    });
    for question in ["apples?", "bananas?", "cherries?"] {
        run.say(question);
    }
    assert_eq!(asked(&run).len(), 3, "far from the model's window");
    let compact = RunCommand::new(run.agent, "compact");
    run.app.world_mut().trigger(compact);
    run.app.update();
    run.app.update();
    assert_eq!(asked(&run), ["bananas?", "cherries?"]);

    // With a one-token window the next request is over it.
    if let Some(mut connection) = run.app.world_mut().get_mut::<Connection>(run.agent) {
        let spec = connection.spec.as_ref().clone().with_context_window(1);
        connection.spec = Arc::new(spec);
    }
    run.say("dates?");
    assert_eq!(asked(&run), ["cherries?", "dates?"]);
    assert_eq!(model.request_count(), 4, "one a turn, none for a summary");
    let last = format!("{:?}", model.requests().last());
    assert!(!last.contains("bananas") && last.contains("cherries"));
}

/// No default plugin adds the default compaction back, and the systems of
/// this one are ordered against theirs.
#[test]
fn it_replaces_the_default_compaction_among_the_defaults() {
    rig_defaults_test_support::assert_stages_ordered_replacing::<CompactionPlugin, _>(
        KeepLastCompactionPlugin,
    );
}
