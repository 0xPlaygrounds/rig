use super::*;
use rig_ecs::archive::{Replaced, keep};
use rig_tui::{EntryRender, RenderInput, RenderKey, RenderOutput, RenderRequest};

fn app() -> App {
    let mut app = App::new();
    app.init_resource::<Theme>().init_resource::<RenderBatch>();
    add(&mut app);
    app
}

/// What `agent`'s summary entry `id`, saying `text`, draws as.
fn drawn(app: &mut App, agent: Entity, id: Option<MessageId>, text: String) -> String {
    let input = EntryRender {
        id,
        plugin: "compaction".to_owned(),
        title: "compaction".to_owned(),
        text,
    };
    assert_eq!(input.id, id);
    let key = RenderKey::Entry(0, 0);
    let mut batch = app.world_mut().resource_mut::<RenderBatch>();
    batch.agent = Some(agent);
    batch.width = 80;
    batch.requests.insert(
        key.clone(),
        RenderRequest {
            input: RenderInput::Entry(input),
            output: RenderOutput::default(),
        },
    );
    app.world_mut().run_schedule(TranscriptRender);
    let batch = app.world().resource::<RenderBatch>();
    let lines = batch
        .requests
        .get(&key)
        .map(|request| &request.output.lines);
    assert!(lines.is_some());
    lines
        .into_iter()
        .flatten()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn the_saved_summary_is_drawn_as_markdown_through_the_owned_render_path() {
    let mut app = app();
    let mut conversation = rig_core::conversation::Conversation::default();
    conversation.push(rig_core::completion::Message::user("old question"));
    let read = conversation.messages().to_vec();
    let change =
        rig_memory::apply_summary(&mut conversation, &read, "## Goal\n**Explain** the crate.");
    assert!(change.is_some());
    let id = conversation.id(0);
    let stored = conversation
        .messages()
        .first()
        .and_then(|m| m.rag_text())
        .unwrap_or_default();
    let agent = app.world_mut().spawn(Conversation(conversation)).id();
    let text = drawn(&mut app, agent, id, stored);
    assert!(text.contains("Goal") && text.contains("Explain"), "{text}");
    assert!(
        !text.contains("##") && !text.contains("<summary>"),
        "{text}"
    );
}

#[test]
fn a_summary_a_later_compaction_took_out_is_still_drawn_from_its_entry() {
    let mut app = app();
    let mut conversation = rig_core::conversation::Conversation::default();
    conversation.push(rig_core::completion::Message::user("old question"));
    let read = conversation.messages().to_vec();
    assert!(
        rig_memory::apply_summary(&mut conversation, &read, "## Goal\nThe **first** goal.")
            .is_some()
    );
    let first_stored = conversation
        .messages()
        .first()
        .and_then(|m| m.rag_text())
        .unwrap_or_default();
    let summary = conversation.id(0);
    conversation.push(rig_core::completion::Message::user("next question"));
    let taken = (0..2).filter_map(|at| conversation.entry(at)).collect();
    let read = conversation.messages().to_vec();
    let spliced = rig_memory::apply_summary(&mut conversation, &read, "## Goal\nThe second goal.");
    let agent = app.world_mut().spawn(Conversation(conversation)).id();
    assert!(spliced.is_some());
    let Some(spliced) = spliced else {
        return;
    };
    keep(&mut app.world_mut().commands(), agent, &spliced, taken);
    app.world_mut().flush();
    let replaced = app.world().get::<Replaced>(agent);
    let second_id = spliced.changed.first();
    let replaced = replaced.and_then(|replaced| replaced.0.get(second_id?));
    assert!(replaced.is_some_and(|entries| entries.iter().any(|entry| entry.id == summary)));
    let text = drawn(&mut app, agent, summary, first_stored);
    assert!(text.contains("The first goal."), "{text}");
    assert!(!text.contains("<summary>"), "{text}");
}

/// An entry by the summary's author that is no summary of rig's is drawn whole.
#[test]
fn a_summary_of_another_shape_is_drawn_whole() {
    let lines = summary_lines(
        summary_body("a plugin's own summary"),
        &Theme::default(),
        80,
    );
    let drawn = |text: &str| lines.iter().any(|line| line.to_string().contains(text));
    assert!(drawn("a plugin's own summary"));
}
