//! A model's reply as the turn runs its tool calls, through real provider wires: a call the
//! output limit cut before its arguments never runs, and a call another took the stream index of
//! does.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;

use rig_core::message::ToolName;
use rig_core::tool::{Tool, ToolContext, ToolExecutionError};
use rig_harness::prelude::*;
use rig_harness_test_support::{Ended, MemoryStore, app_on, log_ended, run_until};

use crate::test_support::{
    need, reasoned_items as reasoned, request_bodies as bodies, responses_connection,
    streamed_responses as streamed,
};

fn start_with(store: &MemoryStore, compaction: bool) -> (App, Receiver<()>) {
    let (mut app, wakes) = app_on(store);
    app.set_error_handler(bevy_ecs::error::warn)
        .add_plugins((AgentPlugin, SessionLogPlugin))
        .init_resource::<Ended>()
        .add_observer(log_ended);
    if compaction {
        rig_harness::load::<crate::compaction::CompactionPlugin>(
            &mut app,
            "rig-basics",
            "path plugins/rig-basics",
        );
    }
    app.finish();
    app.update();
    (app, wakes)
}

fn chat_chunk(delta: serde_json::Value, finish: Option<&str>) -> serde_json::Value {
    serde_json::json!({"id": "c", "object": "chat.completion.chunk", "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}

fn chat_sse(chunks: Vec<serde_json::Value>) -> rig_core::test_utils::MockHttpResponse {
    let mut body: String = chunks
        .iter()
        .map(|chunk| format!("data: {chunk}\n\n"))
        .collect();
    body.push_str("data: [DONE]\n\n");
    rig_core::test_utils::MockHttpResponse::success_typed(body, "text/event-stream")
}

/// Asks `agent` a question, then runs frames until a turn ended.
fn ask(app: &mut App, wakes: &Receiver<()>, agent: Entity) {
    app.world_mut().trigger(Deliver::new(
        agent,
        "And the next question?",
        DeliveryMode::Steer,
    ));
    run_until(app, wakes, |world| !world.resource::<Ended>().0.is_empty());
}

/// The answer the one turn of `app` ended with.
fn answer(app: &App) -> Option<String> {
    match app.world().resource::<Ended>().0.as_slice() {
        [TurnOutcome::Answered(message)] => message.final_answer(),
        _ => None,
    }
}

/// A tool of the test that takes no arguments and counts its runs.
#[derive(Clone, Default)]
struct Ping(Arc<AtomicUsize>);

impl Tool for Ping {
    const NAME: &'static str = "ping";
    type Args = serde_json::Value;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Ping.".to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({"type": "object", "properties": {}})
    }

    async fn call(
        &self,
        _: &mut ToolContext,
        _: serde_json::Value,
    ) -> Result<String, ToolExecutionError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok("pong".to_owned())
    }
}

/// A reply the output limit cut right after it named a no-argument tool,
/// its argument text still blank, on the Responses wire (the provider marks
/// the item incomplete) and on a chat wire: the tool never runs, and the
/// model reads that its reply reached the limit.
#[test]
fn a_call_cut_before_its_arguments_never_runs() {
    let sse = |events: Vec<(&str, serde_json::Value)>| {
        let body: String = events
            .iter()
            .map(|(event, data)| format!("event: {event}\ndata: {data}\n\n"))
            .collect();
        rig_core::test_utils::MockHttpResponse::success_typed(body, "text/event-stream")
    };
    let item = serde_json::json!({"type": "function_call", "id": "fc_1", "call_id": "call_1",
        "name": "ping", "arguments": "", "status": "incomplete"});
    let responses = sse(vec![
        (
            "response.output_item.done",
            serde_json::json!({"type": "response.output_item.done", "output_index": 0,
                "item": item}),
        ),
        (
            "response.incomplete",
            serde_json::json!({"type": "response.incomplete", "response": {"id": "resp_1",
                "object": "response", "status": "incomplete", "model": "gpt-5.4",
                "incomplete_details": {"reason": "max_output_tokens"}, "output": [item]}}),
        ),
    ]);
    let chat_cut = chat_sse(vec![chat_chunk(
        serde_json::json!({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1",
            "type": "function", "function": {"name": "ping", "arguments": ""}}]}),
        Some("length"),
    )]);
    let chat_done = chat_sse(vec![chat_chunk(
        serde_json::json!({"role": "assistant", "content": "done"}),
        Some("stop"),
    )]);
    for (dialect, model, cut, done) in [
        (
            &rig_core::providers::openai::wire::OPENAI,
            "gpt-5.4",
            responses,
            streamed(reasoned(2, "done"), None),
        ),
        (
            &rig_core::providers::openai::wire::DEEPSEEK,
            "deepseek-v4-flash",
            chat_cut,
            chat_done,
        ),
    ] {
        let (mut app, wakes) = start_with(&MemoryStore::default(), false);
        let ping = Ping::default();
        app.add_tool(ping.clone());
        let http = rig_core::test_utils::SequencedHttpClient::new([cut, done]);
        let agent = need!(
            on_responses(&mut app, (dialect, model), 1_000_000, &http),
            "an agent on {}",
            dialect.name
        );
        ask(&mut app, &wakes, agent);
        assert_eq!(answer(&app).as_deref(), Some("done"), "{}", dialect.name);
        assert_eq!(ping.0.load(Ordering::SeqCst), 0, "{}", dialect.name);
        let bodies = bodies(&http);
        assert!(
            matches!(bodies.as_slice(), [_, next]
                if next.contains("Not run: your reply reached the output limit before `ping`")),
            "{}: {bodies:?}",
            dialect.name
        );
    }
}

/// A call whose stream index another call takes over, in a reply that ends
/// with `tool_calls` on DeepSeek's chat wire: no limit cut it, so the turn
/// goes on, the call that took the index runs, and the first is answered as
/// malformed.
#[test]
fn a_call_after_a_takeover_in_a_finished_reply_runs() {
    let calls = chat_sse(vec![
        chat_chunk(
            serde_json::json!({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1",
                "type": "function", "function": {"name": "shell", "arguments": "{\"command\": \"ec"}}]}),
            None,
        ),
        chat_chunk(
            serde_json::json!({"tool_calls": [{"index": 0, "id": "call_2", "type": "function",
                "function": {"name": "ping", "arguments": "{}"}}]}),
            None,
        ),
        chat_chunk(serde_json::json!({}), Some("tool_calls")),
    ]);
    let done = chat_sse(vec![chat_chunk(
        serde_json::json!({"role": "assistant", "content": "done"}),
        Some("stop"),
    )]);
    let (mut app, wakes) = start_with(&MemoryStore::default(), false);
    let ping = Ping::default();
    app.add_tool(ping.clone());
    let http = rig_core::test_utils::SequencedHttpClient::new([calls, done]);
    let deepseek = &rig_core::providers::openai::wire::DEEPSEEK;
    let agent = need!(
        on_responses(&mut app, (deepseek, "deepseek-v4-flash"), 1_000_000, &http),
        "an agent on the DeepSeek chat wire"
    );
    ask(&mut app, &wakes, agent);
    assert_eq!(answer(&app).as_deref(), Some("done"));
    assert_eq!(
        ping.0.load(Ordering::SeqCst),
        1,
        "the call that took the index runs"
    );
}

/// A reply on a real wire, DeepSeek's chat stream, that the output limit cut in the middle of a
/// call's arguments: the decoder closes the call unfinished, so it is answered as cut off and never
/// run, with compaction loaded, which leaves a reply with tool calls to the scheduler.
#[test]
fn a_call_a_real_wire_cut_at_the_output_limit_is_answered_so() {
    let (mut app, wakes) = start_with(&MemoryStore::default(), true);
    app.add_tool(rig_tools::Read::default());
    let cut = chat_chunk(
        serde_json::json!({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1",
            "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"Cargo.to"}}]}),
        Some("length"),
    );
    let done = chat_chunk(
        serde_json::json!({"role": "assistant", "content": "done"}),
        Some("stop"),
    );
    let http =
        rig_core::test_utils::SequencedHttpClient::new([chat_sse(vec![cut]), chat_sse(vec![done])]);
    let deepseek = &rig_core::providers::openai::wire::DEEPSEEK;
    let agent = need!(
        on_responses(&mut app, (deepseek, "deepseek-v4-flash"), 1_000_000, &http),
        "an agent on the DeepSeek chat wire"
    );
    ask(&mut app, &wakes, agent);
    assert_eq!(answer(&app).as_deref(), Some("done"));
    let bodies = bodies(&http);
    assert!(
        matches!(bodies.as_slice(), [_, next]
            if next.contains("Not run: your reply reached the output limit before `read`")),
        "{bodies:?}"
    );
}

/// A reply cut off by the output limit in the middle of a tool call: the call is not run, and the
/// model reads that its reply reached the limit, with only the start of what it sent, so it sends
/// less next time. Compaction leaves such a reply, which has a tool call, to the scheduler.
#[test]
fn a_call_cut_off_by_the_output_limit_is_answered_so() {
    use rig_core::Model;
    use rig_core::completion::{Message, Usage};
    use rig_core::message::UserContent;
    use rig_core::test_utils::MockStreamEvent;

    let (mut app, wakes) = start_with(&MemoryStore::default(), true);
    let content = "line\n".repeat(10_000);
    let cut_off = vec![
        MockStreamEvent::tool_call_name_delta("call_1", "write"),
        MockStreamEvent::tool_call_arguments_delta(
            "call_1",
            format!("{{\"path\": \"big.rs\", \"content\": \"{content}"),
        ),
        MockStreamEvent::FinalResponse(rig_core::operation::Finish {
            reason: Some(rig_core::completion::FinishReason::Length),
            ..rig_core::test_utils::mock_final(Usage::default())
        }),
    ];
    let model = Model::from_stream_turns([cut_off, rig_harness_test_support::reply("done")]);
    let connection = need!(
        rig_harness_test_support::connect(&model),
        "the catalog lists the model"
    );
    let world = app.world_mut();
    let agent = need!(
        world
            .query_filtered::<Entity, With<Agent>>()
            .iter(world)
            .next()
    );
    world.entity_mut(agent).insert(connection);
    ask(&mut app, &wakes, agent);
    assert_eq!(answer(&app).as_deref(), Some("done"));
    let conversation = app.world().get::<Conversation>(agent);
    let messages: Vec<Message> = conversation
        .map(|it| {
            it.messages()
                .iter()
                .map(|message| (**message).clone())
                .collect()
        })
        .unwrap_or_default();
    let result = messages.iter().rev().find_map(|message| match message {
        Message::User { content } => content.iter().find_map(|part| match part {
            UserContent::ToolResult(result) => Some(format!("{:?}", result.content)),
            _ => None,
        }),
        _ => None,
    });
    assert!(result.is_some(), "the call has a result: {messages:?}");
    let result = result.unwrap_or_default();
    assert!(
        result.contains("Not run: your reply reached the output limit before `write`"),
        "{result}"
    );
    assert!(
        result.contains("big.rs") && result.len() < 1_000,
        "{result}"
    );
    let sent: Vec<String> = model
        .requests()
        .iter()
        .map(|request| format!("{request:?}"))
        .collect();
    assert!(
        matches!(sent.as_slice(), [_, next] if next.contains("reached the output limit")),
        "{sent:?}"
    );
}

/// The first agent of `app` on the catalog's `model` with a `window`-token
/// context window, through the real Responses wire of `dialect` over
/// `http`, a scripted transport, offered `read` and `shell` (stand-ins
/// for those the app does not have).
fn on_responses(
    app: &mut App,
    target: (&rig_core::providers::openai::wire::Dialect, &str),
    window: u32,
    http: &rig_core::test_utils::SequencedHttpClient,
) -> Option<Entity> {
    for name in ["read", "shell"] {
        let world = app.world_mut();
        if world
            .query::<&ToolDef>()
            .iter(world)
            .any(|def| def.0.name.as_str() == name)
        {
            continue;
        }
        let definition = rig_core::completion::ToolDefinition {
            name: ToolName::new(name).ok()?,
            description: "A tool.".to_owned(),
            parameters: serde_json::json!({"type": "object"}),
            annotations: Default::default(),
            strict: None,
            provenance: None,
        };
        app.world_mut().spawn(ToolDef(definition.into()));
    }
    let connection = responses_connection(target, Some(window), http)?;
    let world = app.world_mut();
    let agent = world
        .query_filtered::<Entity, With<Agent>>()
        .iter(world)
        .next()?;
    world.entity_mut(agent).insert(connection);
    Some(agent)
}
