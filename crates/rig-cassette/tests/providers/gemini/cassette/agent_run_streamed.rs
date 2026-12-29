//! Streamed-turn coverage for [`AgentRun`]: hand-driving
//! [`StreamGate`] over real Gemini SSE streams, invalid tool-call recovery of
//! a streamed reply, per-call usage recording, and the built-in streaming
//! driver's behavior on cancellation.

use rig::streaming::Item;

use futures::StreamExt;
use rig::agent::{
    AgentHook, DispatchAction, DispatchEvent, InvalidToolCallAction, MultiTurnStreamItem,
};
use rig::completion::PromptError;
use rig::message::{Message, ToolChoice};
use rig::providers::gemini;
use rig::run::{
    AgentRun, AgentRunStep, CommittedItem, InvalidToolCallContext, ModelTurn, ModelTurnOutcome,
    PendingToolCall, StreamGate, TurnPolicy, project,
};
use rig::streaming::StreamEvent;
use rig::test_utils::{MockHttpResponse, SequencedHttpClient};
use rig_agent::test_utils::validate_cancelled_failure;

use super::super::agent_run_support::{
    Add, FORCE_TOOLS_PREAMBLE, GeminiAgent, MathError, assistant_tool_call_names,
    execute_pending_calls, history_has_assistant_tool_call, is_tool_result_user_message, policy,
};
use super::super::support::with_gemini_cassette;
use crate::support::{assert_mentions_expected_number, assert_nonempty_response};

/// Hand-drive one streamed model turn through [`StreamGate`], mirroring the
/// built-in streaming driver's protocol. Invalid tool calls are resolved with
/// `on_invalid`'s action; streamed text accumulates into `collected_text`.
/// Whether any call was invalid.
async fn run_streamed_turn(
    agent: &GeminiAgent,
    run: &mut AgentRun,
    prompt: std::sync::Arc<Message>,
    history: Vec<std::sync::Arc<Message>>,
    policy: &TurnPolicy,
    on_invalid: impl Fn(&InvalidToolCallContext) -> InvalidToolCallAction,
    collected_text: &mut String,
) -> Result<bool, PromptError> {
    let mut stream = agent
        .model
        .stream(agent.request(prompt, history))
        .expect("gemini stream should open");
    let mut gate = StreamGate::new(policy.clone());
    while let Some(item) = stream.next().await {
        for (item, _) in gate.ingest(item.expect("stream item should be ok")) {
            if let Item::Event(StreamEvent::Text { text, .. }) = item {
                collected_text.push_str(&text);
            }
        }
    }
    let response = stream.finish().await.expect("the stream ends");
    let mut outcome = run.model_response(ModelTurn::from_response(response, policy.clone()))?;
    let mut recovered = false;
    while let ModelTurnOutcome::NeedsResolution(context) = outcome {
        recovered = true;
        outcome = run.resolve_invalid_tool_call(on_invalid(&context))?;
    }
    let accepted = run.accepted_content().expect("the turn is accepted");
    assert_eq!(gate.release(accepted).is_empty(), !recovered);
    Ok(recovered)
}

#[tokio::test]
async fn streamed_repair_continues_the_same_stream() {
    with_gemini_cassette(
        "agent_run_streamed/streamed_repair_continues_the_same_stream",
        |client| async move {
            let agent = GeminiAgent::new(
                client.completion(gemini::completion::GEMINI_2_5_FLASH),
                FORCE_TOOLS_PREAMBLE,
                &["add", "sum"],
                None,
            );
            let machine_names = policy(&["sum"]);

            let mut run =
                AgentRun::new("Use the add tool to compute 2 + 3, then state the result.")
                    .max_turns(3);
            let mut streamed_text = String::new();
            let mut repaired = false;

            let response = loop {
                match run.next_step().expect("run should advance") {
                    AgentRunStep::CallModel {
                        prompt, history, ..
                    } => {
                        let end = run_streamed_turn(
                            &agent,
                            &mut run,
                            prompt,
                            history,
                            &machine_names,
                            |invalid| {
                                assert_eq!(invalid.tool_name, "add");
                                InvalidToolCallAction::repair("sum")
                            },
                            &mut streamed_text,
                        )
                        .await
                        .expect("the repaired turn should be accepted");
                        assert!(end || repaired, "the first turn is repaired");
                    }
                    AgentRunStep::CallTools { calls } => {
                        for call in &calls {
                            assert!(
                                matches!(call, PendingToolCall::Execute(call) if call.name() == "sum"),
                                "the repaired name must reach the driver"
                            );
                            repaired = true;
                        }
                        run.answer_all(execute_pending_calls(calls))
                            .expect("tool results should be accepted");
                    }
                    AgentRunStep::Done(response) => break response,
                }
            };

            assert!(repaired, "the model should call a tool that gets repaired");
            assert_mentions_expected_number(&response.output(), 5);
            let messages = response.messages;
            let recorded: Vec<String> = messages
                .iter()
                .flat_map(assistant_tool_call_names)
                .collect();
            assert!(
                !recorded.iter().any(|name| name == "add"),
                "the unrepaired name must not be recorded: {recorded:?}"
            );
        },
    )
    .await;
}

#[tokio::test]
async fn streamed_skip_abandons_the_turn_and_recovers() {
    with_gemini_cassette(
        "agent_run_streamed/streamed_skip_abandons_the_turn_and_recovers",
        |client| async move {
            let agent = GeminiAgent::new(
                client.completion(gemini::completion::GEMINI_2_5_FLASH),
                FORCE_TOOLS_PREAMBLE,
                &["add"],
                None,
            );
            let executable = policy(&["add"]);
            // The restricted first turn advertises no tool to the machine.
            let nothing_allowed = policy(&[]);
            const SKIP_REASON: &str = "The add tool is disabled for this request.";

            let mut run = AgentRun::new("What is 21 + 21? Use the add tool.").max_turns(3);
            let mut streamed_text = String::new();
            let mut skipped = false;

            let response = loop {
                match run.next_step().expect("run should advance") {
                    AgentRunStep::CallModel {
                        prompt,
                        history,
                        turn,
                    } => {
                        let (allowed, expect_skip) = if skipped {
                            (&executable, false)
                        } else {
                            (&nothing_allowed, true)
                        };
                        if skipped {
                            // The skipped call and its answer are in the request.
                            assert!(
                                history_has_assistant_tool_call(&history, "add"),
                                "turn {turn} history should include the skipped assistant turn: {history:?}"
                            );
                            // Gemini's wire supplies no tool-call id, and rig
                            // fabricates none: the synthetic result answers
                            // the call's minted handle.
                            let tool_result = project(run.messages())
                                .find_map(|item| match item {
                                    CommittedItem::ToolResult(result) => Some(result),
                                    _ => None,
                                })
                                .expect("a skipped call commits its synthetic tool result");
                            assert!(tool_result.call.is_local());
                            assert!(tool_result.call.provider().is_none());
                            assert!(
                                is_tool_result_user_message(&prompt),
                                "the prompt is the synthetic tool-results message: {prompt:?}"
                            );
                        }
                        let recovered = run_streamed_turn(
                            &agent,
                            &mut run,
                            prompt,
                            history,
                            allowed,
                            |invalid| {
                                assert!(expect_skip, "only the first turn restricts tools");
                                assert_eq!(invalid.tool_name, "add");
                                InvalidToolCallAction::skip(SKIP_REASON)
                            },
                            &mut streamed_text,
                        )
                        .await
                        .expect("the streamed turn should be accepted");
                        assert_eq!(recovered, expect_skip);
                        skipped = true;
                    }
                    AgentRunStep::CallTools { calls } => {
                        run.answer_all(execute_pending_calls(calls))
                            .expect("tool results should be accepted");
                    }
                    AgentRunStep::Done(response) => break response,
                }
            };

            assert!(skipped, "a call of the restricted first turn is skipped");
            assert_nonempty_response(&response.output());
            assert!(
                run.completion_calls().len() >= 2,
                "the skipped turn records its completion call"
            );
        },
    )
    .await;
}

#[derive(Clone)]
struct CancelOnToolCall;

impl AgentHook for CancelOnToolCall {
    async fn on_dispatch(
        &self,
        _ctx: &rig::agent::HookContext,
        event: DispatchEvent<'_>,
    ) -> DispatchAction {
        if event.tool_name().is_none() {
            return DispatchAction::Proceed;
        }
        DispatchAction::stop("cancelled by test hook")
    }
}

#[tokio::test]
async fn builtin_streaming_cancellation_history_includes_assistant_turn() {
    with_gemini_cassette(
        "agent_run_streamed/builtin_streaming_cancellation_history_includes_assistant_turn",
        |client| async move {
            let agent =
                rig::AgentBuilder::new(client.completion(gemini::completion::GEMINI_2_5_FLASH))
                    .preamble(FORCE_TOOLS_PREAMBLE)
                    .tool(Add)
                    .tool_choice(ToolChoice::Required)
                    .build();

            let mut stream = agent
                .prompt("What is 21 + 21? Use the add tool.")
                .add_hook(CancelOnToolCall)
                .max_turns(2)
                .stream();

            let mut prompt_error = None;
            let mut saw_final = false;
            while let Some(item) = stream.next().await {
                match item {
                    Ok(MultiTurnStreamItem::FinalResponse(_)) => saw_final = true,
                    Ok(_) => {}
                    Err(error) => {
                        prompt_error = Some(error);
                        break;
                    }
                }
            }
            assert!(
                !saw_final,
                "a cancelled run must not produce a final response"
            );

            let error = prompt_error.expect("the hook should cancel the run");
            validate_cancelled_failure(&error, "cancelled by test hook", "add")
                .expect("portable cancellation diagnostics should hold");
            let PromptError::Cancelled {
                chat_history,
                reason,
            } = error
            else {
                panic!("expected Cancelled");
            };
            assert!(
                reason.contains("cancelled by test hook"),
                "the hook reason must surface: {reason}"
            );
            // Mid-run cancellation history includes the already-recorded
            // assistant turn.
            assert!(
                history_has_assistant_tool_call(&chat_history, "add"),
                "cancellation history must include the recorded assistant turn: {chat_history:?}"
            );
        },
    )
    .await;
}

/// The one tool offered of the two the recorded reply calls.
struct LookupRecord;

impl rig::tool::Tool for LookupRecord {
    const NAME: &'static str = "lookup_record";
    type Error = MathError;
    type Args = serde_json::Value;
    type Output = String;

    fn description(&self) -> String {
        "Look up a record".to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({ "type": "object", "properties": { "record": { "type": "string" } } })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        _args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        Ok("looked up".to_owned())
    }
}

struct SkipInvalid;

impl AgentHook for SkipInvalid {
    async fn on_invalid_tool_call(
        &self,
        _ctx: &rig::agent::HookContext,
        context: &InvalidToolCallContext,
    ) -> Option<InvalidToolCallAction> {
        assert_eq!(context.tool_name, "reference_snapshot");
        Some(InvalidToolCallAction::skip("no snapshot today"))
    }
}

/// Gemini 3 signs only the first of parallel calls. When that call is
/// skipped, the next request returns the whole reply as Gemini sent it, its
/// signature included, and answers every call in order, streamed or not. The
/// replies are recorded; the event stream around them is written here.
#[tokio::test]
async fn a_skipped_signed_call_returns_the_whole_parallel_reply() {
    let cassette = include_str!(
        "../../../../fixtures/cassettes/gemini/history_survival_matrix/unary_image_tool_result.yaml"
    );
    let reply = |interaction| {
        rig::test_utils::raw_parity::recorded_reply(cassette, interaction)
            .expect("the interaction has a reply")
    };
    let (calls, answer) = (reply(1), reply(4));
    let recorded: serde_json::Value = serde_json::from_slice(&calls).expect("a JSON reply");
    let parts = &recorded["candidates"][0]["content"]["parts"];
    assert_eq!(parts.as_array().map(Vec::len), Some(3));
    assert!(parts[0]["thoughtSignature"].is_string());

    for streaming in [false, true] {
        let http = SequencedHttpClient::new([&calls, &answer].map(|body| {
            if streaming {
                let body = String::from_utf8_lossy(body);
                MockHttpResponse::success_typed(format!("data: {body}\n\n"), "text/event-stream")
            } else {
                MockHttpResponse::success(body.clone())
            }
        }));
        let agent = rig::AgentBuilder::new(
            gemini::GeminiConfig::new("test-key")
                .connect(http.clone())
                .completion(gemini::completion::GEMINI_3_FLASH_PREVIEW),
        )
        .tool(LookupRecord)
        .add_hook(SkipInvalid)
        .build();
        let run = agent.prompt("Look up both records.").max_turns(2);
        if streaming {
            let mut stream = run.stream();
            while let Some(item) = stream.next().await {
                item.expect("the skipped turn recovers");
            }
        } else {
            run.await.expect("the skipped turn recovers");
        }

        let requests = http.requests();
        assert_eq!(requests.len(), 2, "streaming: {streaming}");
        let sent: serde_json::Value =
            serde_json::from_slice(&requests[1].body).expect("a JSON request");
        assert_eq!(
            sent["contents"][1]["parts"], *parts,
            "streaming: {streaming}"
        );
        let answers = sent["contents"][2]["parts"].as_array().expect("answers");
        assert_eq!(answers.len(), 3, "streaming: {streaming}: {answers:?}");
        for (at, answer) in answers.iter().enumerate() {
            let (answer, call) = (&answer["functionResponse"], &parts[at]["functionCall"]);
            assert_eq!(answer["id"], call["id"], "streaming: {streaming}");
            assert_eq!(answer["name"], call["name"], "streaming: {streaming}");
            assert!(
                !answer.to_string().contains("looked up"),
                "a skip runs no call of its reply: {answer}"
            );
        }
        assert!(
            answers[0].to_string().contains("no snapshot today"),
            "streaming: {streaming}: {answers:?}"
        );
    }
}
