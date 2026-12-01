use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use futures::StreamExt;
use serde_json::json;

use crate::{
    agent::{
        AgentBuilder, AgentHook, CompletionCallAction, CompletionCallEvent, DispatchAction,
        DispatchEvent, HookContext, ModelTurnAction, ModelTurnFinished, RetractOutcome,
        SteerOutcome, SteerReceipt, SteerTicket, SteeringError, SteeringHandle,
    },
    completion::{Message, PromptError},
    test_utils::{MockCompletionModel, MockStreamEvent, MockTurn},
};

/// Whether `message` is a user message holding a `text` part.
fn is_user_text(message: &Message, text: &str) -> bool {
    matches!(message, Message::User { content }
    if content.iter().any(|part| matches!(
        part,
        rig_core::message::UserContent::Text(t) if t.text == text
    )))
}

/// Steers `message` once, when the run's first model turn finishes.
#[derive(Clone)]
struct SteerAfterFirstTurn {
    steering: SteeringHandle,
    sent: Arc<AtomicBool>,
    message: &'static str,
}

impl SteerAfterFirstTurn {
    fn new(steering: SteeringHandle, message: &'static str) -> Self {
        Self {
            steering,
            sent: Arc::new(AtomicBool::new(false)),
            message,
        }
    }
}

impl AgentHook for SteerAfterFirstTurn {
    async fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        _event: ModelTurnFinished<'_>,
    ) -> ModelTurnAction {
        if !self.sent.swap(true, Ordering::SeqCst) {
            self.steering
                .steer(self.message)
                .expect("the run is still going");
        }
        ModelTurnAction::continue_run()
    }
}

#[tokio::test]
async fn steering_during_a_run_reaches_the_next_request_and_the_response() {
    let model = MockCompletionModel::from_turns([
        MockTurn::text("would have finished"),
        MockTurn::text("finished after steering"),
    ]);
    let agent = AgentBuilder::new(model.clone()).build();
    let runner = agent.prompt("start").max_turns(3);
    let steering = runner.steering_handle();

    let response = runner
        .add_hook(SteerAfterFirstTurn::new(
            steering.clone(),
            "not that file, use the other one",
        ))
        .run()
        .await
        .expect("the run continues with steering");

    assert_eq!(response.output(), "finished after steering");
    assert_eq!(model.request_count(), 2, "steering issues one more call");
    let requests = model.requests();
    let second = requests.get(1).expect("the steered request");
    assert!(
        second
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "not that file, use the other one")),
        "the steered request carries the message: {:?}",
        second.chat_history
    );
    assert!(
        response
            .messages
            .iter()
            .any(|message| is_user_text(message, "not that file, use the other one")),
        "a committed steer reaches the run's messages: {:?}",
        response.messages
    );
    assert_eq!(
        rig_core::conversation::pairing::validate(&response.messages),
        Ok(()),
        "a delivered steer leaves a canonical history: {:#?}",
        response.messages
    );
    assert!(
        steering.is_closed(),
        "a settled run closes its steering queue"
    );
    assert_eq!(
        steering.steer("too late"),
        Err(SteeringError::RunClosed),
        "late input is refused, not stranded"
    );
    assert_eq!(
        steering
            .take_receipts()
            .iter()
            .map(|receipt| receipt.outcome.clone())
            .collect::<Vec<_>>(),
        vec![SteerOutcome::Delivered { turn: 2 }],
        "the delivering call receipts the steer"
    );
}

#[tokio::test]
async fn steering_a_tool_result_is_refused_without_poisoning_the_run() {
    // A tool result is a user part no run may commit: it answers no tool
    // call, so the request that carried it would hold an unpaired
    // `tool_result` and the transcript it built would fail
    // `pairing::validate`. The handle refuses it before queueing, so the
    // run is unharmed and later steering still delivers.
    let model = MockCompletionModel::from_turns([
        MockTurn::text("first"),
        MockTurn::text("after steering"),
    ]);
    let agent = AgentBuilder::new(model.clone()).build();
    let runner = agent.prompt("start").max_turns(3);
    let steering = runner.steering_handle();

    let orphan = rig_core::message::UserContent::tool_result(
        rig_core::message::CallId::from_wire("call_1"),
        rig_core::message::ToolName::new("add").expect("tool name"),
        vec![rig_core::message::ToolResultContent::text("3")],
    );
    assert_eq!(
        steering.steer(orphan),
        Err(SteeringError::InvalidContent),
        "a tool result answers no call of the run, so it never queues"
    );
    assert!(
        steering.take_receipts().is_empty(),
        "a refused steer gets no receipt: it was never accepted"
    );
    let ticket = steering
        .steer("meanwhile, this steers")
        .expect("the queue is unaffected");

    let response = runner
        .run()
        .await
        .expect("the run is unharmed by the refusal");
    assert_eq!(response.output(), "after steering");
    let requests = model.requests();
    assert!(
        requests.iter().all(|request| {
            request.chat_history.iter().all(|message| {
                !matches!(
                    &**message,
                    Message::User { content } if content
                        .iter()
                        .any(|part| matches!(part, rig_core::message::UserContent::ToolResult(_)))
                )
            })
        }),
        "no request carries an unpaired tool result"
    );
    assert!(
        response
            .messages
            .iter()
            .any(|message| is_user_text(message, "meanwhile, this steers")),
        "the good steering still delivers: {:?}",
        response.messages
    );
    assert!(
        rig_core::conversation::pairing::validate(&response.messages).is_ok(),
        "the transcript the run produced is canonical: {:?}",
        response.messages
    );
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::Delivered { turn: 2 },
        }],
        "only the accepted steer is receipted"
    );
}

#[tokio::test]
async fn steering_at_a_spent_budget_settles_without_delivering() {
    // A runner-driven run that settles within its budget accepts the late
    // message but never delivers it: the run's copy is discarded with the
    // run, so it is in neither the response nor any reader; the sender
    // learns its fate from the receipt instead. Only a host driving
    // `AgentRun` itself keeps such steering readable.
    let model = MockCompletionModel::from_turns([MockTurn::text("first answer")]);
    let agent = AgentBuilder::new(model.clone()).build();

    // The default budget: one model call.
    let runner = agent.prompt("start");
    let steering = runner.steering_handle();
    let runner = runner.add_hook(SteerAfterFirstTurn::new(steering.clone(), "be precise"));

    let response = runner.run().await.expect("the run settles");
    assert_eq!(response.output(), "first answer");
    assert_eq!(
        model.request_count(),
        1,
        "the spent budget buys no second call"
    );
    assert!(
        !response
            .messages
            .iter()
            .any(|message| is_user_text(message, "be precise")),
        "the steered message is neither committed nor returned: {:?}",
        response.messages
    );
    assert!(
        steering.is_closed(),
        "the settled run closes its steering queue"
    );
    assert_eq!(
        steering.steer("too late"),
        Err(SteeringError::RunClosed),
        "the sender is refused rather than left waiting"
    );
    assert_eq!(
        steering
            .take_receipts()
            .iter()
            .map(|receipt| receipt.outcome.clone())
            .collect::<Vec<_>>(),
        vec![SteerOutcome::DroppedAtBudget],
        "the sender learns the fate of what it queued: the budget refused to buy the call"
    );
}

#[tokio::test]
async fn steering_reaches_the_next_request_on_the_streaming_surface() {
    let model = MockCompletionModel::from_stream_turns([
        vec![
            MockStreamEvent::text("would have finished"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("finished after steering"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let agent = AgentBuilder::new(model.clone()).build();
    let runner = agent.prompt("start").max_turns(3);
    let steering = runner.steering_handle();

    let mut stream = runner
        .add_hook(SteerAfterFirstTurn::new(
            steering.clone(),
            "check the tests",
        ))
        .stream();
    let mut response = None;
    while let Some(item) = stream.next().await {
        if let crate::agent::MultiTurnStreamItem::FinalResponse(final_response) =
            item.expect("the stream settles")
        {
            response = Some(final_response);
        }
    }

    let response = response.expect("the run completes");
    assert_eq!(response.output(), "finished after steering");
    assert_eq!(model.request_count(), 2);
    assert!(
        model
            .requests()
            .get(1)
            .expect("the steered request")
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "check the tests"))
    );
    assert!(steering.is_closed());
    assert_eq!(
        steering
            .take_receipts()
            .iter()
            .map(|receipt| receipt.outcome.clone())
            .collect::<Vec<_>>(),
        vec![SteerOutcome::Delivered { turn: 2 }],
        "the streaming surface receipts the delivery too"
    );
}

#[tokio::test]
async fn steering_reaches_the_next_request_on_the_channel_surface() {
    // The split surface drives the run on the future and reports events on
    // the feed: steering is the run's, so it delivers the same way.
    let model = MockCompletionModel::from_stream_turns([
        vec![
            MockStreamEvent::text("would have finished"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
        vec![
            MockStreamEvent::text("finished after steering"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let agent = AgentBuilder::new(model.clone()).build();
    let runner = agent.prompt("start").max_turns(3);
    let steering = runner.steering_handle();

    let (future, mut events) = runner
        .add_hook(SteerAfterFirstTurn::new(
            steering.clone(),
            "check the tests",
        ))
        .run_channel();
    let feed = async move { while events.next().await.is_some() {} };
    let (response, ()) = tokio::join!(future, feed);
    let response = response.expect("the split run settles");

    assert_eq!(response.output(), "finished after steering");
    assert!(
        model
            .requests()
            .get(1)
            .expect("the steered request")
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "check the tests")),
        "the steer reaches the request the channel-driven run issues"
    );
    assert!(steering.is_closed(), "the settled run closes the queue");
    assert_eq!(
        steering
            .take_receipts()
            .iter()
            .map(|receipt| receipt.outcome.clone())
            .collect::<Vec<_>>(),
        vec![SteerOutcome::Delivered { turn: 2 }],
        "the split surface receipts the delivery"
    );
}

#[tokio::test]
async fn steering_during_a_tool_batch_waits_for_the_batch() {
    let model = MockCompletionModel::from_turns([
        MockTurn::tool_call("call-1", "add", json!({"x": 1, "y": 2})),
        MockTurn::text("done after the batch"),
    ]);
    let agent = AgentBuilder::new(model.clone())
        .tool(crate::test_utils::MockAddTool)
        .build();
    let runner = agent.prompt("add something").max_turns(3);
    let steering = runner.steering_handle();

    // The steer lands while the batch runs, at the tool's dispatch.
    #[derive(Clone)]
    struct SteerAtToolDispatch {
        steering: SteeringHandle,
    }
    impl AgentHook for SteerAtToolDispatch {
        async fn on_dispatch(
            &self,
            _ctx: &HookContext,
            event: DispatchEvent<'_>,
        ) -> DispatchAction {
            if event.tool_name().is_some() {
                self.steering
                    .steer("also print the result")
                    .expect("the run is still going");
            }
            DispatchAction::proceed()
        }
    }

    let response = runner
        .add_hook(SteerAtToolDispatch {
            steering: steering.clone(),
        })
        .run()
        .await
        .expect("the run continues with steering");

    assert_eq!(response.output(), "done after the batch");
    let requests = model.requests();
    let second = requests.get(1).expect("the steered request");
    // The wire adapter may join adjacent user messages for providers that
    // need alternating roles, so the assertion is over parts in order: the
    // batch's result, then the steer.
    let parts: Vec<&rig_core::message::UserContent> = second
        .chat_history
        .iter()
        .filter_map(|message| match &**message {
            Message::User { content } => Some(content.iter().collect::<Vec<_>>()),
            _ => None,
        })
        .flatten()
        .collect();
    let result_at = parts
        .iter()
        .position(|part| matches!(part, rig_core::message::UserContent::ToolResult(_)))
        .expect("the batch's result");
    let steer_at = parts
        .iter()
        .position(|part| {
            matches!(
                part,
                rig_core::message::UserContent::Text(t) if t.text == "also print the result"
            )
        })
        .expect("the steer");
    assert!(
        result_at < steer_at,
        "the batch's results commit before the steer: {parts:?}"
    );
}

#[tokio::test]
async fn steering_waits_for_every_call_of_a_concurrent_batch() {
    // Two calls of one reply run side by side (and, ordered by footprint,
    // in the order they touch the same thing). A steer that lands during
    // the batch waits for all of it: both results commit before it.
    fn add_call(id: &str, x: i32, y: i32) -> rig_core::message::AssistantContent {
        let name = rig_core::message::ToolName::new("add").expect("a valid tool name");
        rig_core::message::AssistantContent::ToolCall(rig_core::message::ToolCall::from_wire(
            id,
            rig_core::message::ToolFunction::new(name, json!({"x": x, "y": y})),
        ))
    }

    let model = MockCompletionModel::from_turns([
        MockTurn::from_contents([add_call("call-1", 1, 2), add_call("call-2", 3, 4)]),
        MockTurn::text("done after both"),
    ]);
    let agent = AgentBuilder::new(model.clone())
        .tool(crate::test_utils::MockAddTool)
        .build();
    let runner = agent.prompt("add both").max_turns(3);
    let steering = runner.steering_handle();

    #[derive(Clone)]
    struct SteerOnce {
        steering: SteeringHandle,
        sent: Arc<AtomicBool>,
    }
    impl AgentHook for SteerOnce {
        async fn on_dispatch(
            &self,
            _ctx: &HookContext,
            event: DispatchEvent<'_>,
        ) -> DispatchAction {
            if event.tool_name().is_some() && !self.sent.swap(true, Ordering::SeqCst) {
                self.steering
                    .steer("both, then this")
                    .expect("the run is still going");
            }
            DispatchAction::proceed()
        }
    }

    let response = runner
        .tool_concurrency(2)
        .ordered_by_footprint(true)
        .add_hook(SteerOnce {
            steering: steering.clone(),
            sent: Arc::new(AtomicBool::new(false)),
        })
        .run()
        .await
        .expect("the run continues with steering");

    assert_eq!(response.output(), "done after both");
    assert_eq!(
        rig_core::conversation::pairing::validate(&response.messages),
        Ok(()),
        "a steer delivered after a batch leaves a canonical history: {:#?}",
        response.messages
    );
    let requests = model.requests();
    let second = requests.get(1).expect("the steered request");
    let parts: Vec<&rig_core::message::UserContent> = second
        .chat_history
        .iter()
        .filter_map(|message| match &**message {
            Message::User { content } => Some(content.iter().collect::<Vec<_>>()),
            _ => None,
        })
        .flatten()
        .collect();
    let results: Vec<usize> = parts
        .iter()
        .enumerate()
        .filter(|(_, part)| matches!(part, rig_core::message::UserContent::ToolResult(_)))
        .map(|(at, _)| at)
        .collect();
    let steer_at = parts
        .iter()
        .position(|part| {
            matches!(part, rig_core::message::UserContent::Text(text)
                if text.text == "both, then this")
        })
        .expect("the steer");
    assert_eq!(results.len(), 2, "both results commit: {parts:?}");
    assert!(
        results.iter().all(|at| *at < steer_at),
        "every result of the batch commits before the steer: {parts:?}"
    );
    assert_eq!(
        steering
            .take_receipts()
            .iter()
            .map(|receipt| receipt.outcome.clone())
            .collect::<Vec<_>>(),
        vec![SteerOutcome::Delivered { turn: 2 }],
        "one call answers the steer, after the whole batch"
    );
}

#[tokio::test]
async fn a_call_cut_off_at_the_output_limit_never_runs_and_its_steer_answers() {
    // The reply reaches the output limit inside a call: the call is
    // answered as cut off rather than run, and the steer waiting behind it
    // commits at the call that answers.
    let cut = vec![
        MockStreamEvent::tool_call_name_delta("call-1", "add"),
        MockStreamEvent::tool_call_arguments_delta("call-1", r#"{"x": 1, "y":"#),
        MockStreamEvent::FinalResponse(rig_core::operation::Finish {
            reason: Some(rig_core::completion::FinishReason::Length),
            ..crate::test_utils::mock_final(rig_core::completion::Usage::default())
        }),
    ];
    let model = MockCompletionModel::from_stream_turns([
        cut,
        vec![
            MockStreamEvent::text("sent less"),
            MockStreamEvent::final_response_with_default_usage(),
        ],
    ]);
    let agent = AgentBuilder::new(model.clone())
        .tool(crate::test_utils::MockAddTool)
        .build();
    let runner = agent.prompt("add").max_turns(3);
    let steering = runner.steering_handle();
    let ticket = steering.steer("send less").expect("an open queue accepts");

    let mut stream = runner.stream();
    let mut response = None;
    while let Some(item) = stream.next().await {
        if let crate::agent::MultiTurnStreamItem::FinalResponse(final_response) =
            item.expect("the stream settles")
        {
            response = Some(final_response);
        }
    }
    assert_eq!(
        response.expect("the run completes").output(),
        "sent less",
        "the model answers after the cut-off call"
    );

    let requests = model.requests();
    let second = requests.get(1).expect("the steered request");
    let parts: Vec<&rig_core::message::UserContent> = second
        .chat_history
        .iter()
        .filter_map(|message| match &**message {
            Message::User { content } => Some(content.iter().collect::<Vec<_>>()),
            _ => None,
        })
        .flatten()
        .collect();
    let answer_at = parts
        .iter()
        .position(|part| {
            matches!(part, rig_core::message::UserContent::ToolResult(result)
                if result.content.iter().any(|content| matches!(content,
                    rig_core::message::ToolResultContent::Text(text)
                        if text.text.starts_with("Not run:"))))
        })
        .expect("the cut-off call is answered as never run");
    let steer_at = parts
        .iter()
        .position(|part| {
            matches!(part, rig_core::message::UserContent::Text(text) if text.text == "send less")
        })
        .expect("the steer");
    assert!(
        answer_at < steer_at,
        "the cut-off answer commits before the steer: {parts:?}"
    );
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::Delivered { turn: 2 },
        }],
        "the call that follows the cut-off one answers the steer"
    );
}

#[tokio::test]
async fn concurrent_runs_do_not_share_steering() {
    let model = MockCompletionModel::from_turns([
        MockTurn::text("answer"),
        MockTurn::text("answer"),
        MockTurn::text("answer"),
    ]);
    let agent = AgentBuilder::new(model.clone()).build();

    let steered = agent.prompt("steered run").max_turns(3);
    let steering = steered.steering_handle();
    steering.steer("only for this run").expect("an open queue");

    let plain = agent.prompt("plain run").max_turns(1);
    let response = plain.run().await.expect("the plain run finishes");

    assert_eq!(response.output(), "answer");
    assert_eq!(model.request_count(), 1);
    assert!(
        !model.requests()[0]
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "only for this run")),
        "one run's steering never enters another's request"
    );

    // The steered run keeps its message until its own first turn commits.
    let response = steered.max_turns(3).run().await.expect("the run finishes");
    assert_eq!(response.output(), "answer");
    assert_eq!(model.request_count(), 3);
    assert!(
        model
            .requests()
            .get(2)
            .expect("the steered request")
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "only for this run")),
        "the steered run delivers what was queued for it"
    );
}

#[tokio::test]
async fn a_failed_run_refuses_steering() {
    #[derive(Clone)]
    struct StopAtFirstCompletion;
    impl AgentHook for StopAtFirstCompletion {
        async fn on_dispatch(
            &self,
            _ctx: &HookContext,
            event: DispatchEvent<'_>,
        ) -> DispatchAction {
            if matches!(event.kind, rig_core::effect::EffectKind::Completion { .. }) {
                return DispatchAction::stop("stopped before the provider");
            }
            DispatchAction::proceed()
        }
    }

    let model = MockCompletionModel::text("never reached");
    let agent = AgentBuilder::new(model).build();
    let runner = agent.prompt("start").add_hook(StopAtFirstCompletion);
    let steering = runner.steering_handle();

    let error = runner.run().await.expect_err("the hook stops the run");
    assert_eq!(
        steering.steer("too late"),
        Err(SteeringError::RunClosed),
        "a failed run refuses steering: {error:?}"
    );
}

#[tokio::test]
async fn an_abandoned_stream_refuses_steering() {
    let model = MockCompletionModel::text("answer");
    let agent = AgentBuilder::new(model).build();
    let runner = agent.prompt("start");
    let steering = runner.steering_handle();
    let ticket = steering
        .steer("queued, never answered")
        .expect("an open queue accepts");

    let stream = runner.stream();
    drop(stream);

    assert_eq!(
        steering.steer("too late"),
        Err(SteeringError::RunClosed),
        "dropping an unpolled stream closes its run's queue"
    );
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAbandoned,
        }],
        "the sender learns the run was abandoned with its message"
    );
}

#[tokio::test]
async fn a_run_abandoned_mid_batch_receipts_its_steer_abandoned() {
    // A tool that never finishes keeps the run inside the batch, so a
    // message steered there waits in the queue, never drained. Dropping the
    // stream abandons the run with the message unanswered, which is
    // abandonment, not cancellation.
    #[derive(serde::Deserialize)]
    struct NoArgs {}

    struct Hang;

    impl crate::tool::Tool for Hang {
        const NAME: &'static str = "hang";
        type Error = crate::test_utils::MockToolError;
        type Args = NoArgs;
        type Output = String;

        fn description(&self) -> String {
            "Never finish".to_owned()
        }

        fn parameters(&self) -> serde_json::Value {
            json!({"type": "object", "properties": {}})
        }

        async fn call(
            &self,
            _context: &mut crate::tool::ToolContext,
            _args: Self::Args,
        ) -> Result<Self::Output, Self::Error> {
            std::future::pending::<()>().await;
            Ok(String::new())
        }
    }

    let model = MockCompletionModel::from_turns([MockTurn::tool_call("call-1", "hang", json!({}))]);
    let agent = AgentBuilder::new(model).tool(Hang).build();
    let runner = agent.prompt("hang until dropped").max_turns(3);
    let steering = runner.steering_handle();

    let mut stream = Box::pin(runner.stream());
    let mut in_the_batch = false;
    for _ in 0..64 {
        match futures::poll!(stream.as_mut().next()) {
            std::task::Poll::Pending => {
                in_the_batch = true;
                break;
            }
            std::task::Poll::Ready(Some(_)) => {}
            std::task::Poll::Ready(None) => break,
        }
    }
    assert!(in_the_batch, "the run reached the tool that never finishes");

    let ticket = steering
        .steer("steered mid-batch")
        .expect("the run is still going");
    drop(stream);

    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAbandoned,
        }],
        "an abandoned run was neither cancelled nor failed"
    );
}

#[tokio::test]
async fn a_memory_save_failure_after_settlement_leaves_the_receipts_alone() {
    // The run settles at its budget and receipts the waiting steer as
    // budget-refused; the save that follows fails. A closed queue takes
    // nothing back, so the sender keeps the one receipt it had.
    #[derive(Clone, Default)]
    struct FullDisk(rig_memory::MemoryStore);

    impl rig_memory::AsyncStore for FullDisk {
        async fn read_log_async(&self, name: &str) -> std::io::Result<Vec<u8>> {
            rig_memory::AsyncStore::read_log_async(&self.0, name).await
        }

        async fn append_log_async(
            &self,
            _name: &str,
            _len: u64,
            _bytes: &[u8],
        ) -> Result<(), rig_memory::LogWriteError> {
            Err(std::io::Error::other("the database is full").into())
        }

        async fn replace_log_async(
            &self,
            name: &str,
            len: u64,
            bytes: &[u8],
        ) -> Result<(), rig_memory::LogWriteError> {
            rig_memory::AsyncStore::replace_log_async(&self.0, name, len, bytes).await
        }

        async fn read_file_async(&self, name: &str) -> std::io::Result<Vec<u8>> {
            rig_memory::AsyncStore::read_file_async(&self.0, name).await
        }

        async fn write_file_async(&self, name: &str, bytes: &[u8]) -> std::io::Result<()> {
            rig_memory::AsyncStore::write_file_async(&self.0, name, bytes).await
        }
    }

    let model = MockCompletionModel::text("the answer");
    let agent = AgentBuilder::new(model).memory(FullDisk::default()).build();
    // The default single-call budget is the prompt's own, so the steer it
    // accepts can never be answered.
    let runner = agent.prompt("start");
    let steering = runner.steering_handle();
    let ticket = steering
        .steer("too late for this run")
        .expect("an open queue accepts");

    let error = runner.run().await.expect_err("the save fails");
    assert!(
        matches!(error, PromptError::Memory { .. }),
        "the run failed its save: {error:?}"
    );
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAtBudget,
        }],
        "a closed queue resolves nothing new, so the receipt stands"
    );
    assert!(steering.is_closed());
}

#[tokio::test]
async fn runner_clones_steer_their_own_runs() {
    let model = MockCompletionModel::from_turns([
        MockTurn::text("clone's answer"),
        MockTurn::text("original's answer"),
        MockTurn::text("delivered"),
    ]);
    let agent = AgentBuilder::new(model.clone()).build();

    let runner = agent.prompt("original run").max_turns(2);
    let steering = runner.steering_handle();
    let clone = runner.clone();
    steering
        .steer("only for the original")
        .expect("an open queue");

    let clone_had = model.request_count();
    let response = clone.max_turns(1).run().await.expect("the clone runs");
    assert_eq!(response.output(), "clone's answer");
    assert_eq!(model.request_count(), clone_had + 1);
    assert!(
        !model.requests()[clone_had]
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "only for the original")),
        "the clone's run never consumes another runner's steering"
    );
    assert!(
        !steering.is_closed(),
        "the clone's settlement leaves the original's queue open"
    );

    let response = runner.max_turns(2).run().await.expect("the original runs");
    assert_eq!(response.output(), "delivered");
    assert_eq!(
        model.request_count(),
        3,
        "one clone call, two original calls"
    );
    assert!(
        model
            .requests()
            .get(2)
            .expect("the steered request")
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "only for the original")),
        "the original's run delivers what its handle queued"
    );
}

#[tokio::test]
async fn typed_retry_attempts_share_the_run_s_steering() {
    // A typed run's retries drive the same run through clones that share
    // its steering queue, where a public clone mints a fresh one.
    let model = MockCompletionModel::from_turns([
        MockTurn::text("first answer"),
        MockTurn::text("answered precisely"),
    ]);
    let agent = AgentBuilder::new(model.clone()).build();

    let runner = agent.prompt("start").max_turns(2);
    let steering = runner.steering_handle();
    let attempt = runner.clone_for_attempt();
    steering.steer("be precise").expect("an open queue");

    let response = attempt.run().await.expect("the attempt runs");
    assert_eq!(response.output(), "answered precisely");
    assert!(
        model
            .requests()
            .get(1)
            .expect("the steered request")
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "be precise")),
        "the attempt delivers what the run's handle queued"
    );
    assert!(steering.is_closed(), "the settled attempt closes the queue");
}

#[tokio::test]
async fn a_failed_attempt_leaves_its_shared_queue_open_for_the_retry() {
    // A typed run retries attempts over a shared steering queue: steering
    // held while an attempt fails must reach the attempt that succeeds.
    #[derive(Clone)]
    struct StopTheFirstCompletion {
        stopped: Arc<std::sync::atomic::AtomicBool>,
    }
    impl AgentHook for StopTheFirstCompletion {
        async fn on_dispatch(
            &self,
            _ctx: &HookContext,
            event: DispatchEvent<'_>,
        ) -> DispatchAction {
            if matches!(event.kind, rig_core::effect::EffectKind::Completion { .. })
                && !self.stopped.swap(true, std::sync::atomic::Ordering::SeqCst)
            {
                return DispatchAction::stop("stopped before the provider");
            }
            DispatchAction::proceed()
        }
    }

    let model = MockCompletionModel::from_turns([
        MockTurn::text("first answer"),
        MockTurn::text("answered precisely"),
    ]);
    let agent = AgentBuilder::new(model.clone()).build();

    let runner = agent.prompt("start").max_turns(3);
    let steering = runner.steering_handle();
    let steering_ticket = steering.steer("be precise").expect("an open queue accepts");
    let failing = runner.clone_for_attempt();

    failing
        .add_hook(StopTheFirstCompletion {
            stopped: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
        .run()
        .await
        .expect_err("the first attempt is stopped");

    assert!(
        !steering.is_closed(),
        "a failed attempt of a shared queue leaves it open"
    );
    assert_eq!(
        steering.take_receipts(),
        Vec::<SteerReceipt>::new(),
        "the failed attempt resolves nothing the retry may still answer"
    );

    let response = runner
        .clone_for_attempt()
        .run()
        .await
        .expect("the retrying attempt runs");
    assert_eq!(response.output(), "answered precisely");
    assert!(
        model
            .requests()
            .get(1)
            .expect("the steered request")
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "be precise")),
        "the retry delivers what the failed attempt held"
    );
    assert!(
        steering.is_closed(),
        "the successful retry settles the queue"
    );
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket: steering_ticket,
            outcome: SteerOutcome::Delivered { turn: 2 },
        }],
        "the retry resolves the message under the ticket its sender holds"
    );
}

#[tokio::test]
async fn steering_a_typed_run_reaches_the_attempt_that_retries() {
    // A typed run steers through the same public handle: the attempts that
    // retry share its queue, so steering a failed attempt did not answer
    // reaches the attempt that retries.
    #[derive(Clone)]
    struct StopTheFirstCompletion {
        stopped: Arc<AtomicBool>,
    }
    impl AgentHook for StopTheFirstCompletion {
        async fn on_dispatch(
            &self,
            _ctx: &HookContext,
            event: DispatchEvent<'_>,
        ) -> DispatchAction {
            if matches!(event.kind, rig_core::effect::EffectKind::Completion { .. })
                && !self.stopped.swap(true, Ordering::SeqCst)
            {
                return DispatchAction::stop("stopped before the provider");
            }
            DispatchAction::proceed()
        }
    }

    let model = MockCompletionModel::from_turns([
        MockTurn::text("\"first answer\""),
        MockTurn::text("\"answered precisely\""),
    ]);
    let agent = AgentBuilder::new(model.clone()).build();

    let typed = agent
        .prompt_typed::<String>("start")
        .max_turns(2)
        .retries(1)
        .add_hook(StopTheFirstCompletion {
            stopped: Arc::new(AtomicBool::new(false)),
        });
    let steering = typed.steering_handle();
    steering.steer("be precise").expect("an open queue accepts");

    let response = typed.await.expect("the retrying attempt parses its answer");
    assert_eq!(response.output, "answered precisely");
    assert!(
        model
            .requests()
            .get(1)
            .expect("the steered request")
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "be precise")),
        "the retry delivers what the failed attempt held"
    );
    assert!(steering.is_closed(), "the settled retry closes the queue");
}

#[tokio::test]
async fn resuming_a_failed_run_with_queued_steering_fails_at_the_drain() {
    // A serialized failed run that a host resumes with steering queued
    // refuses it at the engine's drain, instead of holding it silently.
    let mut failed = crate::run::AgentRun::new("start").max_turns(0);
    failed.next_step().expect_err("no call can be issued");
    let serialized = serde_json::to_string(&failed).expect("run serializes");
    let failed: crate::run::AgentRun = serde_json::from_str(&serialized).expect("run deserializes");

    let model = MockCompletionModel::text("unreached");
    let agent = AgentBuilder::new(model).build();
    let runner = agent.resume(failed);
    let steering = runner.steering_handle();
    steering.steer("late").expect("an open queue accepts");

    let error = runner
        .run()
        .await
        .expect_err("the failed run refuses steering");
    assert!(
        error
            .to_string()
            .contains("steer called on a run that has failed"),
        "the refusal names the steering drain: {error:?}"
    );
    assert!(steering.is_closed());
    assert_eq!(
        steering.steer("after the failure"),
        Err(SteeringError::RunClosed),
        "the sender that raced the failed run is refused, not left waiting"
    );
}

/// Steers `message` once, when the run's first model turn finishes,
/// recording the ticket it was queued under.
#[derive(Clone)]
struct SteerAndRecord {
    steering: SteeringHandle,
    sent: Arc<AtomicBool>,
    tickets: Arc<std::sync::Mutex<Vec<SteerTicket>>>,
    message: &'static str,
}

impl SteerAndRecord {
    fn new(
        steering: SteeringHandle,
        message: &'static str,
        tickets: Arc<std::sync::Mutex<Vec<SteerTicket>>>,
    ) -> Self {
        Self {
            steering,
            sent: Arc::new(AtomicBool::new(false)),
            tickets,
            message,
        }
    }
}

impl AgentHook for SteerAndRecord {
    async fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        _event: ModelTurnFinished<'_>,
    ) -> ModelTurnAction {
        if !self.sent.swap(true, Ordering::SeqCst) {
            let ticket = self
                .steering
                .steer(self.message)
                .expect("the run is still going");
            self.tickets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(ticket);
        }
        ModelTurnAction::continue_run()
    }
}

#[tokio::test]
async fn a_delivered_steer_receipts_the_ticket_and_the_turn() {
    let model = MockCompletionModel::from_turns([
        MockTurn::text("would have finished"),
        MockTurn::text("finished after steering"),
    ]);
    let agent = AgentBuilder::new(model).build();
    let runner = agent.prompt("start").max_turns(3);
    let steering = runner.steering_handle();
    let tickets = Arc::new(std::sync::Mutex::new(Vec::new()));

    let response = runner
        .add_hook(SteerAndRecord::new(
            steering.clone(),
            "not that file, use the other one",
            Arc::clone(&tickets),
        ))
        .run()
        .await
        .expect("the run continues with steering");

    assert_eq!(response.output(), "finished after steering");
    let ticket = tickets
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .expect("the hook steered once");
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::Delivered { turn: 2 },
        }],
        "the receipt names the ticket and the call that carried the message"
    );
    assert_eq!(
        steering.retract(ticket),
        RetractOutcome::Resolved,
        "a delivered ticket cannot be retracted"
    );
}

#[tokio::test]
async fn a_steer_committed_at_a_spent_budget_is_receipted_refused() {
    // The budget check that refuses the call still commits the steering,
    // so the error's history names what was asked, and the receipt says
    // the budget refused it, not that the run failed.
    let model = MockCompletionModel::from_turns([
        MockTurn::tool_call("call-1", "add", json!({"x": 1, "y": 2})),
        MockTurn::text("unreached"),
    ]);
    let agent = AgentBuilder::new(model)
        .tool(crate::test_utils::MockAddTool)
        .build();
    let runner = agent.prompt("add something").max_turns(1);
    let steering = runner.steering_handle();
    let ticket = steering
        .steer("while the tool runs")
        .expect("an open queue");

    let error = runner.run().await.expect_err("the budget is spent");
    assert!(
        matches!(error, PromptError::MaxTurns { .. }),
        "the refused call is a budget error: {error:?}"
    );
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedAtBudget,
        }],
        "the committed-but-refused steer is budget-refused, not run-failed"
    );
}

#[tokio::test]
async fn a_run_stopped_before_the_call_cannot_answer_its_steer() {
    // A hook stops the second call after the steering committed to it: the
    // run is cancelled, and the sender learns the steer was never answered.
    #[derive(Clone)]
    struct StopTheSecondCall;
    impl AgentHook for StopTheSecondCall {
        async fn on_completion_call(
            &self,
            _ctx: &HookContext,
            event: CompletionCallEvent<'_>,
        ) -> CompletionCallAction {
            if event.turn >= 2 {
                return CompletionCallAction::stop("stopped before the model");
            }
            CompletionCallAction::continue_run()
        }
    }

    let model = MockCompletionModel::from_turns([MockTurn::text("first answer")]);
    let agent = AgentBuilder::new(model).build();
    let runner = agent.prompt("start").max_turns(3);
    let steering = runner.steering_handle();
    let tickets = Arc::new(std::sync::Mutex::new(Vec::new()));

    let _error = runner
        .add_hook(SteerAndRecord::new(
            steering.clone(),
            "be precise",
            Arc::clone(&tickets),
        ))
        .add_hook(StopTheSecondCall)
        .run()
        .await
        .expect_err("the hook stops the run");

    let ticket = tickets
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .expect("the hook steered once");
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedRunCancelled,
        }],
        "a steer committed at a call a hook then stopped is cancelled"
    );
}

#[tokio::test]
async fn a_run_stopped_at_the_dispatch_gate_cannot_answer_its_steer() {
    // The same steer, stopped one hook later: the second call committed
    // it, and a hook stops that call at its dispatch gate, inside the model
    // step. The call was never issued, so the sender must learn the run
    // was cancelled without answering, the same receipt a stop at the
    // completion call reads, not `Delivered`.
    #[derive(Clone)]
    struct StopTheSecondDispatch;
    impl AgentHook for StopTheSecondDispatch {
        async fn on_dispatch(
            &self,
            _ctx: &HookContext,
            event: DispatchEvent<'_>,
        ) -> DispatchAction {
            if matches!(event.kind, rig_core::effect::EffectKind::Completion { .. })
                && event.turn >= 2
            {
                return DispatchAction::stop("stopped before the provider");
            }
            DispatchAction::proceed()
        }
    }

    let model = MockCompletionModel::from_turns([MockTurn::text("first answer")]);
    let agent = AgentBuilder::new(model).build();
    let runner = agent.prompt("start").max_turns(3);
    let steering = runner.steering_handle();
    let tickets = Arc::new(std::sync::Mutex::new(Vec::new()));

    let error = runner
        .add_hook(SteerAndRecord::new(
            steering.clone(),
            "be precise",
            Arc::clone(&tickets),
        ))
        .add_hook(StopTheSecondDispatch)
        .run()
        .await
        .expect_err("the hook stops the run");

    let ticket = tickets
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .expect("the hook steered once");
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedRunCancelled,
        }],
        "a call stopped at its dispatch gate was never issued, so its steer is cancelled"
    );
    assert!(
        matches!(error, PromptError::Cancelled { ref chat_history, .. }
            if chat_history.iter().any(|message| is_user_text(message, "be precise"))),
        "the committed steer stays in the cancelled run's history: {error:?}"
    );
}

#[tokio::test]
async fn a_call_issued_then_failed_at_the_provider_delivers_its_steer() {
    // The steer's answering call passes its dispatch gate and the provider
    // fails the turn: the call was issued, so the steer is delivered, and
    // the failure is the run's answer, not the steer's fate; the message
    // stays in the run's history even though this error carries none.
    let model = MockCompletionModel::from_turns([
        MockTurn::text("first answer"),
        MockTurn::from_contents(Vec::new()).with_finish_reason(
            rig_core::completion::FinishReason::Other("MALFORMED_FUNCTION_CALL".to_owned()),
        ),
    ]);
    let agent = AgentBuilder::new(model).build();
    let runner = agent.prompt("start").max_turns(3);
    let steering = runner.steering_handle();
    let tickets = Arc::new(std::sync::Mutex::new(Vec::new()));

    let error = runner
        .add_hook(SteerAndRecord::new(
            steering.clone(),
            "be precise",
            Arc::clone(&tickets),
        ))
        .run()
        .await
        .expect_err("the provider fails the steered turn");

    assert!(
        error.to_string().contains("MALFORMED_FUNCTION_CALL"),
        "the run fails at the provider, past the dispatch gate: {error}"
    );
    let ticket = tickets
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .expect("the hook steered once");
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::Delivered { turn: 2 },
        }],
        "the call carrying the steer was issued, so the steer is delivered"
    );
}

#[tokio::test]
async fn a_retracted_steer_never_reaches_the_model() {
    let model = MockCompletionModel::text("answer");
    let agent = AgentBuilder::new(model.clone()).build();
    let runner = agent.prompt("start");
    let steering = runner.steering_handle();
    let ticket = steering.steer("changed my mind").expect("an open queue");
    assert_eq!(
        steering.retract(ticket),
        RetractOutcome::Retracted,
        "a queued message retracts before the run takes it"
    );

    let response = runner.run().await.expect("the run settles");
    assert_eq!(response.output(), "answer");
    assert!(
        !model.requests()[0]
            .chat_history
            .iter()
            .any(|message| is_user_text(message, "changed my mind")),
        "the retracted message never reaches the model"
    );
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::Retracted,
        }],
        "the retraction is receipted exactly once"
    );
    assert_eq!(
        steering.retract(ticket),
        RetractOutcome::Resolved,
        "a retracted ticket cannot be retracted twice"
    );
}

#[tokio::test]
async fn a_typed_run_that_gives_up_receipts_its_steer_cancelled() {
    // Every attempt stopped before the provider: none answers the steer,
    // and giving up resolves it as cancelled, how the last attempt ended;
    // the last driver drop would otherwise read as a mid-flight
    // abandonment.
    #[derive(Clone)]
    struct StopEveryCompletion;
    impl AgentHook for StopEveryCompletion {
        async fn on_dispatch(
            &self,
            _ctx: &HookContext,
            event: DispatchEvent<'_>,
        ) -> DispatchAction {
            if matches!(event.kind, rig_core::effect::EffectKind::Completion { .. }) {
                return DispatchAction::stop("stopped before the provider");
            }
            DispatchAction::proceed()
        }
    }

    let model = MockCompletionModel::text("unreached");
    let agent = AgentBuilder::new(model).build();

    let typed = agent
        .prompt_typed::<String>("start")
        .max_turns(2)
        .retries(1)
        .add_hook(StopEveryCompletion);
    let steering = typed.steering_handle();
    let ticket = steering.steer("be precise").expect("an open queue accepts");

    typed
        .await
        .expect_err("every attempt is stopped before the provider");
    assert_eq!(
        steering.take_receipts(),
        vec![SteerReceipt {
            ticket,
            outcome: SteerOutcome::DroppedRunCancelled,
        }],
        "the run was cancelled for good: the sender learns to steer again"
    );
    assert!(steering.is_closed());
}

#[tokio::test]
async fn a_resumed_failed_run_without_steering_fails_for_its_own_reason() {
    // Nobody steered: the failure must be the misdrive `next_step`
    // reports, not the steering drain's refusal.
    let mut failed = crate::run::AgentRun::new("start").max_turns(0);
    failed.next_step().expect_err("no call can be issued");
    let serialized = serde_json::to_string(&failed).expect("run serializes");
    let failed: crate::run::AgentRun = serde_json::from_str(&serialized).expect("run deserializes");

    let model = MockCompletionModel::text("unreached");
    let agent = AgentBuilder::new(model).build();
    let runner = agent.resume(failed);

    let error = runner.run().await.expect_err("the failed run stays failed");
    assert!(
        error.to_string().contains("misdriven"),
        "the failure names the misdrive, not steering: {error:?}"
    );
    assert!(
        !error.to_string().contains("steer"),
        "a caller who never steered is not blamed for it: {error:?}"
    );
}
