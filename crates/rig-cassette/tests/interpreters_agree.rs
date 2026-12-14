//! Two interpreters of the agent program agree (Swierstra: any two
//! interpreters of one syntax tree must). The bus-driven engine
//! (`Agent::prompt`) and a hand driver of `AgentRun::next_step` (the shape
//! of `tests/fixtures/agent_run_stepper`) run the same scripted model and
//! the same tools **over the same bus keys**, and produce the same sequence
//! of effects — every request and every outcome as data, in order, not
//! only families and names — and the same answer. Stated as a proptest
//! property over generated scripts, tool concurrency and serial serving;
//! shrinking yields the smallest disagreeing script, and there is none.
//!
//! Strategy size: one to four turns, each either text or one to three tool
//! calls from a fixed set of two tools, always ending in text; 256 cases by
//! default, under a second.

use rig_cassette::agent::AgentReplayExt;
use std::time::Duration;

use proptest::prelude::*;
use rig_agent::handlers::Handle;
use rig_agent::{
    AgentBuilder,
    run::{
        AgentRun, AgentRunStep, ModelTurn, PendingToolCall, PreparedRequest, RunSpec,
        prepare_request,
    },
    tool::{Tool, ToolContext, ToolExecutionError},
};
use rig_cassette::effect_log::EffectLogRecorder;
use rig_core::Model;
use rig_core::{
    completion::CompletionRequest,
    effect::{EffectKind, EffectRecord, ToolCallRequest},
    test_utils::{MockRuntime, MockScript, MockTurn},
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
struct Args {
    n: u64,
}

macro_rules! tool {
    ($name:ident, $wire:literal) => {
        #[derive(Clone, Default)]
        struct $name;

        impl Tool for $name {
            const NAME: &'static str = $wire;
            type Args = Args;
            type Output = String;
            type Error = ToolExecutionError;

            fn description(&self) -> String {
                concat!($wire, " answers deterministically").into()
            }

            fn parameters(&self) -> serde_json::Value {
                json!({"type": "object", "properties": {"n": {"type": "integer"}}})
            }

            async fn call(
                &self,
                _context: &mut ToolContext,
                args: Args,
            ) -> Result<String, Self::Error> {
                Ok(format!("{}:{}", $wire, args.n))
            }
        }
    };
}

tool!(Alpha, "alpha");
tool!(Beta, "beta");

/// One model turn of a generated script.
#[derive(Debug, Clone)]
enum Turn {
    Text(String),
    /// Tool calls by (tool index, argument).
    Calls(Vec<(u8, u64)>),
}

#[derive(Debug, Clone)]
struct Case {
    turns: Vec<Turn>,
    tool_concurrency: usize,
}

fn case() -> impl Strategy<Value = Case> {
    let call = (0u8..2, 0u64..100);
    let turn = prop_oneof![
        "[a-z]{1,8}".prop_map(Turn::Text),
        prop::collection::vec(call, 1..=3).prop_map(Turn::Calls),
    ];
    (prop::collection::vec(turn, 0..=3), "[a-z]{1,8}", 1usize..=2).prop_map(
        |(mut turns, last, tool_concurrency)| {
            // A text turn ends the run, so only the final turn is text.
            turns.retain(|turn| matches!(turn, Turn::Calls(_)));
            turns.push(Turn::Text(last));
            Case {
                turns,
                tool_concurrency,
            }
        },
    )
}

fn tool_name(index: u8) -> &'static str {
    if index == 0 { "alpha" } else { "beta" }
}

fn model_for(case: &Case) -> Model<MockScript, MockRuntime> {
    let mut id = 0;
    Model::from_turns(case.turns.iter().map(|turn| match turn {
        Turn::Text(text) => MockTurn::text(text.clone()),
        Turn::Calls(calls) => MockTurn::from_contents(calls.iter().map(|(tool, n)| {
            id += 1;
            rig_core::message::AssistantContent::ToolCall(rig_core::message::ToolCall::from_wire(
                format!("tc-{id}"),
                rig_core::message::ToolFunction::new(
                    rig_core::message::ToolName::new(tool_name(*tool).to_owned())
                        .expect("tool name"),
                    json!({"n": n}),
                ),
            ))
        })),
    }))
}

/// What one interpreter did: every effect it performed — the request as
/// data (the tool context is not on the wire since format 5) — and what it
/// got back, in the order it performed them.
fn trace_of<'a>(records: impl IntoIterator<Item = &'a EffectRecord>) -> Vec<(Value, Value)> {
    records
        .into_iter()
        .map(|record| {
            let kind = serde_json::to_value(&record.kind).expect("a kind serializes");
            let outcome = serde_json::to_value(&record.outcome).expect("an outcome serializes");
            (kind, outcome)
        })
        .collect()
}

async fn bus_interpreter(case: &Case) -> (String, Vec<(Value, Value)>) {
    let recorder = rig_cassette::effect_log::EffectLogRecorder::new();
    let agent = AgentBuilder::named_model("default", model_for(case))
        .tool(Alpha)
        .tool(Beta)
        .record_to(recorder.clone())
        .build();
    let response = tokio::time::timeout(
        Duration::from_secs(5),
        agent
            .prompt("go")
            .max_turns(case.turns.len())
            .tool_concurrency(case.tool_concurrency)
            .run(),
    )
    .await
    .expect("never hangs")
    .expect("the bus-driven run");
    let log = agent.stamp(recorder.take());
    assert!(
        log.iter().all(|record| matches!(
            record.kind,
            EffectKind::Completion { .. } | EffectKind::ToolCall { .. }
        )),
        "only completions and tool calls in this program"
    );
    (response.output(), trace_of(log.iter()))
}

async fn hand_interpreter(case: &Case) -> (String, Vec<(Value, Value)>) {
    // The same program's bus — the same keys, the same handlers — driven
    // by hand: the model and the tools are reached through typed views,
    // never called directly, so the record is the bus's, as the engine's is.
    let agent = AgentBuilder::named_model("default", model_for(case))
        .tool(Alpha)
        .tool(Beta)
        .build();
    let model_key = agent.model_key().clone();
    let handlers = agent.handlers().clone();
    let recorder = EffectLogRecorder::new();
    handlers.record_to(recorder.clone());
    let model: Handle<CompletionRequest> = handlers.bind(&model_key).expect("the model");
    let catalog = agent.tool_server_handle().snapshot();
    let tool_handle = |name: &str| -> Handle<ToolCallRequest> {
        let key = handlers
            .keys()
            .into_iter()
            .find(|key| key.as_str().contains(&format!("/tool:{name}#")))
            .expect("the tool is published");
        handlers.handle(&key).expect("a tool")
    };
    let spec = RunSpec {
        max_turns: Some(case.turns.len()),
        ..RunSpec::new()
    };
    let mut run = AgentRun::from_spec(&spec, "go", None);
    let output = loop {
        match run.next_step().expect("a step") {
            AgentRunStep::CallModel {
                prompt,
                history,
                turn,
            } => {
                let PreparedRequest {
                    request, policy, ..
                } = prepare_request(
                    &spec,
                    &model.capabilities(),
                    prompt,
                    &history,
                    catalog.definitions(),
                    run.output_tool_name(),
                    None,
                )
                .expect("prepared");
                run.advertise_tools(turn, request.tools.clone());
                let response = tokio::time::timeout(Duration::from_secs(5), model.call(request))
                    .await
                    .expect("never hangs")
                    .expect("the model");
                run.model_response(ModelTurn::new(
                    response.head(),
                    response.choice,
                    response.usage,
                    policy,
                    response.raw,
                ))
                .expect("a model turn");
            }
            AgentRunStep::CallTools { calls } => {
                for call in calls {
                    let PendingToolCall::Execute(call) = call else {
                        panic!("an executable call: {call:?}");
                    };
                    let name = call.name().clone();
                    let answer = tokio::time::timeout(
                        Duration::from_secs(5),
                        tool_handle(&name).call(
                            name.clone(),
                            call.arguments().to_string(),
                            ToolContext::new(),
                        ),
                    )
                    .await
                    .expect("never hangs")
                    .expect("the tool");
                    run.answer(call.answer(answer.result))
                        .expect("tool results");
                }
            }
            AgentRunStep::Done(response) => break response.output(),
        }
    };
    drop((model, agent));
    let log = recorder.take();
    (output, trace_of(log.iter()))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn the_bus_engine_and_the_hand_driver_agree(case in case()) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");
        let (bus_output, bus_trace) = runtime.block_on(bus_interpreter(&case));
        let (hand_output, hand_trace) = runtime.block_on(hand_interpreter(&case));
        prop_assert_eq!(&bus_output, &hand_output, "the same answer");
        prop_assert_eq!(
            bus_trace.len(),
            hand_trace.len(),
            "the same number of effects"
        );
        for (index, (bus, hand)) in bus_trace.iter().zip(&hand_trace).enumerate() {
            prop_assert_eq!(&bus.0, &hand.0, "effect {} differs in its request", index);
            prop_assert_eq!(&bus.1, &hand.1, "effect {} differs in its outcome", index);
        }
    }
}
