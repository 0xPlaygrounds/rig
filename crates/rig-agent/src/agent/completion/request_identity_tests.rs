//! Pins the exact request the futures driver hands the model for a scripted
//! tool turn — preamble, static context, a `CompletionCall` patch
//! (preamble/temperature/max_tokens/tool_choice/active_tools/
//! additional_params/extra_context), an output schema in Tool mode — so
//! `crate::run::prepare::prepare_request` cannot drift from what the agent sent before
//! request preparation moved into the protocol crate.

use super::*;
use crate::agent::{AgentBuilder, HookAction};
use crate::test_utils::harness::FnHook;
use crate::test_utils::{MockAddTool, MockRuntime, MockScript, MockSubtractTool, MockTurn};
use rig_core::Model;
use rig_core::completion::Document;
use rig_core::message::ToolChoice;
use serde_json::{Value, json};

fn golden_agent(model: Model<MockScript, MockRuntime>) -> Agent {
    AgentBuilder::new(model)
        .preamble("base preamble")
        .context("static context")
        .temperature(0.9)
        .max_tokens(64)
        .additional_params(json!({"base": 1, "shared": "agent"}))
        .tool(MockAddTool)
        .tool(MockSubtractTool)
        .output_schema_raw(
            serde_json::from_value(json!({
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"]
            }))
            .expect("valid schema"),
        )
        .add_hook(FnHook::on_completion_call(|_, _| {
            HookAction::Apply(
                RequestPatch::new()
                    .preamble("patched preamble")
                    .temperature(0.25)
                    .max_tokens(512)
                    .tool_choice(ToolChoice::Required)
                    .active_tools(["add"])
                    .additional_params(json!({"injected": true, "shared": "hook"}))
                    .context(Document {
                        id: "extra".into(),
                        text: "extra context".into(),
                        additional_props: Default::default(),
                    }),
            )
        }))
        .build()
}

fn expected_requests() -> Vec<Value> {
    let origin = json!({"api": "mock.script", "provider": "mock", "model": "mock-model"});
    let tools = json!([
        {
            "name": "add",
            "description": "Add x and y together",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "The first number to add"},
                    "y": {"type": "number", "description": "The second number to add"}
                },
                "required": ["x", "y"]
            }
        },
        {
            "name": "final_result",
            "description": "Call this tool exactly once with your final answer when you are done. Its arguments are the structured result and must satisfy the output schema.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"]
            }
        }
    ]);
    let request = |chat_history: Vec<Value>| {
        json!({
            "model": "mock-model",
            "chat_history": chat_history,
            "documents": [],
            "tools": tools,
            "temperature": 0.25,
            "max_tokens": 512,
            "tool_choice": "required",
            "additional_params": {"base": 1, "shared": "hook", "injected": true},
            "output_schema": null
        })
    };
    let mut history = vec![
        json!({
            "role": "system",
            "content": "patched preamble\n\nWhen you have gathered enough information to answer, call the `final_result` tool exactly once with your final answer. Its arguments are the structured result and must satisfy the required schema. Do not return the final answer as plain text."
        }),
        json!({
            "role": "user",
            "content": [
                {"type": "document", "data": {"type": "text", "value": "<file id: static_doc_0>\nstatic context\n</file>\n"}, "media_type": "txt"},
                {"type": "document", "data": {"type": "text", "value": "<file id: extra>\nextra context\n</file>\n"}, "media_type": "txt"},
                {"type": "text", "text": "add 2 and 3"}
            ]
        }),
    ];
    let turn1 = request(history.clone());
    history.extend([
        json!({
            "role": "assistant",
            "content": [{"type": "toolcall", "id": {"provider": "tc1"}, "function": {"name": "add", "arguments": {"x": 2, "y": 3}}}],
            "origin": origin,
            "stop": "tool_use"
        }),
        json!({
            "role": "user",
            "content": [{"type": "toolresult", "call": {"provider": "tc1"}, "name": "add", "content": [{"type": "json", "value": 5}]}]
        }),
    ]);
    let turn2 = request(history.clone());
    history.extend([
        json!({"role": "assistant", "content": [{"type": "text", "text": "done"}], "origin": origin, "stop": "stop"}),
        json!({"role": "user", "content": [{"type": "text", "text": "Provide your final answer by calling the `final_result` tool with the structured result as its arguments, not as plain text."}]}),
    ]);
    vec![turn1, turn2, request(history)]
}

#[tokio::test]
async fn scripted_tool_turn_requests_match_golden() {
    let model = Model::from_turns([
        MockTurn::tool_call("tc1", "add", json!({"x": 2, "y": 3})),
        MockTurn::text("done"),
    ]);
    let agent = golden_agent(model.clone());
    let _ = agent.prompt("add 2 and 3").max_turns(3).run().await;

    let requests: Vec<Value> = model
        .requests()
        .into_iter()
        .map(|request| serde_json::to_value(&request).expect("serializable request"))
        .collect();
    assert_eq!(
        requests.len(),
        3,
        "a tool turn, a plain-text turn that Tool mode re-prompts, and the retry"
    );

    for (turn, (actual, expected)) in requests.iter().zip(expected_requests()).enumerate() {
        assert_eq!(
            *actual,
            expected,
            "request for turn {} differs from golden:\n{}",
            turn + 1,
            serde_json::to_string_pretty(actual).unwrap_or_default()
        );
    }
}
