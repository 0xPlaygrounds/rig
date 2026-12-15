use super::*;
use crate::test_utils::{MockAddTool, MockRuntime, MockScript, MockSubtractTool};
use rig_core::Model;

#[tokio::test]
async fn one_policy_applies_to_defaults_or_just_one_run() {
    fn budget<S>(settings: AgentSettings<S>, tokens: u64) -> AgentSettings<S> {
        settings
            .max_turns(1)
            .max_tokens(tokens)
            .without_temperature()
    }

    let model = Model::from_turns(["first", "second"].map(rig_core::test_utils::MockTurn::text));
    let agent = budget(AgentBuilder::new(model.clone()).temperature(0.3), 512).build();
    budget(agent.prompt("short").temperature(0.7), 32)
        .await
        .expect("override");
    agent.prompt("normal").await.expect("defaults");
    let requests = model.requests();
    let limits: Vec<_> = requests
        .iter()
        .map(|r| (r.max_tokens, r.temperature))
        .collect();
    assert_eq!(limits, [(Some(32), None), (Some(512), None)]);
}

/// Tools added through the builder join a shared registry at build, after
/// the ones it already holds.
#[test]
fn builder_tools_join_a_shared_registry() {
    let shared = ToolServer::new().tool(MockSubtractTool).run();
    let agent = AgentBuilder::new(Model::text("ok"))
        .tool(MockAddTool)
        .tool_server_handle(shared.clone())
        .build();
    assert_eq!(
        shared.snapshot().names().collect::<Vec<_>>(),
        ["subtract", "add"]
    );
    assert_eq!(agent.tool_server_handle().snapshot().names().count(), 2);
}

/// Hosted tools reach every request of a tool round trip, unary and
/// streaming, and encode into one `tools` array after the function tools.
#[tokio::test]
async fn provider_tools_join_function_tools_on_every_request() {
    use futures::StreamExt;
    use rig_core::completion::ProviderToolDefinition;
    use rig_core::providers::openai::OpenAIConfig;
    use rig_core::test_utils::{MockStreamEvent, MockTurn};
    use rig_core::wire::{Body, Mode, Wire};

    let unary = Model::from_turns([
        MockTurn::tool_call("c1", "add", serde_json::json!({"x": 1, "y": 2})),
        MockTurn::text("3"),
    ]);
    let streaming = Model::from_stream_turns([
        vec![
            MockStreamEvent::tool_call("c1", "add", serde_json::json!({"x": 1, "y": 2})),
            MockStreamEvent::final_response_with_total_tokens(1),
        ],
        vec![
            MockStreamEvent::text("3"),
            MockStreamEvent::final_response_with_total_tokens(1),
        ],
    ]);
    let agent = |model: Model<MockScript, MockRuntime>| {
        AgentBuilder::new(model)
            .tool(MockAddTool)
            .additional_params(serde_json::json!({"top_p": 0.5}))
            .provider_tool(ProviderToolDefinition::new("web_search"))
            .build()
    };
    agent(unary.clone())
        .prompt("add")
        .max_turns(2)
        .await
        .expect("the unary run answers");
    let mut stream = agent(streaming.clone()).prompt("add").max_turns(2).stream();
    while let Some(item) = stream.next().await {
        item.expect("the streaming run answers");
    }

    let wire = OpenAIConfig::new("key").chat("gpt-4o-mini");
    let requests = [
        unary
            .requests()
            .into_iter()
            .map(|r| (r, Mode::Unary))
            .collect::<Vec<_>>(),
        streaming
            .requests()
            .into_iter()
            .map(|r| (r, Mode::Streaming))
            .collect(),
    ]
    .concat();
    assert_eq!(requests.len(), 4);
    for (request, mode) in requests {
        let encoded = wire.encode(request, mode).expect("encodes").request;
        let Body::Bytes(bytes) = encoded.body() else {
            panic!("a JSON body");
        };
        let body: serde_json::Value = serde_json::from_slice(bytes).expect("JSON");
        let tools = body.get("tools").and_then(|tools| tools.as_array());
        let kinds: Vec<_> = tools
            .into_iter()
            .flatten()
            .map(|tool| tool.get("type").and_then(|kind| kind.as_str()))
            .collect();
        assert_eq!(kinds, [Some("function"), Some("web_search")]);
        assert_eq!(body.get("top_p"), Some(&serde_json::json!(0.5)));
    }
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct StructuredAnswer {
    #[allow(dead_code)]
    answer: String,
}

fn two_malformed_then_valid_output_turns() -> Model<MockScript, MockRuntime> {
    use rig_core::test_utils::MockTurn;
    Model::from_turns([
        MockTurn::tool_call("bad-1", "final_result", serde_json::json!({ "answer": 1 })),
        MockTurn::tool_call("bad-2", "final_result", serde_json::json!({ "answer": 2 })),
        MockTurn::tool_call(
            "good",
            "final_result",
            serde_json::json!({ "answer": "ok" }),
        ),
    ])
}

#[tokio::test]
async fn default_output_retry_budget_reprompts_once_then_fails() {
    let model = two_malformed_then_valid_output_turns();
    let error = AgentBuilder::new(model.clone())
        .output_schema::<StructuredAnswer>()
        .output_mode(crate::run::OutputMode::Tool)
        .build()
        .prompt("answer")
        .max_turns(5)
        .run()
        .await
        .expect_err("second schema miss exhausts default budget");

    assert!(
        matches!(
            error,
            crate::completion::PromptError::OutputSchemaMismatch { .. }
        ),
        "{error:?}"
    );
    assert_eq!(model.request_count(), 2);
}

#[tokio::test]
async fn max_output_retries_builder_configures_schema_reprompt_budget() {
    use rig_core::test_utils::MockTurn;

    let model = two_malformed_then_valid_output_turns();
    let response = AgentBuilder::new(model.clone())
        .output_schema::<StructuredAnswer>()
        .output_mode(crate::run::OutputMode::Tool)
        .max_output_retries(2)
        .build()
        .prompt("answer")
        .max_turns(5)
        .run()
        .await
        .expect("third attempt satisfies schema with budget=2");

    assert_eq!(model.request_count(), 3);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&response.output()).ok(),
        Some(serde_json::json!({ "answer": "ok" }))
    );

    // Three malformed attempts exhaust max_output_retries(2) after 3 requests.
    let exhausted = Model::from_turns([
        MockTurn::tool_call("bad-1", "final_result", serde_json::json!({ "answer": 1 })),
        MockTurn::tool_call("bad-2", "final_result", serde_json::json!({ "answer": 2 })),
        MockTurn::tool_call("bad-3", "final_result", serde_json::json!({ "answer": 3 })),
        MockTurn::tool_call(
            "good",
            "final_result",
            serde_json::json!({ "answer": "ok" }),
        ),
    ]);
    let error = AgentBuilder::new(exhausted.clone())
        .output_schema::<StructuredAnswer>()
        .output_mode(crate::run::OutputMode::Tool)
        .max_output_retries(2)
        .build()
        .prompt("answer")
        .max_turns(6)
        .run()
        .await
        .expect_err("third schema miss exhausts budget=2");
    assert!(
        matches!(
            error,
            crate::completion::PromptError::OutputSchemaMismatch { .. }
        ),
        "{error:?}"
    );
    assert_eq!(exhausted.request_count(), 3);
}
