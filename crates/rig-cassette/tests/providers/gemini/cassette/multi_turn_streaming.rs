//! Migrated from `examples/multi_turn_streaming_gemini.rs`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures::StreamExt;
use rig::agent::MultiTurnStreamItem;
use rig::providers::gemini;
use rig::tool::Tool;
use schemars::{JsonSchema, schema_for};
use serde::Deserialize;

use crate::support::{
    MULTI_TURN_STREAMING_EXPECTED_RESULT, MULTI_TURN_STREAMING_PROMPT,
    assert_mentions_expected_number, assert_nonempty_response,
};

#[tokio::test]
async fn runner_driven_multi_turn_streaming_loop() {
    let add_calls = Arc::new(AtomicUsize::new(0));
    let subtract_calls = Arc::new(AtomicUsize::new(0));
    let multiply_calls = Arc::new(AtomicUsize::new(0));
    let divide_calls = Arc::new(AtomicUsize::new(0));

    super::super::support::with_gemini_cassette(
        "multi_turn_streaming/manual_multi_turn_streaming_loop",
        |client| async move {
            let agent =
                rig::AgentBuilder::new(client.completion(gemini::completion::GEMINI_2_5_FLASH))
                    .preamble("You must use tools to answer arithmetic prompts.")
                    .tool(Counted(Add, add_calls.clone()))
                    .tool(Counted(Subtract, subtract_calls.clone()))
                    .tool(Counted(Multiply, multiply_calls.clone()))
                    .tool(Counted(Divide, divide_calls.clone()))
                    .build();

            let mut stream = agent
                .prompt(MULTI_TURN_STREAMING_PROMPT)
                .max_turns(10)
                .stream();
            let mut response = None;
            while let Some(item) = stream.next().await {
                if let MultiTurnStreamItem::FinalResponse(final_response) =
                    item.expect("runner-driven multi-turn streaming should succeed")
                {
                    response = Some(final_response.output());
                }
            }
            let response = response.expect("stream should emit a final response");

            assert_nonempty_response(&response);
            assert!(
                response.trim().len() >= 30,
                "expected a substantial streamed response, got {response:?}"
            );
            assert_mentions_expected_number(&response, MULTI_TURN_STREAMING_EXPECTED_RESULT);
            assert!(
                add_calls.load(Ordering::SeqCst) >= 1,
                "add should be called"
            );
            assert!(
                subtract_calls.load(Ordering::SeqCst) >= 1,
                "subtract should be called"
            );
            assert!(
                multiply_calls.load(Ordering::SeqCst) >= 1,
                "multiply should be called"
            );
            assert!(
                divide_calls.load(Ordering::SeqCst) >= 1,
                "divide should be called"
            );
        },
    )
    .await;
}

#[derive(Deserialize, JsonSchema)]
struct OperationArgs {
    x: i32,
    y: i32,
}

#[derive(Debug, thiserror::Error)]
#[error("Math error")]
struct MathError;

/// One arithmetic operation the model can call.
trait Operation: Send + Sync {
    const NAME: &'static str;
    const DESCRIPTION: &'static str;

    fn apply(&self, x: i32, y: i32) -> i32;
}

struct Add;

impl Operation for Add {
    const NAME: &'static str = "add";
    const DESCRIPTION: &'static str = "Add x and y together";

    fn apply(&self, x: i32, y: i32) -> i32 {
        x + y
    }
}

struct Subtract;

impl Operation for Subtract {
    const NAME: &'static str = "subtract";
    const DESCRIPTION: &'static str = "Subtract y from x (i.e.: x - y)";

    fn apply(&self, x: i32, y: i32) -> i32 {
        x - y
    }
}

struct Multiply;

impl Operation for Multiply {
    const NAME: &'static str = "multiply";
    const DESCRIPTION: &'static str = "Compute the product of x and y (i.e.: x * y)";

    fn apply(&self, x: i32, y: i32) -> i32 {
        x * y
    }
}

struct Divide;

impl Operation for Divide {
    const NAME: &'static str = "divide";
    const DESCRIPTION: &'static str = "Compute the quotient of x and y.";

    fn apply(&self, x: i32, y: i32) -> i32 {
        x / y
    }
}

/// An operation as a tool that counts its calls.
struct Counted<O>(O, Arc<AtomicUsize>);

impl<O: Operation> Tool for Counted<O> {
    const NAME: &'static str = O::NAME;
    type Error = MathError;
    type Args = OperationArgs;
    type Output = i32;

    fn description(&self) -> String {
        O::DESCRIPTION.to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::to_value(schema_for!(OperationArgs)).expect("schema should serialize")
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let Self(operation, calls) = self;
        calls.fetch_add(1, Ordering::SeqCst);
        Ok(operation.apply(args.x, args.y))
    }
}
