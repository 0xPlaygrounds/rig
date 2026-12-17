use std::future::Future;

use rig::providers::cohere::wire::CohereConfig;
use rig::tool::Tool;
use rig_test_support::cassette_models::CohereModels;
use serde::{Deserialize, Serialize};

use crate::cassettes::CassetteSpec;
use crate::provider_support::run_cassette;
use crate::support::{MathError, OperationArgs};

pub(super) async fn with_cohere_cassette<F, Fut>(spec: impl Into<CassetteSpec>, test_body: F)
where
    F: FnOnce(CohereModels) -> Fut,
    Fut: Future<Output = ()>,
{
    run_cassette(
        "cohere",
        spec,
        "https://api.cohere.ai",
        true,
        |c| {
            CohereModels::new(
                CohereConfig::new(c.api_key("COHERE_API_KEY")).with_base_url(c.base_url()),
                rig_test_support::cassettes::local_http(),
            )
        },
        test_body,
    )
    .await;
}

// The shared `Adder`/`Subtract` fixtures advertise `"type": "number"` while
// deserializing into `i32`; Cohere follows that literally and emits
// `{"x":2.0,"y":5.0}`, which then fails to parse. These copies declare
// `"type": "integer"` instead.

#[derive(Deserialize, Serialize)]
pub(super) struct IntegerAdder;

impl Tool for IntegerAdder {
    const NAME: &'static str = "add";
    type Error = MathError;
    type Args = OperationArgs;
    type Output = i32;

    fn description(&self) -> String {
        "Add x and y together".to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "The first number to add"},
                "y": {"type": "integer", "description": "The second number to add"}
            },
            "required": ["x", "y"]
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        Ok(args.x + args.y)
    }
}

#[derive(Deserialize, Serialize)]
pub(super) struct IntegerSubtract;

impl Tool for IntegerSubtract {
    const NAME: &'static str = "subtract";
    type Error = MathError;
    type Args = OperationArgs;
    type Output = i32;

    fn description(&self) -> String {
        "Subtract y from x (i.e.: x - y)".to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "The number to subtract from"},
                "y": {"type": "integer", "description": "The number to subtract"}
            },
            "required": ["x", "y"]
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        Ok(args.x - args.y)
    }
}
