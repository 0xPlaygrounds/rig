//! Demonstrates registering runtime-defined tools on an agent.
//! Requires `OPENAI_API_KEY`.
//! Run it to see the model use arithmetic tools instead of answering from scratch.

use anyhow::Result;
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};
use rig::tool::DynamicTool;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct OperationArgs {
    x: i32,
    y: i32,
}

#[tokio::main]
async fn main() -> Result<()> {
    let agent = AgentBuilder::new(OpenAI::from_env()?.completion(openai::GPT_4O))
        .preamble(
            "You are a calculator here to help the user perform arithmetic operations. \
             You must use the provided tools before answering.",
        )
        .tools([
            DynamicTool::typed("add", "Add x and y", |a: OperationArgs| async move {
                Ok(a.x + a.y)
            })?,
            DynamicTool::typed(
                "subtract",
                "Subtract y from x",
                |a: OperationArgs| async move { Ok(a.x - a.y) },
            )?,
        ])
        .max_tokens(1024)
        .default_max_turns(2)
        .build();

    let response = agent.prompt("Calculate 2 - 5.").await?.output();
    println!("{response}");

    Ok(())
}
