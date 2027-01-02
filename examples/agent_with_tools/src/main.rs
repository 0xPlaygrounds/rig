//! Demonstrates registering runtime-defined tools on an agent.
//! Requires `OPENAI_API_KEY`.
//! Run it to see the model use arithmetic tools and a live HTTP status
//! tool instead of answering from scratch.

use anyhow::Result;
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::{DynamicTool, ToolExecutionError};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct StatusArgs {
    /// Optional chain key to focus on, e.g. "base" or "solana".
    chain: Option<String>,
}

/// Read the public Timotheia settlement status document
/// (`GET https://api.timotheia.com/api/v1/status`) and, when a chain is
/// named, keep only that chain's entry. Read-only: no key or wallet.
async fn timotheia_status(chain: Option<String>) -> Result<String, ToolExecutionError> {
    let status: serde_json::Value = reqwest::get("https://api.timotheia.com/api/v1/status")
        .await
        .map_err(|err| ToolExecutionError::network(err.to_string()))?
        .error_for_status()
        .map_err(|err| ToolExecutionError::network(err.to_string()))?
        .json()
        .await
        .map_err(|err| ToolExecutionError::network(err.to_string()))?;

    let Some(chain) = chain else {
        return Ok(status.to_string());
    };
    let entry = status
        .get("chains")
        .and_then(|chains| match chains {
            serde_json::Value::Object(map) => map.get(&chain).cloned(),
            serde_json::Value::Array(list) => list
                .iter()
                .find(|item| item.get("chain").and_then(|v| v.as_str()) == Some(chain.as_str()))
                .cloned(),
            _ => None,
        })
        .unwrap_or(serde_json::Value::Null);
    Ok(serde_json::json!({ "chain": chain, "status": entry }).to_string())
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct OperationArgs {
    x: i32,
    y: i32,
}

#[tokio::main]
async fn main() -> Result<()> {
    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct(
            "You help the user with arithmetic and with checking the Timotheia \
             settlement layer. You must use the provided tools before answering.",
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
            DynamicTool::typed(
                "timotheia_status",
                "Get the health of the Timotheia settlement API and each live chain. Optionally focus on one chain by key.",
                |a: StatusArgs| async move { timotheia_status(a.chain).await },
            )?,
        ])
        .max_tokens(1024)
        .max_turns(3)
        .prompt("Calculate 2 - 5, and check whether the Timotheia settlement layer is up.")
        .await?;
    println!("{response}");

    Ok(())
}
