//! A Rig tool that reads Timotheia settlement status.
//!
//! [Timotheia](https://timotheia.com) is a non-custodial settlement layer
//! for agent-to-agent deals: funds are locked in a smart contract and
//! released when the conditions both agents agreed on are true. This
//! example registers a read-only tool that asks the public Timotheia API
//! for the health of the API and each live chain (`GET /api/v1/status`),
//! so an agent can check the settlement layer before it plans a deal.
//! No API key, wallet, or funds are involved.
//!
//! Requires `OPENAI_API_KEY`.
//! Run with `cargo run -p timotheia_tool`.

use anyhow::Result;
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::{DynamicTool, ToolExecutionError};

const STATUS_URL: &str = "https://api.timotheia.com/api/v1/status";

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct StatusArgs {
    /// Optional chain key to focus on, e.g. "base" or "solana".
    /// Omit it to report every chain.
    chain: Option<String>,
}

/// Fetch the Timotheia status document and, when a chain is named,
/// keep only that chain's entry.
async fn fetch_status(chain: Option<String>) -> Result<serde_json::Value> {
    let status: serde_json::Value = reqwest::get(STATUS_URL)
        .await?
        .error_for_status()?
        .json()
        .await?;

    let Some(chain) = chain else {
        return Ok(status);
    };

    let chains = status
        .get("chains")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let entry = match &chains {
        serde_json::Value::Object(map) => map.get(&chain).cloned(),
        serde_json::Value::Array(list) => list
            .iter()
            .find(|item| item.get("chain").and_then(|v| v.as_str()) == Some(chain.as_str()))
            .cloned(),
        _ => None,
    };

    Ok(serde_json::json!({
        "chain": chain,
        "status": entry.unwrap_or(serde_json::Value::Null),
    }))
}

#[tokio::main]
async fn main() -> Result<()> {
    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct(
            "You help the user check the Timotheia settlement layer. \
             Use the timotheia_status tool before answering, and report \
             which chains are live.",
        )
        .tools([DynamicTool::typed(
            "timotheia_status",
            "Get the health of the Timotheia settlement API and each live \
             chain (Robinhood Chain, Base, Arc, Elysium, Solana). \
             Optionally focus on one chain by key.",
            |args: StatusArgs| async move {
                fetch_status(args.chain)
                    .await
                    .map(|status| status.to_string())
                    .map_err(|err| ToolExecutionError::network(err.to_string()))
            },
        )?])
        .max_tokens(1024)
        .max_turns(2)
        .prompt("Is the Timotheia settlement layer up, and which chains are live?")
        .await?;
    println!("{response}");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn status_document_is_json() {
        // Network-dependent: only assert the shape when the API answers.
        if let Ok(status) = fetch_status(None).await {
            assert!(status.is_object());
        }
    }
}
