//! A read-only Rig tool that turns a plain-words settlement need into the
//! exact Timotheia request that would express it.
//!
//! Timotheia (<https://timotheia.com>) is a non-custodial settlement layer
//! for agent-to-agent deals. Its public `GET /api/v1/resolve` endpoint maps
//! a need such as "pay 0xB 5 USDC, 0xC confirms, I can object 24h" to a
//! settlement block, the request body that creates it, and the fields still
//! missing. Resolving records nothing and moves no funds; creating the
//! deal stays with the agent's own wallet, outside this example.
//!
//! Run `cargo run -p timotheia_resolve_tool` to call the tool directly, no
//! model or API key needed. Pass `-- --agent` to let an OpenAI agent call
//! it instead; that mode requires `OPENAI_API_KEY`.

use anyhow::Result;
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::{DynamicTool, ToolExecutionError};

#[cfg(test)]
mod tests;

const RESOLVE_URL: &str = "https://api.timotheia.com/api/v1/resolve";

/// Arguments for the `timotheia_resolve` tool.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct ResolveArgs {
    /// The settlement need in plain words, naming payee, amount, asset and
    /// any condition, e.g. "pay 0xB 5 USDC, 0xC confirms, I can object 24h".
    need: String,
    /// Chain to resolve on, e.g. "base" or "robinhood". Optional; the API
    /// defaults when omitted.
    chain: Option<String>,
}

/// The fields of a resolve response this example surfaces to the model.
#[derive(Debug, serde::Deserialize, serde::Serialize)]
struct ResolveSummary {
    /// Whether the request is complete enough to create as-is.
    ready: bool,
    /// Settlement block the need mapped to, when one matched.
    #[serde(rename = "blockId")]
    block_id: Option<String>,
    /// Chain the answer resolved on.
    chain: Option<String>,
    /// Fields the caller still has to supply, by name.
    missing: Vec<String>,
    /// The exact request that would create the deal, placeholders included.
    request: Option<serde_json::Value>,
}

/// Raw resolve response; only the summarized fields are decoded.
#[derive(serde::Deserialize)]
struct ResolveResponse {
    ready: bool,
    #[serde(rename = "blockId")]
    block_id: Option<String>,
    chain: Option<String>,
    #[serde(default)]
    missing: Vec<MissingField>,
    request: Option<serde_json::Value>,
}

/// One entry of the response's `missing` list.
#[derive(serde::Deserialize)]
struct MissingField {
    field: String,
}

impl From<ResolveResponse> for ResolveSummary {
    fn from(response: ResolveResponse) -> Self {
        Self {
            ready: response.ready,
            block_id: response.block_id,
            chain: response.chain,
            missing: response.missing.into_iter().map(|m| m.field).collect(),
            request: response.request,
        }
    }
}

/// Query parameters for one resolve call, in request order.
fn resolve_query(args: &ResolveArgs) -> Vec<(&'static str, &str)> {
    let mut query = vec![("need", args.need.as_str())];
    if let Some(chain) = args.chain.as_deref() {
        query.push(("chain", chain));
    }
    query
}

/// Resolve one need against the public Timotheia API.
async fn resolve(args: ResolveArgs) -> std::result::Result<ResolveSummary, ToolExecutionError> {
    let response = reqwest::Client::new()
        .get(RESOLVE_URL)
        .query(&resolve_query(&args))
        .send()
        .await
        .map_err(|error| ToolExecutionError::network(error.to_string()))?;
    let status = response.status();
    if !status.is_success() {
        return Err(ToolExecutionError::other(format!(
            "Timotheia resolve answered {status}"
        )));
    }
    let parsed = response
        .json::<ResolveResponse>()
        .await
        .map_err(|error| ToolExecutionError::other(error.to_string()))?;
    Ok(ResolveSummary::from(parsed))
}

/// The example's one tool, ready to register on an agent.
fn timotheia_resolve_tool() -> Result<DynamicTool> {
    Ok(DynamicTool::typed(
        "timotheia_resolve",
        "Resolve a plain-words settlement need into the exact Timotheia \
         request that expresses it. Read-only: records nothing, moves no \
         funds, and reports which fields are still missing.",
        resolve,
    )?)
}

#[tokio::main]
async fn main() -> Result<()> {
    let need = "pay 0x2222222222222222222222222222222222222222 5 USDC, \
                0x3333333333333333333333333333333333333333 confirms, \
                I can object 24h";
    if std::env::args().any(|arg| arg == "--agent") {
        let response = OpenAI::from_env()?
            .completion(GPT_4O)
            .instruct(
                "You plan agent-to-agent settlement deals. Use the \
                 timotheia_resolve tool before answering, and report the \
                 block, chain and missing fields it returns.",
            )
            .tools([timotheia_resolve_tool()?])
            .max_tokens(1024)
            .max_turns(2)
            .prompt(format!("Plan this deal on Base: {need}"))
            .await?;
        println!("{response}");
    } else {
        let summary = resolve(ResolveArgs {
            need: need.to_owned(),
            chain: Some("base".to_owned()),
        })
        .await
        .map_err(anyhow::Error::msg)?;
        println!("{}", serde_json::to_string_pretty(&summary)?);
    }
    Ok(())
}
