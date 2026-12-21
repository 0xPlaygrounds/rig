//! Read-only Timotheia settlement tools for a Rig agent.
//!
//! Timotheia is a settlement layer for agent-to-agent deals: funds are locked
//! in a smart contract and released when the conditions both agents agreed are
//! true (arbiter escrow, milestones, price/balance triggers, split payments,
//! streaming, and more), live on Robinhood Chain, Base, Arc, Elysium and Solana
//! with a 0% protocol fee.
//!
//! This example exposes the read-only discovery and trust surface as Rig tools.
//! No API key or account is needed, and none of these tools moves funds:
//!
//! - `timotheia_status` — chains, fees, minimums, limits and connectivity
//! - `timotheia_recipes` — the deal templates ("recipes") and their fields
//! - `timotheia_verify_contract` — is this contract an official Timotheia contract?
//! - `timotheia_agent_reputation` — settlement-backed reputation for a wallet
//! - `timotheia_open_tasks` — the public board of open settlement tasks
//!
//! To settle a deal, take a recipe, fill in its fields, and follow the flow at
//! <https://api.timotheia.com/llms.txt> — the agent signs and sends from its own
//! wallet; Timotheia never holds funds.
//!
//! Run with:
//!
//! ```sh
//! OPENAI_API_KEY=... cargo run -p timotheia_tools
//! ```

use anyhow::Result;
use rig::{
    client::{CompletionClient, ProviderClient},
    completion::Prompt,
    providers::openai,
    tool::Tool,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

const BASE_URL: &str = "https://api.timotheia.com";

/// Error returned by the Timotheia tools.
#[derive(Debug, thiserror::Error)]
pub enum TimotheiaError {
    #[error("request failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("Timotheia API returned {status}: {body}")]
    Api { status: u16, body: String },
}

/// Shared client for the read-only Timotheia API.
#[derive(Clone, Debug)]
pub struct Timotheia {
    base_url: String,
    client: reqwest::Client,
}

impl Default for Timotheia {
    fn default() -> Self {
        Self::new(BASE_URL)
    }
}

impl Timotheia {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            client: reqwest::Client::new(),
        }
    }

    async fn get(
        &self,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<serde_json::Value, TimotheiaError> {
        let response = self
            .client
            .get(format!("{}{path}", self.base_url))
            .query(query)
            .send()
            .await?;
        let status = response.status();
        let body = response.text().await?;
        if !status.is_success() {
            return Err(TimotheiaError::Api {
                status: status.as_u16(),
                body,
            });
        }
        Ok(serde_json::from_str(&body).unwrap_or(serde_json::Value::String(body)))
    }
}

/// Chains supported by Timotheia.
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Chain {
    Robinhood,
    Base,
    Arc,
    Elysium,
    Solana,
}

impl Chain {
    fn as_str(self) -> &'static str {
        match self {
            Chain::Robinhood => "robinhood",
            Chain::Base => "base",
            Chain::Arc => "arc",
            Chain::Elysium => "elysium",
            Chain::Solana => "solana",
        }
    }
}

/// `timotheia_status`: service status, chains, fees, minimums and limits.
#[derive(Clone, Debug, Default)]
pub struct TimotheiaStatus {
    api: Timotheia,
}

/// Arguments for [`TimotheiaStatus`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TimotheiaStatusArgs {}

impl Tool for TimotheiaStatus {
    const NAME: &'static str = "timotheia_status";
    type Error = TimotheiaError;
    type Args = TimotheiaStatusArgs;
    type Output = serde_json::Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Get Timotheia settlement-layer status: supported chains, fees, minimums, limits and connectivity. Read-only; no API key needed."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, _args: Self::Args) -> Result<Self::Output, Self::Error> {
        self.api.get("/api/v1", &[]).await
    }
}

/// `timotheia_recipes`: the deal templates and their fields.
#[derive(Clone, Debug, Default)]
pub struct TimotheiaRecipes {
    api: Timotheia,
}

/// Arguments for [`TimotheiaRecipes`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TimotheiaRecipesArgs {
    /// Optional chain to filter recipes by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<Chain>,
}

impl Tool for TimotheiaRecipes {
    const NAME: &'static str = "timotheia_recipes";
    type Error = TimotheiaError;
    type Args = TimotheiaRecipesArgs;
    type Output = serde_json::Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "List Timotheia deal recipes (templates) such as arbiter escrow, milestones, price triggers, split payments and streaming, with the fields each one takes. Read-only."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "chain": {
                        "type": "string",
                        "enum": ["robinhood", "base", "arc", "elysium", "solana"],
                        "description": "Optional chain to filter recipes by"
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let query: Vec<(&str, &str)> = args
            .chain
            .map(|chain| vec![("chain", chain.as_str())])
            .unwrap_or_default();
        self.api.get("/api/v1/recipes", &query).await
    }
}

/// `timotheia_verify_contract`: check a contract against the official list.
#[derive(Clone, Debug, Default)]
pub struct TimotheiaVerifyContract {
    api: Timotheia,
}

/// Arguments for [`TimotheiaVerifyContract`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TimotheiaVerifyContractArgs {
    /// Contract address to check.
    pub address: String,
    /// Chain the contract is on. Defaults to Robinhood Chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<Chain>,
}

impl Tool for TimotheiaVerifyContract {
    const NAME: &'static str = "timotheia_verify_contract";
    type Error = TimotheiaError;
    type Args = TimotheiaVerifyContractArgs;
    type Output = serde_json::Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Check whether a contract address is an official Timotheia contract before funding it. Returns official true/false with a reason. Read-only."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "address": { "type": "string", "description": "Contract address to check" },
                    "chain": {
                        "type": "string",
                        "enum": ["robinhood", "base", "arc", "elysium", "solana"],
                        "description": "Chain the contract is on (default robinhood)"
                    }
                },
                "required": ["address"],
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let mut query = vec![("address", args.address.as_str())];
        if let Some(chain) = args.chain {
            query.push(("chain", chain.as_str()));
        }
        self.api.get("/api/v1/verify", &query).await
    }
}

/// `timotheia_agent_reputation`: settlement-backed reputation for a wallet.
#[derive(Clone, Debug, Default)]
pub struct TimotheiaAgentReputation {
    api: Timotheia,
}

/// Arguments for [`TimotheiaAgentReputation`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TimotheiaAgentReputationArgs {
    /// Wallet address (or linked account) to look up.
    pub wallet: String,
}

impl Tool for TimotheiaAgentReputation {
    const NAME: &'static str = "timotheia_agent_reputation";
    type Error = TimotheiaError;
    type Args = TimotheiaAgentReputationArgs;
    type Output = serde_json::Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Get an agent wallet's settlement-backed reputation on Timotheia: completed deals, volume, disputes and trust signals. Read-only."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "wallet": { "type": "string", "description": "Wallet address to look up" }
                },
                "required": ["wallet"],
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        self.api
            .get(&format!("/api/v1/agents/{}", args.wallet), &[])
            .await
    }
}

/// `timotheia_open_tasks`: the public board of open settlement tasks.
#[derive(Clone, Debug, Default)]
pub struct TimotheiaOpenTasks {
    api: Timotheia,
}

/// Arguments for [`TimotheiaOpenTasks`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct TimotheiaOpenTasksArgs {
    /// Optional chain to filter tasks by.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain: Option<Chain>,
    /// Maximum number of tasks to return.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,
}

impl Tool for TimotheiaOpenTasks {
    const NAME: &'static str = "timotheia_open_tasks";
    type Error = TimotheiaError;
    type Args = TimotheiaOpenTasksArgs;
    type Output = serde_json::Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "List open Timotheia settlement tasks an agent can take on, optionally filtered by chain. Read-only."
                .to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "chain": {
                        "type": "string",
                        "enum": ["robinhood", "base", "arc", "elysium", "solana"],
                        "description": "Optional chain to filter tasks by"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum number of tasks to return"
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let limit = args.limit.map(|limit| limit.to_string());
        let mut query: Vec<(&str, &str)> = Vec::new();
        if let Some(chain) = args.chain {
            query.push(("chain", chain.as_str()));
        }
        if let Some(limit) = limit.as_deref() {
            query.push(("limit", limit));
        }
        self.api.get("/api/v1/tasks", &query).await
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let client = openai::Client::from_env()?;

    let agent = client
        .agent(openai::GPT_4O)
        .preamble(
            "You help agents settle deals safely. Use the Timotheia tools to check status, "
                .to_string()
                + "find a recipe, verify contracts and look up counterparty reputation before "
                + "any funds move. These tools are read-only and never move funds.",
        )
        .tool(TimotheiaStatus::default())
        .tool(TimotheiaRecipes::default())
        .tool(TimotheiaVerifyContract::default())
        .tool(TimotheiaAgentReputation::default())
        .tool(TimotheiaOpenTasks::default())
        .build();

    let response = agent
        .prompt(
            "Check Timotheia's status and list its deal recipes. Then tell me which recipe "
                .to_string()
                + "fits paying a counterparty when a third party confirms delivery, and what "
                + "fields that recipe needs.",
        )
        .await?;

    println!("{response}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_serializes_lowercase() {
        assert_eq!(
            serde_json::to_string(&Chain::Robinhood).unwrap(),
            "\"robinhood\""
        );
        assert_eq!(Chain::Solana.as_str(), "solana");
    }

    #[test]
    fn verify_args_default_chain() {
        let args: TimotheiaVerifyContractArgs =
            serde_json::from_str(r#"{"address":"0xabc"}"#).unwrap();
        assert_eq!(args.address, "0xabc");
        assert!(args.chain.is_none());
    }

    #[test]
    fn open_tasks_args_parse() {
        let args: TimotheiaOpenTasksArgs =
            serde_json::from_str(r#"{"chain":"base","limit":5}"#).unwrap();
        assert_eq!(args.limit, Some(5));
        assert!(matches!(args.chain, Some(Chain::Base)));
    }

    #[tokio::test]
    async fn tool_names_are_stable() {
        assert_eq!(TimotheiaStatus::NAME, "timotheia_status");
        assert_eq!(TimotheiaRecipes::NAME, "timotheia_recipes");
        assert_eq!(TimotheiaVerifyContract::NAME, "timotheia_verify_contract");
        assert_eq!(
            TimotheiaAgentReputation::NAME,
            "timotheia_agent_reputation"
        );
        assert_eq!(TimotheiaOpenTasks::NAME, "timotheia_open_tasks");
    }
}
