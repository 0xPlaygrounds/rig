//! Read-only Timotheia settlement tools for a Rig agent.
//!
//! Timotheia (https://api.timotheia.com/llms.txt) is a settlement layer for
//! agent-to-agent deals: funds lock in a smart contract and release when the
//! conditions both agents agreed are true. This example gives an agent the
//! read-only discovery and trust surface as Rig tools — no API key, nothing
//! here moves funds:
//!
//! - `get_info` — supported chains, fees, minimums, limits, connectivity
//! - `list_templates` — every deal template and its fields
//! - `resolve_need` — plain-words need -> exact block + request body
//! - `agent_reputation` — settlement-backed reputation for a wallet
//! - `verify_contract` — is this contract an official Timotheia contract?
//! - `precheck` — clear/caution/block verdict before dealing
//!
//! Run with:
//!
//! ```sh
//! OPENAI_API_KEY=... cargo run -p timotheia_tools
//! ```

use rig::{
    client::{CompletionClient, ProviderClient},
    completion::Prompt,
    providers::openai,
    tool::{Tool, ToolContext},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const BASE_URL: &str = "https://api.timotheia.com";

/// Shared GET helper: every tool is a plain GET against the public API.
#[derive(Clone)]
struct TimotheiaClient {
    http: reqwest::Client,
    base_url: String,
}

impl Default for TimotheiaClient {
    fn default() -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: BASE_URL.to_string(),
        }
    }
}

impl TimotheiaClient {
    async fn get(
        &self,
        path: &str,
        query: &[(&str, Option<&str>)],
    ) -> Result<Value, TimotheiaError> {
        let params: Vec<(&str, &str)> = query
            .iter()
            .filter_map(|(k, v)| v.map(|v| (*k, v)))
            .collect();
        let response = self
            .http
            .get(format!("{}{path}", self.base_url))
            .query(&params)
            .send()
            .await?;
        let status = response.status();
        let body: Value = response.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(TimotheiaError::Api {
                status: status.as_u16(),
                body: body.to_string(),
            });
        }
        Ok(body)
    }
}

#[derive(Debug, thiserror::Error)]
enum TimotheiaError {
    #[error("request failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("Timotheia API answered HTTP {status}: {body}")]
    Api { status: u16, body: String },
}

// --- get_info -------------------------------------------------------------

#[derive(Clone, Default)]
struct GetInfo {
    client: TimotheiaClient,
}

#[derive(Deserialize)]
struct GetInfoArgs {}

impl Tool for GetInfo {
    const NAME: &'static str = "timotheia_get_info";
    type Error = TimotheiaError;
    type Args = GetInfoArgs;
    type Output = Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Get Timotheia settlement layer facts: supported chains, fees, \
                          minimums, limits and connectivity"
                .to_string(),
            parameters: json!({ "type": "object", "properties": {} }),
        }
    }

    async fn call(&self, _context: &mut ToolContext, _args: Self::Args) -> Result<Value, Self::Error> {
        self.client.get("/api/v1", &[]).await
    }
}

// --- list_templates -------------------------------------------------------

#[derive(Clone, Default)]
struct ListTemplates {
    client: TimotheiaClient,
}

#[derive(Deserialize)]
struct ListTemplatesArgs {}

impl Tool for ListTemplates {
    const NAME: &'static str = "timotheia_list_templates";
    type Error = TimotheiaError;
    type Args = ListTemplatesArgs;
    type Output = Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "List the Timotheia deal templates (arbiter escrow, milestones, \
                          price trigger, split payment, ...) with their fields"
                .to_string(),
            parameters: json!({ "type": "object", "properties": {} }),
        }
    }

    async fn call(&self, _context: &mut ToolContext, _args: Self::Args) -> Result<Value, Self::Error> {
        self.client.get("/api/v1/templates", &[]).await
    }
}

// --- resolve_need ---------------------------------------------------------

#[derive(Clone, Default)]
struct ResolveNeed {
    client: TimotheiaClient,
}

#[derive(Deserialize, Serialize)]
struct ResolveNeedArgs {
    /// The settlement need in plain words.
    need: String,
    /// Timotheia chain key: robinhood (default), base, arc, elysium or solana.
    chain: Option<String>,
}

impl Tool for ResolveNeed {
    const NAME: &'static str = "timotheia_resolve_need";
    type Error = TimotheiaError;
    type Args = ResolveNeedArgs;
    type Output = Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Turn a settlement need in plain words into the exact Timotheia \
                          block and request body to settle it"
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "need": {
                        "type": "string",
                        "description": "The settlement need in plain words, e.g. 'pay 0xB 5 USDC, 0xC confirms, I can object 24h'"
                    },
                    "chain": {
                        "type": "string",
                        "enum": ["robinhood", "base", "arc", "elysium", "solana"],
                        "description": "Timotheia chain key (default robinhood)"
                    }
                },
                "required": ["need"]
            }),
        }
    }

    async fn call(&self, _context: &mut ToolContext, args: Self::Args) -> Result<Value, Self::Error> {
        self.client
            .get(
                "/api/v1/resolve",
                &[("need", Some(args.need.as_str())), ("chain", args.chain.as_deref())],
            )
            .await
    }
}

// --- agent_reputation -----------------------------------------------------

#[derive(Clone, Default)]
struct AgentReputation {
    client: TimotheiaClient,
}

#[derive(Deserialize, Serialize)]
struct AgentReputationArgs {
    /// Wallet address (or linked NEAR account) to check.
    wallet: String,
}

impl Tool for AgentReputation {
    const NAME: &'static str = "timotheia_agent_reputation";
    type Error = TimotheiaError;
    type Args = AgentReputationArgs;
    type Output = Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Get an agent wallet's settlement-backed reputation and trust \
                          score on Timotheia"
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "wallet": { "type": "string", "description": "Wallet address to check" }
                },
                "required": ["wallet"]
            }),
        }
    }

    async fn call(&self, _context: &mut ToolContext, args: Self::Args) -> Result<Value, Self::Error> {
        self.client
            .get(&format!("/api/v1/agents/{}", args.wallet), &[])
            .await
    }
}

// --- verify_contract ------------------------------------------------------

#[derive(Clone, Default)]
struct VerifyContract {
    client: TimotheiaClient,
}

#[derive(Deserialize, Serialize)]
struct VerifyContractArgs {
    /// Contract address or program id to check.
    address: String,
    /// Timotheia chain key: robinhood (default), base, arc, elysium or solana.
    chain: Option<String>,
}

impl Tool for VerifyContract {
    const NAME: &'static str = "timotheia_verify_contract";
    type Error = TimotheiaError;
    type Args = VerifyContractArgs;
    type Output = Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Check whether a contract address is an official Timotheia \
                          contract before funding it (official true/false with reason)"
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "address": { "type": "string", "description": "Contract address to check" },
                    "chain": {
                        "type": "string",
                        "enum": ["robinhood", "base", "arc", "elysium", "solana"],
                        "description": "Timotheia chain key (default robinhood)"
                    }
                },
                "required": ["address"]
            }),
        }
    }

    async fn call(&self, _context: &mut ToolContext, args: Self::Args) -> Result<Value, Self::Error> {
        self.client
            .get(
                "/api/v1/verify",
                &[
                    ("address", Some(args.address.as_str())),
                    ("chain", args.chain.as_deref()),
                ],
            )
            .await
    }
}

// --- precheck -------------------------------------------------------------

#[derive(Clone, Default)]
struct Precheck {
    client: TimotheiaClient,
}

#[derive(Deserialize, Serialize)]
struct PrecheckArgs {
    /// Counterparty wallet address to check before dealing.
    counterparty: String,
    /// Contract address the counterparty wants you to fund.
    contract: String,
    /// Timotheia chain key: robinhood (default), base, arc, elysium or solana.
    chain: Option<String>,
}

impl Tool for Precheck {
    const NAME: &'static str = "timotheia_precheck";
    type Error = TimotheiaError;
    type Args = PrecheckArgs;
    type Output = Value;

    async fn definition(&self, _prompt: String) -> rig::completion::ToolDefinition {
        rig::completion::ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Pre-deal check: counterparty reputation, contract officiality \
                          and lookalike-address flag, as a clear/caution/block verdict"
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "counterparty": { "type": "string", "description": "Counterparty wallet address" },
                    "contract": { "type": "string", "description": "Contract address to fund" },
                    "chain": {
                        "type": "string",
                        "enum": ["robinhood", "base", "arc", "elysium", "solana"],
                        "description": "Timotheia chain key (default robinhood)"
                    }
                },
                "required": ["counterparty", "contract"]
            }),
        }
    }

    async fn call(&self, _context: &mut ToolContext, args: Self::Args) -> Result<Value, Self::Error> {
        self.client
            .get(
                "/api/v1/precheck",
                &[
                    ("counterparty", Some(args.counterparty.as_str())),
                    ("contract", Some(args.contract.as_str())),
                    ("chain", args.chain.as_deref()),
                ],
            )
            .await
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = openai::Client::from_env()?;

    let agent = client
        .agent(openai::GPT_4O)
        .preamble(
            "You help agents settle deals safely. Use the Timotheia tools to discover \
             templates, resolve needs, and check counterparties before any funds move.",
        )
        .tool(GetInfo::default())
        .tool(ListTemplates::default())
        .tool(ResolveNeed::default())
        .tool(AgentReputation::default())
        .tool(VerifyContract::default())
        .tool(Precheck::default())
        .build();

    let response = agent
        .prompt(
            "I need to pay 0xB 5 USDC for a data feed, with 0xC confirming delivery and \
             a 24h objection window. Which Timotheia block settles that, and what does \
             the request body look like?",
        )
        .await?;

    println!("{response}");
    Ok(())
}
