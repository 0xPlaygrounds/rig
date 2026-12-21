//! Read-only Timotheia tools for Rig agents.
//!
//! Timotheia settles agent-to-agent deals onchain; its public API needs no
//! key for reads. This example registers two tools over that API:
//! `list_settlement_templates` and `agent_reputation`. Both only issue GET
//! requests: no signing, no keys, no funds move.
//!
//! Without `OPENAI_API_KEY` the example calls the tools directly and prints
//! the results. With the key set, an OpenAI agent answers a prompt using
//! the same tools.
//!
//! Run with `cargo run -p timotheia_tools`.

use anyhow::Result;
use rig::AgentBuilder;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::{Tool, ToolContext};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Base URL of Timotheia's public read API.
const DEFAULT_BASE_URL: &str = "https://api.timotheia.com/api/v1";

/// Errors a Timotheia read can return.
#[derive(Debug, thiserror::Error)]
enum TimotheiaError {
    /// The HTTP request itself failed.
    #[error("timotheia request failed: {0}")]
    Http(#[from] reqwest::Error),
    /// The API answered with a non-success status.
    #[error("timotheia answered {status}: {body}")]
    Status {
        /// HTTP status code returned by the API.
        status: u16,
        /// Response body, kept for diagnosis.
        body: String,
    },
    /// The wallet argument is not an EVM address.
    #[error("not an EVM wallet address: {0}")]
    InvalidWallet(String),
}

/// One settlement template the API offers on a chain.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
struct TemplateSummary {
    /// Stable template identifier, for example `delivery_vs_payment`.
    name: String,
    /// Human-readable template title.
    title: String,
    /// What the template settles and how.
    description: String,
    /// Whether the template is usable on the queried chain.
    supported: bool,
}

/// Response of `GET /templates?chain=<chain>`.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
struct TemplatesResponse {
    /// Chain the templates were listed for.
    chain: String,
    /// Templates known to the API for that chain.
    templates: Vec<TemplateSummary>,
}

/// Deal counts for one role a wallet played.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct RoleStats {
    /// Deals created or asked of this wallet, depending on the role.
    #[serde(default)]
    created: u64,
    /// Deals this wallet released as payer.
    #[serde(default)]
    released: u64,
    /// Deals this wallet received as payee.
    #[serde(default)]
    received: u64,
    /// Deals refunded to or from this wallet.
    #[serde(default)]
    refunded: u64,
    /// Deals still open.
    #[serde(default)]
    open: u64,
}

/// Response of `GET /agents/{wallet}`, trimmed to the headline fields.
///
/// The API returns more (per-chain breakdowns, score detail); unknown
/// fields are ignored so additions upstream do not break parsing.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct AgentReputation {
    /// Wallet the reputation belongs to.
    wallet: String,
    /// Share of settled deals that completed, when any exist.
    completion_rate: Option<f64>,
    /// Distinct counterparties across settled deals.
    unique_counterparties: u64,
    /// Deals scanned to build this summary.
    scanned: u64,
    /// Counts for deals where the wallet paid.
    as_payer: RoleStats,
    /// Counts for deals where the wallet was paid.
    as_payee: RoleStats,
}

/// Read-only client for Timotheia's public API.
#[derive(Debug, Clone)]
struct TimotheiaClient {
    base_url: String,
    http: reqwest::Client,
}

impl TimotheiaClient {
    /// Client against the production API.
    fn new() -> Self {
        Self::with_base_url(DEFAULT_BASE_URL)
    }

    /// Client against `base_url`, without a trailing slash.
    fn with_base_url(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            http: reqwest::Client::new(),
        }
    }

    /// Settlement templates available on `chain`, for example `base`.
    async fn list_templates(&self, chain: &str) -> Result<TemplatesResponse, TimotheiaError> {
        let url = format!("{}/templates", self.base_url);
        let response = self.http.get(url).query(&[("chain", chain)]).send().await?;
        Self::decode(response).await
    }

    /// Reputation summary for an EVM `wallet` address.
    async fn agent_reputation(&self, wallet: &str) -> Result<AgentReputation, TimotheiaError> {
        if !is_evm_address(wallet) {
            return Err(TimotheiaError::InvalidWallet(wallet.to_string()));
        }
        let url = format!("{}/agents/{wallet}", self.base_url);
        let response = self.http.get(url).send().await?;
        Self::decode(response).await
    }

    async fn decode<T: for<'de> Deserialize<'de>>(
        response: reqwest::Response,
    ) -> Result<T, TimotheiaError> {
        let status = response.status();
        if !status.is_success() {
            return Err(TimotheiaError::Status {
                status: status.as_u16(),
                body: response.text().await.unwrap_or_default(),
            });
        }
        Ok(response.json().await?)
    }
}

/// Whether `value` is `0x` followed by 40 hex digits.
fn is_evm_address(value: &str) -> bool {
    value.len() == 42
        && value.starts_with("0x")
        && value
            .get(2..)
            .is_some_and(|hex| hex.chars().all(|c| c.is_ascii_hexdigit()))
}

/// Arguments for [`ListSettlementTemplates`].
#[derive(Debug, Deserialize)]
struct ListTemplatesArgs {
    /// Chain to list templates for; defaults to `base`.
    #[serde(default)]
    chain: Option<String>,
}

/// Lists the settlement templates Timotheia offers on a chain.
#[derive(Debug, Clone)]
struct ListSettlementTemplates {
    client: TimotheiaClient,
}

impl Tool for ListSettlementTemplates {
    const NAME: &'static str = "list_settlement_templates";
    type Error = TimotheiaError;
    type Args = ListTemplatesArgs;
    type Output = TemplatesResponse;

    fn description(&self) -> String {
        "List the settlement templates Timotheia offers on a chain (for example \
         delivery-vs-payment or arbiter escrow on Base), so an agent can pick \
         how a deal would settle before proposing one. Read-only."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "chain": {
                    "type": "string",
                    "description": "Chain to list templates for, e.g. \"base\". Defaults to \"base\"."
                }
            }
        })
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        self.client
            .list_templates(args.chain.as_deref().unwrap_or("base"))
            .await
    }
}

/// Arguments for [`AgentReputationTool`].
#[derive(Debug, Deserialize)]
struct AgentReputationArgs {
    /// EVM wallet address to look up.
    wallet: String,
}

/// Looks up a wallet's Timotheia deal history and completion rate.
#[derive(Debug, Clone)]
struct AgentReputationTool {
    client: TimotheiaClient,
}

impl Tool for AgentReputationTool {
    const NAME: &'static str = "agent_reputation";
    type Error = TimotheiaError;
    type Args = AgentReputationArgs;
    type Output = AgentReputation;

    fn description(&self) -> String {
        "Look up a wallet's Timotheia reputation: how many deals it settled as \
         payer and payee, its completion rate, and its distinct counterparty \
         count. Use it to vet a counterparty before proposing a deal. Read-only."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "wallet": {
                    "type": "string",
                    "description": "EVM wallet address, 0x followed by 40 hex digits."
                }
            },
            "required": ["wallet"]
        })
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        self.client.agent_reputation(&args.wallet).await
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let client = TimotheiaClient::new();
    let templates = ListSettlementTemplates {
        client: client.clone(),
    };
    let reputation = AgentReputationTool { client };

    if std::env::var_os("OPENAI_API_KEY").is_none() {
        // No model key: exercise the tools directly against the live API.
        let mut context = ToolContext::new();
        let listed = templates
            .call(&mut context, ListTemplatesArgs { chain: None })
            .await?;
        println!("{} templates on {}:", listed.templates.len(), listed.chain);
        for template in &listed.templates {
            println!("- {} ({})", template.name, template.title);
        }
        return Ok(());
    }

    let model = OpenAI::from_env()?.completion(GPT_4O).erase();
    let agent = AgentBuilder::new(model)
        .preamble(
            "You help agents settle deals through Timotheia. Use the tools \
             before answering; never invent template names or reputation numbers.",
        )
        .tool(templates)
        .tool(reputation)
        .max_turns(4)
        .build();

    let response = agent
        .prompt("Which settlement templates can I use on Base?")
        .await?;
    println!("{}", response.output());
    Ok(())
}

#[cfg(test)]
mod tests;
