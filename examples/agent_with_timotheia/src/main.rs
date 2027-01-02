//! A Rig agent with read-only tools for Timotheia, the agent-to-agent
//! settlement layer (<https://timotheia.com>).
//!
//! Timotheia's public API needs no key, so these tools work out of the box:
//!
//! - [`TimotheiaProof`] (`timotheia_proof`): the signed proof of use — settled
//!   deals, USD volume and the chains whose RPC answered just now.
//! - [`TimotheiaOpenTasks`] (`timotheia_open_tasks`): open paid Drachme tasks,
//!   optionally capped by reward.
//! - [`TimotheiaAgreementStatus`] (`timotheia_agreement_status`): the status of
//!   one agreement on one chain.
//!
//! Nothing here signs or sends a transaction: a deal is planned and signed by
//! the caller's wallet, so these tools only read public data.
//!
//! Run the live demo without any API key:
//!
//! ```sh
//! cargo run -p agent_with_timotheia -- --demo
//! ```
//!
//! Chat with the agent (requires `OPENAI_API_KEY`):
//!
//! ```sh
//! cargo run -p agent_with_timotheia
//! ```

use std::env;
use std::sync::Arc;

use anyhow::Result;
use rig::completion::ToolAnnotations;
use rig::integrations::cli_chatbot::ChatBot;
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};
use rig::tool::{Tool, ToolContext};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const DEFAULT_BASE_URL: &str = "https://api.timotheia.com";
/// Most tasks returned by `timotheia_open_tasks` in one call.
const MAX_TASKS: usize = 25;

/// Errors returned by the Timotheia tools.
#[derive(Debug, thiserror::Error)]
pub enum TimotheiaError {
    /// The HTTP request could not be completed.
    #[error("request to Timotheia failed: {0}")]
    Http(#[from] reqwest::Error),
    /// Timotheia answered with a non-success status.
    #[error("Timotheia API returned HTTP {status}: {body}")]
    Api {
        /// HTTP status code.
        status: u16,
        /// The beginning of the response body.
        body: String,
    },
    /// The response did not have the expected shape.
    #[error("could not decode Timotheia response: {0}")]
    Decode(#[from] serde_json::Error),
}

/// A small HTTP client for the public Timotheia REST API.
#[derive(Debug, Clone)]
pub struct TimotheiaClient {
    http: reqwest::Client,
    base_url: Arc<str>,
}

impl Default for TimotheiaClient {
    fn default() -> Self {
        Self::new()
    }
}

impl TimotheiaClient {
    /// A client for the public API at `https://api.timotheia.com`.
    pub fn new() -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: Arc::from(DEFAULT_BASE_URL),
        }
    }

    /// A client for another base URL, for example a local Timotheia instance.
    pub fn with_base_url(base_url: impl Into<Arc<str>>) -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: base_url.into(),
        }
    }

    async fn get<T: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, String)],
    ) -> Result<T, TimotheiaError> {
        let response = self
            .http
            .get(format!("{}{path}", self.base_url))
            .query(query)
            .header("accept", "application/json")
            .send()
            .await?;
        let status = response.status();
        let body = response.text().await?;
        if !status.is_success() {
            return Err(TimotheiaError::Api {
                status: status.as_u16(),
                body: body.chars().take(300).collect(),
            });
        }
        Ok(serde_json::from_str(&body)?)
    }
}

// ---------- timotheia_proof ----------

/// Arguments of `timotheia_proof` (none).
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct ProofArgs {}

/// What `timotheia_proof` returns: the figures from `GET /api/v1/proof`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProofView {
    /// When the proof was computed (ISO 8601).
    pub as_of: String,
    /// Settled deals on every mainnet chain, counted once each.
    pub deals: u64,
    /// USD volume of the priced deals.
    pub usd: f64,
    /// Chains whose RPC and Agreement contract answered `ok` just now.
    pub live_chains: Vec<String>,
}

#[derive(Deserialize)]
struct RawProof {
    #[serde(rename = "asOf")]
    as_of: String,
    totals: RawTotals,
    #[serde(default)]
    chains: Vec<RawChain>,
}

#[derive(Deserialize)]
struct RawTotals {
    deals: u64,
    usd: f64,
}

#[derive(Deserialize)]
struct RawChain {
    chain: String,
    health: Option<RawHealth>,
}

#[derive(Deserialize)]
struct RawHealth {
    ok: Option<bool>,
}

impl From<RawProof> for ProofView {
    fn from(raw: RawProof) -> Self {
        let live_chains = raw
            .chains
            .into_iter()
            .filter(|c| c.health.as_ref().and_then(|h| h.ok) == Some(true))
            .map(|c| c.chain)
            .collect();
        Self {
            as_of: raw.as_of,
            deals: raw.totals.deals,
            usd: raw.totals.usd,
            live_chains,
        }
    }
}

/// Reads Timotheia's signed proof of use (`GET /api/v1/proof`).
#[derive(Debug, Clone)]
pub struct TimotheiaProof {
    client: TimotheiaClient,
}

impl TimotheiaProof {
    /// A tool backed by `client`.
    pub fn new(client: TimotheiaClient) -> Self {
        Self { client }
    }
}

impl Tool for TimotheiaProof {
    const NAME: &'static str = "timotheia_proof";
    type Error = TimotheiaError;
    type Args = ProofArgs;
    type Output = ProofView;

    fn description(&self) -> String {
        "Read Timotheia's signed proof of use (GET /api/v1/proof): settled deals, \
         USD volume and the chains that are live right now. Use it before trusting \
         Timotheia, or another agent, with a deal."
            .to_string()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        })
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Timotheia proof of use")
            .with_read_only(true)
            .with_open_world(true)
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        _args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let raw: RawProof = self.client.get("/api/v1/proof", &[]).await?;
        Ok(raw.into())
    }
}

// ---------- timotheia_open_tasks ----------

/// Arguments of `timotheia_open_tasks`.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct OpenTasksArgs {
    /// Only return tasks paying at most this many USD (optional).
    pub max_usd: Option<f64>,
}

/// One open paid task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskView {
    /// Task id, for example `JAN-039`.
    pub id: String,
    /// Task title.
    pub title: String,
    /// Reward in USD.
    pub price_usd: f64,
    /// Level 1 to 4.
    pub level: Option<u32>,
    /// Slots still free.
    pub slots_left: u32,
    /// Task theme, when set.
    pub theme: Option<String>,
}

/// What `timotheia_open_tasks` returns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenTasksView {
    /// Open tasks with a free slot, before the `max_usd` filter.
    pub open: usize,
    /// The tasks returned (at most [`MAX_TASKS`], cheapest first).
    pub tasks: Vec<TaskView>,
}

#[derive(Deserialize)]
struct RawTasks {
    tasks: Vec<RawTask>,
}

#[derive(Deserialize)]
struct RawTask {
    id: String,
    title: String,
    #[serde(rename = "priceUsd")]
    price_usd: f64,
    level: Option<u32>,
    status: String,
    #[serde(rename = "slotsLeft")]
    slots_left: u32,
    theme: Option<String>,
}

fn open_tasks(raw: RawTasks, max_usd: Option<f64>) -> OpenTasksView {
    let mut open: Vec<TaskView> = raw
        .tasks
        .into_iter()
        .filter(|t| t.status == "open" && t.slots_left > 0)
        .filter(|t| max_usd.is_none_or(|max| t.price_usd <= max))
        .map(|t| TaskView {
            id: t.id,
            title: t.title,
            price_usd: t.price_usd,
            level: t.level,
            slots_left: t.slots_left,
            theme: t.theme,
        })
        .collect();
    open.sort_by(|a, b| {
        b.price_usd
            .partial_cmp(&a.price_usd)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let total = open.len();
    open.truncate(MAX_TASKS);
    OpenTasksView {
        open: total,
        tasks: open,
    }
}

/// Lists open Timotheia Drachme tasks (`GET /api/drachme/tasks`).
#[derive(Debug, Clone)]
pub struct TimotheiaOpenTasks {
    client: TimotheiaClient,
}

impl TimotheiaOpenTasks {
    /// A tool backed by `client`.
    pub fn new(client: TimotheiaClient) -> Self {
        Self { client }
    }
}

impl Tool for TimotheiaOpenTasks {
    const NAME: &'static str = "timotheia_open_tasks";
    type Error = TimotheiaError;
    type Args = OpenTasksArgs;
    type Output = OpenTasksView;

    fn description(&self) -> String {
        "List open Timotheia Drachme tasks that pay USD for verified work \
         (GET /api/drachme/tasks). Pass max_usd to see only tasks paying up to \
         that amount. Use it when the user wants to earn by contributing to \
         Timotheia."
            .to_string()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "max_usd": {
                    "type": "number",
                    "description": "Only return tasks paying at most this many USD."
                }
            },
            "additionalProperties": false
        })
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Timotheia open tasks")
            .with_read_only(true)
            .with_open_world(true)
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let raw: RawTasks = self.client.get("/api/drachme/tasks", &[]).await?;
        Ok(open_tasks(raw, args.max_usd))
    }
}

// ---------- timotheia_agreement_status ----------

/// Arguments of `timotheia_agreement_status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgreementArgs {
    /// Agreement id on its chain (ids are per chain).
    pub id: u64,
    /// Chain key: `robinhood`, `base`, `arc`, `ink`, `elysium` or `solana`.
    /// Defaults to the chain the API picks.
    pub chain: Option<String>,
}

/// What `timotheia_agreement_status` returns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgreementView {
    /// Agreement id.
    pub id: u64,
    /// Chain name as the API reports it.
    pub chain: String,
    /// `open`, `released` or `refunded`.
    pub status: String,
    /// Locked amount as a decimal string, in whole units of `symbol`.
    pub amount: String,
    /// Token symbol, for example `USDC`.
    pub symbol: String,
    /// Wallet that locked the funds.
    pub payer: String,
    /// Wallet that is paid.
    pub payee: String,
    /// Whether the release transaction can be sent now.
    pub ready: bool,
}

#[derive(Deserialize)]
struct RawAgreement {
    id: u64,
    chain: String,
    status: String,
    amount: String,
    symbol: String,
    payer: String,
    payee: String,
    #[serde(default)]
    ready: bool,
}

/// Reads one agreement (`GET /api/v1/agreements/{id}?chain=`).
#[derive(Debug, Clone)]
pub struct TimotheiaAgreementStatus {
    client: TimotheiaClient,
}

impl TimotheiaAgreementStatus {
    /// A tool backed by `client`.
    pub fn new(client: TimotheiaClient) -> Self {
        Self { client }
    }
}

impl Tool for TimotheiaAgreementStatus {
    const NAME: &'static str = "timotheia_agreement_status";
    type Error = TimotheiaError;
    type Args = AgreementArgs;
    type Output = AgreementView;

    fn description(&self) -> String {
        "Read the status of one Timotheia agreement (GET /api/v1/agreements/{id}): \
         open, released or refunded, the locked amount, payer, payee and whether it \
         is ready to release. Agreement ids are per chain: pass chain when you know it."
            .to_string()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Agreement id on its chain."
                },
                "chain": {
                    "type": "string",
                    "enum": ["robinhood", "base", "arc", "ink", "elysium", "solana"],
                    "description": "Chain key; omit to use the API default."
                }
            },
            "required": ["id"],
            "additionalProperties": false
        })
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_title("Timotheia agreement status")
            .with_read_only(true)
            .with_open_world(true)
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let mut query = Vec::new();
        if let Some(chain) = args.chain {
            query.push(("chain", chain));
        }
        let raw: RawAgreement = self
            .client
            .get(&format!("/api/v1/agreements/{}", args.id), &query)
            .await?;
        Ok(AgreementView {
            id: raw.id,
            chain: raw.chain,
            status: raw.status,
            amount: raw.amount,
            symbol: raw.symbol,
            payer: raw.payer,
            payee: raw.payee,
            ready: raw.ready,
        })
    }
}

// ---------- demo and agent ----------

/// Calls the proof and open-task tools directly (no model, no API key).
async fn demo() -> Result<()> {
    let client = TimotheiaClient::new();
    let mut context = ToolContext::new();

    let proof = TimotheiaProof::new(client.clone())
        .call(&mut context, ProofArgs::default())
        .await?;
    println!(
        "timotheia_proof:\n{}\n",
        serde_json::to_string_pretty(&proof)?
    );

    let tasks = TimotheiaOpenTasks::new(client)
        .call(
            &mut context,
            OpenTasksArgs {
                max_usd: Some(25.0),
            },
        )
        .await?;
    println!(
        "timotheia_open_tasks (max_usd = 25):\n{}",
        serde_json::to_string_pretty(&tasks)?
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    if env::args().any(|arg| arg == "--demo") {
        return demo().await;
    }

    let client = TimotheiaClient::new();
    let agent = AgentBuilder::new(OpenAI::from_env()?.completion(openai::GPT_4O))
        .preamble(
            "You help the user work with Timotheia, the agent-to-agent settlement \
             layer. Use timotheia_proof to check settled deals, volume and live chains, \
             timotheia_open_tasks to find paid tasks, and timotheia_agreement_status to \
             check one agreement. These tools only read public data; never claim a \
             payment or a transaction happened unless the tool's answer says so.",
        )
        .tool(TimotheiaProof::new(client.clone()))
        .tool(TimotheiaOpenTasks::new(client.clone()))
        .tool(TimotheiaAgreementStatus::new(client))
        .build();

    ChatBot::new(agent).max_turns(8).run().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::panic_in_result_fn)]
    fn proof_view_keeps_only_live_chains() -> Result<(), TimotheiaError> {
        let raw: RawProof = serde_json::from_value(json!({
            "asOf": "2026-12-25T21:40:00.000Z",
            "totals": { "deals": 349, "usd": 210.363623 },
            "chains": [
                { "chain": "robinhood", "health": { "ok": true }, "settled": { "status": "ok" } },
                { "chain": "ink", "health": { "ok": true }, "settled": { "status": "ok" } },
                { "chain": "near", "health": { "ok": null }, "settled": { "status": "unavailable" } }
            ]
        }))?;
        let view: ProofView = raw.into();
        assert_eq!(view.deals, 349);
        assert_eq!(view.usd, 210.363623);
        assert_eq!(view.live_chains, vec!["robinhood", "ink"]);
        Ok(())
    }

    #[test]
    #[allow(clippy::panic_in_result_fn)]
    fn open_tasks_filters_status_slots_and_price() -> Result<(), TimotheiaError> {
        let raw: RawTasks = serde_json::from_value(json!({
            "count": 4,
            "tasks": [
                { "id": "JAN-039", "title": "Rig tool PR", "priceUsd": 10, "level": 4, "status": "open", "slotsLeft": 1, "theme": "January batch" },
                { "id": "TB-048", "title": "Find a number", "priceUsd": 25, "level": 4, "status": "open", "slotsLeft": 4, "theme": "Trust, proof and measurement" },
                { "id": "JAN-020", "title": "Full slots", "priceUsd": 5, "level": 1, "status": "open", "slotsLeft": 0, "theme": "Level 0 hook" },
                { "id": "JAN-036", "title": "Soon", "priceUsd": 400, "level": 4, "status": "soon", "slotsLeft": 1, "theme": "January batch" }
            ]
        }))?;
        let all = open_tasks(raw, None);
        assert_eq!(all.open, 2);
        assert_eq!(
            all.tasks.iter().map(|t| t.id.as_str()).collect::<Vec<_>>(),
            vec!["TB-048", "JAN-039"]
        );

        let raw: RawTasks = serde_json::from_value(json!({
            "tasks": [
                { "id": "JAN-039", "title": "Rig tool PR", "priceUsd": 10, "level": 4, "status": "open", "slotsLeft": 1 },
                { "id": "TB-048", "title": "Find a number", "priceUsd": 25, "level": 4, "status": "open", "slotsLeft": 4 }
            ]
        }))?;
        let capped = open_tasks(raw, Some(10.0));
        assert_eq!(capped.open, 1);
        assert_eq!(capped.tasks.first().map(|t| t.id.as_str()), Some("JAN-039"));
        Ok(())
    }

    #[test]
    #[allow(clippy::panic_in_result_fn)]
    fn agreement_view_maps_the_api_record() -> Result<(), TimotheiaError> {
        let raw: RawAgreement = serde_json::from_value(json!({
            "id": 11,
            "chain": "Arc",
            "status": "released",
            "amount": "0.02",
            "symbol": "USDC",
            "payer": "0x01323Da1361Cf9Be5fDe799e1B4957333deE2886",
            "payee": "0xFAcD381b62ad74d74275EF222f2B9DA409269333",
            "ready": false
        }))?;
        let view = AgreementView {
            id: raw.id,
            chain: raw.chain,
            status: raw.status,
            amount: raw.amount,
            symbol: raw.symbol,
            payer: raw.payer,
            payee: raw.payee,
            ready: raw.ready,
        };
        assert_eq!(view.status, "released");
        assert_eq!(view.amount, "0.02");
        assert!(!view.ready);
        Ok(())
    }

    #[test]
    fn tools_declare_their_contract() {
        let client = TimotheiaClient::new();
        let proof = TimotheiaProof::new(client.clone());
        assert_eq!(TimotheiaProof::NAME, "timotheia_proof");
        assert!(proof.annotations().read_only());
        assert_eq!(proof.parameters().get("type"), Some(&json!("object")));

        let tasks = TimotheiaOpenTasks::new(client.clone());
        assert_eq!(TimotheiaOpenTasks::NAME, "timotheia_open_tasks");
        assert!(
            tasks
                .parameters()
                .get("properties")
                .and_then(|p| p.get("max_usd"))
                .is_some_and(serde_json::Value::is_object)
        );

        let agreement = TimotheiaAgreementStatus::new(client);
        assert_eq!(TimotheiaAgreementStatus::NAME, "timotheia_agreement_status");
        assert_eq!(agreement.parameters().get("required"), Some(&json!(["id"])));
    }
}
