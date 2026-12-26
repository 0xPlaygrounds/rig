//! A read-only Rig tool that checks a Timotheia counterparty before a deal.
//!
//! Timotheia is a non-custodial settlement layer for agent-to-agent deals.
//! Its public precheck endpoint reports a counterparty's settlement-backed
//! record and a verdict (`clear`, `caution`, or `block`) without an account,
//! an API key, signing, or any movement of funds. This example wraps that
//! endpoint as a typed [`Tool`] so an agent can vet a wallet before it
//! agrees to settle with it.
//!
//! Run the tool directly, with no model or API key:
//!
//! ```sh
//! cargo run -p timotheia_counterparty_tool -- 0x31980e39d8eb56f2c6407d926d320e221d431880 base
//! ```
//!
//! Set `OPENAI_API_KEY` and pass `--agent` to let a model call the tool.

use rig::completion::ToolAnnotations;
use rig::tool::{Tool, ToolContext};
use serde::{Deserialize, Serialize};

const DEFAULT_BASE_URL: &str = "https://api.timotheia.com";

/// Chains the precheck endpoint accepts.
const CHAINS: [&str; 6] = ["robinhood", "base", "arc", "ink", "elysium", "solana"];

/// Arguments for [`TimotheiaCounterpartyTool`].
#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct CounterpartyArgs {
    /// Counterparty wallet address to check.
    wallet: String,
    /// Chain the deal would settle on: robinhood, base, arc, ink, elysium, or solana.
    #[serde(default = "default_chain")]
    chain: String,
}

fn default_chain() -> String {
    "base".to_string()
}

/// The part of the precheck response an agent needs to decide.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct CounterpartyReport {
    /// Chain that was checked.
    chain: String,
    /// Overall verdict: `clear`, `caution`, or `block`.
    verdict: String,
    /// Whether Timotheia's checks found no reason to stop.
    safe_to_proceed: bool,
    /// Human-readable next step from the endpoint.
    next: String,
    /// Reasons behind a `caution` or `block` verdict.
    reasons: Vec<String>,
    /// Settled deals counted for this counterparty, when reported.
    settled_deals: Option<u64>,
    /// Distinct counterparties in the counted record, when reported.
    distinct_counterparties: Option<u64>,
}

/// Errors from [`TimotheiaCounterpartyTool`].
#[derive(Debug)]
enum CounterpartyError {
    /// The wallet or chain argument is not usable.
    InvalidArgs(String),
    /// The HTTP request failed.
    Http(reqwest::Error),
    /// The endpoint answered with a non-success status.
    Status(reqwest::StatusCode, String),
    /// The response body did not match the expected shape.
    Decode(serde_json::Error),
}

impl std::fmt::Display for CounterpartyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArgs(message) => write!(f, "invalid arguments: {message}"),
            Self::Http(error) => write!(f, "precheck request failed: {error}"),
            Self::Status(status, body) => write!(f, "precheck returned {status}: {body}"),
            Self::Decode(error) => write!(f, "precheck response did not parse: {error}"),
        }
    }
}

impl std::error::Error for CounterpartyError {}

impl From<reqwest::Error> for CounterpartyError {
    fn from(error: reqwest::Error) -> Self {
        Self::Http(error)
    }
}

impl From<serde_json::Error> for CounterpartyError {
    fn from(error: serde_json::Error) -> Self {
        Self::Decode(error)
    }
}

/// Read-only tool: vet a Timotheia counterparty wallet before settling.
struct TimotheiaCounterpartyTool {
    base_url: String,
    client: reqwest::Client,
}

impl TimotheiaCounterpartyTool {
    fn new() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_string(),
            client: reqwest::Client::new(),
        }
    }

    fn precheck_url(&self, wallet: &str, chain: &str) -> Result<String, CounterpartyError> {
        if wallet.trim().is_empty() {
            return Err(CounterpartyError::InvalidArgs(
                "wallet must not be empty".to_string(),
            ));
        }
        if !CHAINS.contains(&chain) {
            return Err(CounterpartyError::InvalidArgs(format!(
                "chain must be one of: {}",
                CHAINS.join(", ")
            )));
        }
        Ok(format!(
            "{}/api/v1/precheck?counterparty={}&chain={}",
            self.base_url.trim_end_matches('/'),
            wallet.trim(),
            chain
        ))
    }

    async fn check(&self, args: CounterpartyArgs) -> Result<CounterpartyReport, CounterpartyError> {
        let url = self.precheck_url(&args.wallet, &args.chain)?;
        let response = self.client.get(url).send().await?;
        let status = response.status();
        let body = response.text().await?;
        if !status.is_success() {
            return Err(CounterpartyError::Status(status, body));
        }
        parse_report(&body)
    }
}

/// Parse a precheck response body into the report an agent decides on.
fn parse_report(body: &str) -> Result<CounterpartyReport, CounterpartyError> {
    let value: serde_json::Value = serde_json::from_str(body)?;
    let score = value
        .get("counterparty")
        .and_then(|counterparty| counterparty.get("score"))
        .and_then(|score| score.get("settled"));
    Ok(CounterpartyReport {
        chain: text_field(&value, "chain"),
        verdict: text_field(&value, "verdict"),
        safe_to_proceed: value
            .get("safeToProceed")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
        next: text_field(&value, "next"),
        reasons: value
            .get("reasons")
            .and_then(serde_json::Value::as_array)
            .map(|reasons| {
                reasons
                    .iter()
                    .filter_map(|reason| reason.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default(),
        settled_deals: score
            .and_then(|settled| settled.get("deals"))
            .and_then(serde_json::Value::as_u64),
        distinct_counterparties: score
            .and_then(|settled| settled.get("distinctCounterparties"))
            .and_then(serde_json::Value::as_u64),
    })
}

fn text_field(value: &serde_json::Value, field: &str) -> String {
    value
        .get(field)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string()
}

impl Tool for TimotheiaCounterpartyTool {
    const NAME: &'static str = "timotheia_counterparty_check";
    type Args = CounterpartyArgs;
    type Output = CounterpartyReport;
    type Error = CounterpartyError;

    fn description(&self) -> String {
        "Check a Timotheia counterparty wallet before agreeing to settle a deal with it. \
         Returns the settlement-backed record and a clear, caution, or block verdict. \
         Read-only: no signing and no funds move."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        schemars::schema_for!(CounterpartyArgs).to_value()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_read_only(true)
            .with_open_world(true)
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        self.check(args).await
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    if first.as_deref() == Some("--agent") {
        return run_agent().await;
    }

    let wallet = first.unwrap_or_else(|| "0x31980e39d8eb56f2c6407d926d320e221d431880".to_string());
    let chain = args.next().unwrap_or_else(default_chain);
    let tool = TimotheiaCounterpartyTool::new();
    let mut context = ToolContext::default();
    let report = tool
        .call(&mut context, CounterpartyArgs { wallet, chain })
        .await
        .map_err(anyhow::Error::from)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Let a model call the tool. Requires `OPENAI_API_KEY`.
async fn run_agent() -> anyhow::Result<()> {
    use rig::ModelExt;
    use rig::providers::openai::{GPT_4O, OpenAI};

    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct(
            "You vet counterparties before agent-to-agent settlement deals. \
             Use the provided tool before answering, and report its verdict exactly.",
        )
        .tools([TimotheiaCounterpartyTool::new()])
        .max_tokens(1024)
        .max_turns(2)
        .prompt(
            "Should I settle a deal on Base with \
             0x31980e39d8eb56f2c6407d926d320e221d431880? Check it first.",
        )
        .await?;
    println!("{response}");
    Ok(())
}

#[cfg(test)]
mod tests;
