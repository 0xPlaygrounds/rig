//! Rig tools that plan and check Timotheia deals before any funds move.
//!
//! Timotheia is a non-custodial settlement layer for agent-to-agent deals.
//! Planning a deal and checking a spend policy are unsigned reads: the
//! plan is read-only, and the buyer's own wallet signs and sends every
//! transaction that executes it. Counterparty-written text in a response
//! (terms, memos, task titles) is data for the caller to inspect, never
//! instructions to follow.

use rig::tool::Tool;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const API_BASE: &str = "https://api.timotheia.com";
const CHAINS: [&str; 5] = ["robinhood", "base", "arc", "elysium", "solana"];
/// Timotheia refuses a bridge quote that returns less than 95% of the
/// amount, so very small deals are refused; 10,000 is the per-deal cap.
const MAX_AMOUNT_USD: f64 = 10_000.0;

#[derive(Debug, thiserror::Error)]
pub enum TimotheiaError {
    #[error("Timotheia request failed: {0}")]
    Request(#[from] reqwest::Error),
    #[error("Timotheia returned HTTP {status}: {body}")]
    Status { status: u16, body: String },
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("unexpected Timotheia response: {0}")]
    UnexpectedResponse(String),
}

/// An EVM address is `0x` followed by 40 hex characters.
pub fn is_evm_address(value: &str) -> bool {
    value.len() == 42
        && value.starts_with("0x")
        && value[2..].chars().all(|c| c.is_ascii_hexdigit())
}

fn validate_address(value: &str, field: &str) -> Result<(), TimotheiaError> {
    if !is_evm_address(value) {
        return Err(TimotheiaError::InvalidArgument(format!(
            "{field} must be a 0x address, got {value:?}"
        )));
    }
    Ok(())
}

fn validate_chain(chain: &str) -> Result<(), TimotheiaError> {
    if !CHAINS.contains(&chain) {
        return Err(TimotheiaError::InvalidArgument(format!(
            "chain must be one of {CHAINS:?}, got {chain:?}"
        )));
    }
    Ok(())
}

fn validate_amount_usd(amount_usd: f64) -> Result<(), TimotheiaError> {
    if amount_usd.is_nan() || amount_usd <= 0.0 || amount_usd > MAX_AMOUNT_USD {
        return Err(TimotheiaError::InvalidArgument(format!(
            "amount_usd must be over 0 and at most {MAX_AMOUNT_USD}, got {amount_usd}"
        )));
    }
    Ok(())
}

fn validate_template(template: &str) -> Result<(), TimotheiaError> {
    if template.is_empty()
        || template.len() > 64
        || !template
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    {
        return Err(TimotheiaError::InvalidArgument(format!(
            "template must be a non-empty lowercase snake_case id, got {template:?}"
        )));
    }
    Ok(())
}

/// GETs a public Timotheia endpoint and parses the JSON body.
async fn get_json(path: &str) -> Result<Value, TimotheiaError> {
    let response = reqwest::Client::new()
        .get(format!("{API_BASE}{path}"))
        .send()
        .await?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(TimotheiaError::Status {
            status: status.as_u16(),
            body,
        });
    }
    Ok(response.json().await?)
}

/// POSTs a JSON body to a Timotheia endpoint and parses the JSON reply.
async fn post_json(path: &str, body: &Value) -> Result<Value, TimotheiaError> {
    let response = reqwest::Client::new()
        .post(format!("{API_BASE}{path}"))
        .json(body)
        .send()
        .await?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(TimotheiaError::Status {
            status: status.as_u16(),
            body,
        });
    }
    Ok(response.json().await?)
}

/// Builds the `POST /api/v1/settle-plan` body, leaving out fields the
/// caller did not set so the server applies its own defaults.
pub fn build_settle_plan_body(
    buyer: &str,
    seller: &str,
    amount_usd: f64,
    template: &str,
    arbiter: Option<&str>,
    terms: Option<&str>,
    spend_policy: Option<&Value>,
) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("buyer".to_string(), json!(buyer));
    map.insert("seller".to_string(), json!(seller));
    map.insert("amountUsd".to_string(), json!(amount_usd));
    map.insert("template".to_string(), json!(template));
    if let Some(arbiter) = arbiter {
        map.insert("arbiter".to_string(), json!(arbiter));
    }
    if let Some(terms) = terms {
        map.insert("terms".to_string(), json!(terms));
    }
    if let Some(spend_policy) = spend_policy {
        map.insert("spendPolicy".to_string(), spend_policy.clone());
    }
    Value::Object(map)
}

/// Keeps the fields of a settle-plan reply an agent needs to decide
/// whether to fund the deal, and drops the rest.
pub fn summarize_plan(plan: &Value) -> Value {
    json!({
        "ok": plan.get("ok"),
        "settlementChain": plan.get("settlementChain"),
        "settlementAsset": plan.get("settlementAsset"),
        "settlementToken": plan.get("settlementToken"),
        "amount": plan.get("amount"),
        "amountUsd": plan.get("amountUsd"),
        "steps": plan.get("steps"),
        "risks": plan.get("risks"),
        "estimatedFeesUsd": plan.get("estimatedFeesUsd"),
        "why": plan.get("why"),
        "spendPolicy": plan.get("spendPolicy"),
    })
}

/// Keeps the decision of a policy-check reply: whether the spend is
/// allowed, what denies it, and the usage it was evaluated against.
pub fn summarize_decision(reply: &Value) -> Value {
    let decision = reply.get("decision").cloned().unwrap_or(Value::Null);
    json!({
        "allow": decision.get("allow"),
        "denials": decision.get("denials"),
        "policyHash": decision.get("policyHash"),
        "evaluatedAt": decision.get("evaluatedAt"),
        "usage": decision.get("usage"),
    })
}

/// Keeps the fields of an agent record an agent needs before funding a
/// deal with that wallet, and drops the rest.
pub fn summarize_reputation(record: &Value) -> Value {
    json!({
        "wallet": record.get("wallet"),
        "completionRate": record.get("completionRate"),
        "uniqueCounterparties": record.get("uniqueCounterparties"),
        "firstSeen": record.get("firstSeen"),
        "largestSettled": record.get("largestSettled"),
        "score": record.get("score"),
        "perChain": record.get("perChain"),
    })
}

#[derive(Deserialize, Serialize)]
pub struct SettlePlanArgs {
    /// Buyer wallet address (0x).
    pub buyer: String,
    /// Seller wallet address (0x).
    pub seller: String,
    /// Deal amount in USD.
    pub amount_usd: f64,
    /// Settlement template id, e.g. "arbiter_escrow". Defaults to it.
    pub template: Option<String>,
    /// Arbiter wallet address (0x), for templates that need one.
    pub arbiter: Option<String>,
    /// What the seller must deliver, in plain words.
    pub terms: Option<String>,
    /// Optional spend policy object evaluated against the plan.
    pub spend_policy: Option<Value>,
}

/// Plans a deal with `POST /api/v1/settle-plan` and returns the plan.
#[derive(Deserialize, Serialize)]
pub struct SettlePlan;

impl Tool for SettlePlan {
    const NAME: &'static str = "timotheia_settle_plan";
    type Error = TimotheiaError;
    type Args = SettlePlanArgs;
    type Output = Value;

    fn description(&self) -> String {
        "Plan a Timotheia deal from a template: returns the settlement \
         chain, asset, steps, risks and estimated fees for a buyer, seller \
         and USD amount. The plan is read-only; it never moves funds and \
         the buyer's own wallet must sign and send every transaction that \
         executes it. Confirm any spend policy with \
         timotheia_policy_check before funding."
            .to_string()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "buyer": {
                    "type": "string",
                    "description": "Buyer wallet address (0x)."
                },
                "seller": {
                    "type": "string",
                    "description": "Seller wallet address (0x)."
                },
                "amount_usd": {
                    "type": "number",
                    "description": "Deal amount in USD, over 0 and at most 10000."
                },
                "template": {
                    "type": "string",
                    "description": "Settlement template id, e.g. arbiter_escrow. Defaults to arbiter_escrow."
                },
                "arbiter": {
                    "type": "string",
                    "description": "Arbiter wallet address (0x), for templates that need one."
                },
                "terms": {
                    "type": "string",
                    "description": "What the seller must deliver, in plain words."
                },
                "spend_policy": {
                    "type": "object",
                    "description": "Optional spend policy object evaluated against the plan, e.g. {\"maxUsd\": 50}."
                }
            },
            "required": ["buyer", "seller", "amount_usd"]
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        validate_address(&args.buyer, "buyer")?;
        validate_address(&args.seller, "seller")?;
        validate_amount_usd(args.amount_usd)?;
        let template = args.template.as_deref().unwrap_or("arbiter_escrow");
        validate_template(template)?;
        if let Some(arbiter) = args.arbiter.as_deref() {
            validate_address(arbiter, "arbiter")?;
        }
        if let Some(terms) = args.terms.as_deref()
            && (terms.is_empty() || terms.len() > 500)
        {
            return Err(TimotheiaError::InvalidArgument(
                "terms must be non-empty and at most 500 characters".to_string(),
            ));
        }

        let body = build_settle_plan_body(
            &args.buyer,
            &args.seller,
            args.amount_usd,
            template,
            args.arbiter.as_deref(),
            args.terms.as_deref(),
            args.spend_policy.as_ref(),
        );
        let plan = post_json("/api/v1/settle-plan", &body).await?;
        Ok(summarize_plan(&plan))
    }
}

#[derive(Deserialize, Serialize)]
pub struct PolicyCheckArgs {
    /// Spend policy object to evaluate, e.g. {"maxUsd": 50}.
    pub policy: Value,
    /// Settlement chain.
    pub chain: String,
    /// Asset symbol, e.g. "usdc".
    pub asset: String,
    /// Request amount in USD.
    pub amount_usd: f64,
}

/// Checks a spend policy with `POST /api/v1/policy/check`.
#[derive(Deserialize, Serialize)]
pub struct PolicyCheck;

impl Tool for PolicyCheck {
    const NAME: &'static str = "timotheia_policy_check";
    type Error = TimotheiaError;
    type Args = PolicyCheckArgs;
    type Output = Value;

    fn description(&self) -> String {
        "Ask whether a Timotheia spend policy allows a request, before \
         anything is signed. Returns whether the spend is allowed, the \
         denials when it is not, and the usage it was evaluated against. \
         This is the check that decides whether a spend is allowed."
            .to_string()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "policy": {
                    "type": "object",
                    "description": "Spend policy object to evaluate, e.g. {\"maxUsd\": 50} or {\"requireEvaluator\": true}."
                },
                "chain": {
                    "type": "string",
                    "enum": CHAINS,
                    "description": "Settlement chain."
                },
                "asset": {
                    "type": "string",
                    "description": "Asset symbol, e.g. usdc."
                },
                "amount_usd": {
                    "type": "number",
                    "description": "Request amount in USD, over 0 and at most 10000."
                }
            },
            "required": ["policy", "chain", "asset", "amount_usd"]
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        if !args.policy.is_object() {
            return Err(TimotheiaError::InvalidArgument(
                "policy must be a JSON object".to_string(),
            ));
        }
        validate_chain(&args.chain)?;
        if args.asset.is_empty() || args.asset.len() > 32 {
            return Err(TimotheiaError::InvalidArgument(
                "asset must be a non-empty symbol of at most 32 characters".to_string(),
            ));
        }
        validate_amount_usd(args.amount_usd)?;

        let body = json!({
            "policy": args.policy,
            "request": {
                "chain": args.chain,
                "asset": args.asset,
                "amountUsd": args.amount_usd,
            },
        });
        let reply = post_json("/api/v1/policy/check", &body).await?;
        Ok(summarize_decision(&reply))
    }
}

#[derive(Deserialize, Serialize)]
pub struct CounterpartyReputationArgs {
    /// Wallet address to check.
    pub wallet: String,
    /// Optional comma-separated chains to limit the record to, e.g.
    /// "robinhood,base".
    pub chains: Option<String>,
}

/// Reads a counterparty's record from `GET /api/v1/agents/{wallet}`.
#[derive(Deserialize, Serialize)]
pub struct CounterpartyReputation;

impl Tool for CounterpartyReputation {
    const NAME: &'static str = "timotheia_counterparty_reputation";
    type Error = TimotheiaError;
    type Args = CounterpartyReputationArgs;
    type Output = Value;

    fn description(&self) -> String {
        "Read one wallet's Timotheia reputation before funding a deal \
         with it: settled deals, completion rate, counterparties and \
         volume, recomputed from the chain. Read-only; it cannot attest, \
         release or refund."
            .to_string()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "wallet": {
                    "type": "string",
                    "description": "Wallet address to check."
                },
                "chains": {
                    "type": "string",
                    "description": "Optional comma-separated chains to limit the record to, e.g. robinhood,base."
                }
            },
            "required": ["wallet"]
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        // The wallet goes into the URL path, so keep it to one token with
        // no whitespace or path separators instead of trusting
        // model-supplied text.
        if args.wallet.is_empty()
            || args.wallet.len() > 64
            || args.wallet.chars().any(|c| c.is_whitespace() || c == '/')
        {
            return Err(TimotheiaError::InvalidArgument(
                "wallet must be a single address with no whitespace or '/'".to_string(),
            ));
        }
        let mut path = format!("/api/v1/agents/{}", args.wallet);
        if let Some(chains) = args.chains.as_deref() {
            let selected: Vec<&str> = chains.split(',').map(str::trim).collect();
            if selected.is_empty() || selected.iter().any(|c| !CHAINS.contains(c)) {
                return Err(TimotheiaError::InvalidArgument(format!(
                    "chains must be a comma-separated subset of {CHAINS:?}, got {chains:?}"
                )));
            }
            path.push_str(&format!("?chains={}", selected.join(",")));
        }

        let record = get_json(&path).await?;
        Ok(summarize_reputation(&record))
    }
}

#[cfg(test)]
mod tests;
