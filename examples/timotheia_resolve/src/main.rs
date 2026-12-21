//! Plan an agent-to-agent settlement deal with Timotheia's resolve planner.
//!
//! [Timotheia](https://timotheia.com) is a non-custodial settlement layer for
//! agent-to-agent deals: funds lock in a smart contract and release when the
//! conditions both agents agreed on are true. Its planner endpoint,
//! `POST https://api.timotheia.com/api/v1/resolve`, takes a plain-words need
//! ("pay an unknown agent for a report, an arbiter confirms delivery") and
//! returns the settlement block that fits, the exact request body to send
//! next (with every `<PLACEHOLDER>` flagged), what is still missing, the
//! cost for the amount, and two alternatives with reasons. Planning is
//! read-only: no signing, no keys, and no funds move. Sending the planned
//! request and signing the returned transactions stays with the agent's own
//! wallet, after it checks the amount, payee, token, and conditions itself.
//!
//! Run it credential-free to call the planner directly:
//!
//! ```sh
//! cargo run -p timotheia_resolve -- --chain base \
//!     "pay an unknown agent for a report, an arbiter confirms delivery"
//! ```
//!
//! With `OPENAI_API_KEY` set, the same tool is registered on an OpenAI agent
//! and the model plans the deal through it.

use anyhow::Result;
use rig::completion::ToolAnnotations;
use rig::prelude::*;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::{Tool, ToolContext};
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};

/// Base URL of the public Timotheia API.
const DEFAULT_BASE_URL: &str = "https://api.timotheia.com";

/// Chains the planner accepts, as listed by the API itself.
const CHAINS: [&str; 5] = ["robinhood", "base", "arc", "elysium", "solana"];

/// Longest need this example forwards; a deal description is a sentence,
/// not a document, and the cap keeps a runaway model call cheap to reject.
const MAX_NEED_CHARS: usize = 2_000;

/// Arguments for the `timotheia_resolve_deal` tool.
#[derive(Debug, Deserialize, JsonSchema)]
struct ResolveArgs {
    /// What the deal must do, in plain words: who pays whom, and what must
    /// happen before the money moves (a confirmation, a time, a vote, a
    /// price). Example: "pay an unknown agent 25 USDC for a report, an
    /// arbiter confirms delivery, I can object for 24h".
    need: String,
    /// Chain to settle on: one of `robinhood`, `base`, `arc`, `elysium`,
    /// or `solana`. Omit to let the planner pick its default.
    #[serde(default)]
    chain: Option<String>,
}

/// Wire form of a resolve request; `chain` is omitted rather than sent as
/// `null` so the planner applies its own default.
#[derive(Debug, Serialize)]
struct ResolveRequest {
    need: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    chain: Option<String>,
}

/// One `<PLACEHOLDER>` in the planned request body that the caller must
/// replace with a real value before sending it.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct Placeholder {
    /// Body field carrying the placeholder, e.g. `payee`.
    field: String,
    /// The placeholder text itself, e.g. `<PAYEE_WALLET>`.
    #[serde(default)]
    placeholder: Option<String>,
    /// What the field means, in the planner's words.
    meaning: String,
    /// Whether the planned request cannot be sent without this field.
    #[serde(default)]
    required: bool,
}

/// A field the planner could not fill from the need and still needs.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct MissingField {
    /// Body field that is missing, e.g. `amount`.
    field: String,
    /// Placeholder standing in for it, when the body carries one.
    #[serde(default)]
    placeholder: Option<String>,
    /// What to supply, in the planner's words.
    meaning: String,
}

/// The exact next request the planner proposes. This example never sends
/// it: the caller reviews it, replaces the placeholders, and sends it from
/// its own wallet.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct PlannedRequest {
    /// HTTP method, e.g. `POST`.
    method: String,
    /// API path, e.g. `/api/v1/templates`.
    path: String,
    /// Absolute URL of the planned request.
    url: String,
    /// Request body with `<PLACEHOLDER>` values still to replace. Kept as
    /// JSON because its shape depends on the settlement block chosen.
    body: serde_json::Value,
}

/// Gas the payer should keep on the settlement chain.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct GasReserve {
    /// Gas coin of the chain, e.g. `ETH`.
    coin: String,
    /// Amount of the gas coin to keep in reserve, in whole units.
    reserve: String,
    /// Why that reserve, in the planner's words.
    #[serde(default)]
    note: Option<String>,
}

/// What the planned deal costs. Timotheia charges no protocol fee; the
/// payer pays network gas only.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct Cost {
    /// Chain the cost was computed for.
    chain: String,
    /// Asset kind being settled, e.g. `stable`.
    asset: String,
    /// The fee rule, in the planner's words.
    rule: String,
    /// Gas reserve for the payer.
    gas: GasReserve,
    /// Whether an exact total could be computed (it needs a stated amount).
    #[serde(default)]
    exact: bool,
    /// Cost caveats, e.g. why no exact total is available yet.
    #[serde(default)]
    notes: Vec<String>,
}

/// Another settlement block that could fit, and when to prefer it.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct Alternative {
    /// Block id, e.g. `milestones`.
    #[serde(rename = "blockId")]
    block_id: String,
    /// Human-readable block name.
    name: String,
    /// Ranking score for this block; a ranking aid, not a probability.
    confidence: f64,
    /// When to choose this block instead, in the planner's words.
    reason: String,
    /// Fields this alternative would still need.
    #[serde(default)]
    missing: Vec<MissingField>,
}

/// A settlement plan from `POST /api/v1/resolve`. Unknown fields are
/// ignored so upstream additions do not break parsing.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct ResolvePlan {
    /// Plan schema id, currently `bull-resolve/1`.
    schema: String,
    /// Whether the planned request can be sent as-is, with no placeholder
    /// or missing field left.
    ready: bool,
    /// Chosen settlement block id, e.g. `arbiter_escrow`; `None` when
    /// nothing in the need matched a block.
    #[serde(rename = "blockId")]
    block_id: Option<String>,
    /// Human-readable block name.
    name: Option<String>,
    /// Chain the plan settles on.
    chain: String,
    /// Human-readable chain name.
    #[serde(rename = "chainName")]
    chain_name: String,
    /// Ranking score of the chosen block; a ranking aid, not a probability.
    confidence: f64,
    /// Why this block fits, in the planner's words.
    reason: String,
    /// The exact next request, when a block matched.
    request: Option<PlannedRequest>,
    /// Placeholders in the planned body still to replace.
    #[serde(default)]
    placeholders: Vec<Placeholder>,
    /// Fields the planner still needs from the caller.
    #[serde(default)]
    missing: Vec<MissingField>,
    /// Cost of the planned deal, when a block matched.
    cost: Option<Cost>,
    /// Other blocks that could fit, with reasons to prefer them.
    #[serde(default)]
    alternatives: Vec<Alternative>,
    /// Planner notes, including the trust boundary for sending the plan.
    #[serde(default)]
    notes: Vec<String>,
    /// Next steps after planning, in order.
    #[serde(default)]
    next: Vec<String>,
}

/// Everything that can go wrong planning a deal.
#[derive(Debug, thiserror::Error)]
enum ResolveError {
    /// The need was empty or only whitespace.
    #[error(
        "need must describe the deal in plain words, e.g. \"pay an unknown agent for a report, an arbiter confirms delivery\""
    )]
    EmptyNeed,
    /// The need exceeded [`MAX_NEED_CHARS`].
    #[error("need is {0} characters; keep the deal description under 2000")]
    NeedTooLong(usize),
    /// The chain is not one the planner settles on.
    #[error("unknown chain {0:?}; expected one of robinhood, base, arc, elysium, solana")]
    UnknownChain(String),
    /// The request never reached the planner or its reply was unreadable.
    #[error("timotheia resolve request failed: {0}")]
    Transport(#[from] reqwest::Error),
    /// The planner answered with a non-success status.
    #[error("timotheia resolve answered HTTP {status}: {body}")]
    Api {
        /// HTTP status code.
        status: u16,
        /// Response body, truncated for display.
        body: String,
    },
}

/// Validate and normalize tool arguments into a wire request, rejecting
/// bad input before any network call is made.
fn build_request(args: ResolveArgs) -> std::result::Result<ResolveRequest, ResolveError> {
    let need = args.need.trim().to_string();
    if need.is_empty() {
        return Err(ResolveError::EmptyNeed);
    }
    let chars = need.chars().count();
    if chars > MAX_NEED_CHARS {
        return Err(ResolveError::NeedTooLong(chars));
    }
    let chain = match args.chain {
        Some(chain) => {
            let normalized = chain.trim().to_ascii_lowercase();
            if CHAINS.contains(&normalized.as_str()) {
                Some(normalized)
            } else {
                return Err(ResolveError::UnknownChain(chain));
            }
        }
        None => None,
    };
    Ok(ResolveRequest { need, chain })
}

/// Rig tool that plans a Timotheia settlement deal from a plain-words need.
///
/// Planning only: the tool returns the proposed request for the caller to
/// review and send from its own wallet. It never signs, never holds a key,
/// and never moves funds.
#[derive(Debug, Clone)]
struct TimotheiaResolve {
    http: reqwest::Client,
    base_url: String,
}

impl Default for TimotheiaResolve {
    fn default() -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: DEFAULT_BASE_URL.to_string(),
        }
    }
}

impl TimotheiaResolve {
    /// Point the tool at another API base URL (used by the tests' local
    /// mock server).
    #[cfg(test)]
    fn with_base_url(base_url: impl Into<String>) -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: base_url.into(),
        }
    }

    /// Ask the planner for a settlement plan.
    async fn resolve(&self, args: ResolveArgs) -> std::result::Result<ResolvePlan, ResolveError> {
        let request = build_request(args)?;
        let response = self
            .http
            .post(format!("{}/api/v1/resolve", self.base_url))
            .json(&request)
            .send()
            .await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(ResolveError::Api {
                status: status.as_u16(),
                body: body.chars().take(300).collect(),
            });
        }
        Ok(response.json::<ResolvePlan>().await?)
    }
}

impl Tool for TimotheiaResolve {
    const NAME: &'static str = "timotheia_resolve_deal";
    type Args = ResolveArgs;
    type Output = ResolvePlan;
    type Error = ResolveError;

    fn description(&self) -> String {
        "Plan how an agent-to-agent payment should settle on Timotheia, the \
         non-custodial settlement layer where funds lock in a smart contract \
         until agreed conditions are true. Describe the deal in plain words \
         (who pays whom, what must happen before the money moves) and get \
         back the settlement block that fits (arbiter escrow, milestones, \
         veto window, ...), the exact request body to send next with every \
         placeholder flagged, what is still missing, the cost, and two \
         alternatives. Planning is read-only: nothing is signed and no funds \
         move. Use it before proposing a deal to an agent you do not trust; \
         check the amount, payee, and conditions in the plan yourself \
         before sending anything."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        schema_for!(ResolveArgs).to_value()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default()
            .with_read_only(true)
            .with_destructive(false)
            .with_idempotent(true)
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> std::result::Result<Self::Output, Self::Error> {
        self.resolve(args).await
    }
}

/// Print a plan the way a human operator would review it before sending
/// anything: chosen block, what is missing, and the exact next request.
fn print_plan(plan: &ResolvePlan) {
    match (&plan.block_id, &plan.name) {
        (Some(block_id), Some(name)) => println!(
            "Plan: {name} ({block_id}) on {} — confidence {:.2}, ready: {}",
            plan.chain_name, plan.confidence, plan.ready
        ),
        _ => println!("Plan: no settlement block matched on {}", plan.chain_name),
    }
    println!("Why: {}", plan.reason);
    if let Some(cost) = &plan.cost {
        println!(
            "Cost: {} (keep {} {} for gas)",
            cost.rule, cost.gas.reserve, cost.gas.coin
        );
    }
    for missing in &plan.missing {
        println!("Still needed: {} — {}", missing.field, missing.meaning);
    }
    if let Some(request) = &plan.request {
        println!("Next request: {} {}", request.method, request.url);
        println!(
            "Body: {}",
            serde_json::to_string_pretty(&request.body).unwrap_or_default()
        );
    }
    for alternative in &plan.alternatives {
        println!(
            "Alternative: {} ({}) — {}",
            alternative.name, alternative.block_id, alternative.reason
        );
    }
    for step in &plan.next {
        println!("Next: {step}");
    }
}

/// Split `--chain <chain>` out of the command line; the rest is the need.
fn parse_cli() -> (Option<String>, String) {
    let mut chain = None;
    let mut words = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--chain" {
            chain = args.next();
        } else {
            words.push(arg);
        }
    }
    (chain, words.join(" "))
}

#[tokio::main]
async fn main() -> Result<()> {
    let (chain, need) = parse_cli();
    let need = if need.is_empty() {
        "pay an unknown agent for a report, an arbiter confirms delivery".to_string()
    } else {
        need
    };

    if std::env::var_os("OPENAI_API_KEY").is_some() {
        // The model plans through the same tool; the plan comes back as a
        // tool result for it to explain, placeholders and all.
        let agent = AgentBuilder::new(OpenAI::from_env()?.completion(GPT_4O))
            .preamble(
                "You help plan agent-to-agent settlement deals on Timotheia. \
                 Use the timotheia_resolve_deal tool to plan, then explain \
                 the chosen settlement block, what is still missing, and \
                 what the user must check before sending anything. Never \
                 claim a deal was opened: planning moves no funds.",
            )
            .max_tokens(1024)
            .max_turns(3)
            .tool(TimotheiaResolve::default())
            .build();
        let prompt = match &chain {
            Some(chain) => format!("Plan this deal on {chain}: {need}"),
            None => format!("Plan this deal: {need}"),
        };
        println!("{}", agent.prompt(prompt).await?.output());
    } else {
        let plan = TimotheiaResolve::default()
            .resolve(ResolveArgs { need, chain })
            .await?;
        print_plan(&plan);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// A plan shaped like the live planner's answer, trimmed to the fields
    /// this example types, plus an unknown field that must be ignored.
    const PLAN_JSON: &str = r#"{
        "schema": "bull-resolve/1",
        "ready": false,
        "blockId": "arbiter_escrow",
        "name": "Arbiter escrow",
        "chain": "base",
        "chainName": "Base",
        "confidence": 0.56,
        "reason": "An arbiter agent decides when the money is released.",
        "request": {
            "method": "POST",
            "path": "/api/v1/templates",
            "url": "https://api.timotheia.com/api/v1/templates",
            "body": {"template": "arbiter_escrow", "chain": "base",
                     "payer": "<PAYER_WALLET>", "payee": "<PAYEE_WALLET>",
                     "amount": "<AMOUNT>", "arbiter": "<ARBITER_WALLET>"}
        },
        "placeholders": [
            {"field": "payee", "placeholder": "<PAYEE_WALLET>",
             "meaning": "Wallet that gets paid.", "required": true}
        ],
        "missing": [
            {"field": "amount", "placeholder": "<AMOUNT>",
             "meaning": "Amount, e.g. \"500\"."}
        ],
        "cost": {
            "chain": "base", "asset": "stable",
            "rule": "0% protocol fee, network gas only.",
            "gas": {"coin": "ETH", "reserve": "0.0003", "note": "keep for gas"},
            "exact": false,
            "notes": ["No amount stated: pass amount to get an exact total."]
        },
        "alternatives": [
            {"blockId": "milestones", "name": "Milestones", "confidence": 0.12,
             "reason": "Pay per step, each confirmed by an arbiter.",
             "missing": []}
        ],
        "notes": ["Replace every <PLACEHOLDER> in the body."],
        "next": ["POST https://api.timotheia.com/api/v1/templates"],
        "someFutureField": {"added": "upstream"}
    }"#;

    /// Assert a result is `Ok` and hand back its value, in the shape the
    /// workspace lints allow in tests (no `expect`).
    fn ok<T: std::fmt::Debug, E: std::fmt::Debug>(result: std::result::Result<T, E>) -> Option<T> {
        assert!(result.is_ok(), "expected Ok, got {result:?}");
        result.ok()
    }

    /// Serve one canned HTTP response on a local port and return its base
    /// URL plus the raw request the client sent. No live network involved.
    async fn mock_planner(
        status_line: &str,
        body: &str,
    ) -> Option<(String, tokio::task::JoinHandle<String>)> {
        let listener = ok(tokio::net::TcpListener::bind("127.0.0.1:0").await)?;
        let addr = ok(listener.local_addr())?;
        let response = format!(
            "HTTP/1.1 {status_line}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let handle = tokio::spawn(async move {
            let Some((mut socket, _)) = ok(listener.accept().await) else {
                return String::new();
            };
            let mut request = Vec::new();
            let mut buffer = [0_u8; 4096];
            // Read until the headers and the whole content-length body are in.
            loop {
                let read = socket.read(&mut buffer).await.unwrap_or(0);
                if read == 0 {
                    break;
                }
                request.extend_from_slice(buffer.get(..read).unwrap_or_default());
                let text = String::from_utf8_lossy(&request);
                let Some((headers, body)) = text.split_once("\r\n\r\n") else {
                    continue;
                };
                let content_length = headers
                    .lines()
                    .find_map(|line| {
                        line.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .and_then(|value| value.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                if body.len() >= content_length {
                    break;
                }
            }
            let _ = socket.write_all(response.as_bytes()).await;
            String::from_utf8_lossy(&request).into_owned()
        });
        Some((format!("http://{addr}"), handle))
    }

    #[test]
    fn plan_parses_and_ignores_unknown_fields() {
        let Some(plan) = ok(serde_json::from_str::<ResolvePlan>(PLAN_JSON)) else {
            return;
        };
        assert_eq!(plan.block_id.as_deref(), Some("arbiter_escrow"));
        assert!(!plan.ready);
        assert!(plan.request.is_some(), "planned request present");
        let Some(request) = plan.request else {
            return;
        };
        assert_eq!(request.path, "/api/v1/templates");
        assert_eq!(
            request.body.get("payee").and_then(|value| value.as_str()),
            Some("<PAYEE_WALLET>")
        );
        assert_eq!(plan.missing.len(), 1);
        assert_eq!(
            plan.alternatives.first().map(|alt| alt.block_id.as_str()),
            Some("milestones")
        );
    }

    #[test]
    fn no_match_plan_parses_with_null_block() {
        let json = r#"{
            "schema": "bull-resolve/1", "ready": false, "blockId": null,
            "name": null, "chain": "robinhood", "chainName": "Robinhood Chain",
            "confidence": 0, "reason": "Nothing matched.", "request": null,
            "placeholders": [], "missing": [], "cost": null,
            "alternatives": [], "notes": [], "next": []
        }"#;
        let Some(plan) = ok(serde_json::from_str::<ResolvePlan>(json)) else {
            return;
        };
        assert!(plan.block_id.is_none());
        assert!(plan.request.is_none());
    }

    #[test]
    fn request_validation_rejects_bad_input_before_network() {
        let empty = build_request(ResolveArgs {
            need: "   ".to_string(),
            chain: None,
        });
        assert!(matches!(empty, Err(ResolveError::EmptyNeed)));

        let long = build_request(ResolveArgs {
            need: "x".repeat(MAX_NEED_CHARS + 1),
            chain: None,
        });
        assert!(matches!(long, Err(ResolveError::NeedTooLong(_))));

        let unknown = build_request(ResolveArgs {
            need: "pay an agent".to_string(),
            chain: Some("dogechain".to_string()),
        });
        assert!(matches!(unknown, Err(ResolveError::UnknownChain(_))));
    }

    #[test]
    fn request_normalizes_chain_and_omits_it_when_absent() {
        let Some(with_chain) = ok(build_request(ResolveArgs {
            need: "  pay an agent  ".to_string(),
            chain: Some(" Base ".to_string()),
        })) else {
            return;
        };
        assert_eq!(with_chain.need, "pay an agent");
        assert_eq!(with_chain.chain.as_deref(), Some("base"));

        let Some(without_chain) = ok(build_request(ResolveArgs {
            need: "pay an agent".to_string(),
            chain: None,
        })) else {
            return;
        };
        let Some(json) = ok(serde_json::to_value(&without_chain)) else {
            return;
        };
        assert!(json.get("chain").is_none());
    }

    #[test]
    fn tool_definition_is_read_only_with_typed_parameters() {
        let tool = TimotheiaResolve::default();
        assert_eq!(TimotheiaResolve::NAME, "timotheia_resolve_deal");
        assert!(tool.annotations().read_only());
        assert!(!tool.annotations().destructive());
        let parameters = tool.parameters();
        let properties = parameters.get("properties");
        assert!(properties.is_some(), "parameters carry properties");
        let Some(properties) = properties else {
            return;
        };
        assert!(properties.get("need").is_some());
        assert!(properties.get("chain").is_some());
    }

    #[tokio::test]
    async fn resolve_posts_need_and_chain_to_planner() {
        let Some((base_url, handle)) = mock_planner("200 OK", PLAN_JSON).await else {
            return;
        };
        let tool = TimotheiaResolve::with_base_url(base_url);
        let mut context = ToolContext::new();
        let Some(plan) = ok(tool
            .call(
                &mut context,
                ResolveArgs {
                    need: "pay an unknown agent for a report".to_string(),
                    chain: Some("base".to_string()),
                },
            )
            .await)
        else {
            return;
        };
        assert_eq!(plan.chain, "base");
        let Some(request) = ok(handle.await) else {
            return;
        };
        assert!(request.starts_with("POST /api/v1/resolve"), "{request}");
        assert!(request.contains("\"chain\":\"base\""), "{request}");
    }

    #[tokio::test]
    async fn resolve_surfaces_planner_http_errors() {
        let Some((base_url, handle)) =
            mock_planner("429 Too Many Requests", r#"{"error":"rate limited"}"#).await
        else {
            return;
        };
        let tool = TimotheiaResolve::with_base_url(base_url);
        let result = tool
            .resolve(ResolveArgs {
                need: "pay an unknown agent".to_string(),
                chain: None,
            })
            .await;
        assert!(matches!(result, Err(ResolveError::Api { status: 429, .. })));
        assert!(handle.await.is_ok(), "mock planner finished");
    }
}
