//! Demonstrates read-only Rig tools backed by a public HTTP API: before an
//! agent trusts a settlement contract address someone handed it, the agent
//! checks the address against Timotheia's published official-contract list
//! (`GET /api/v1/verify`) and reads the escrow solvency invariant
//! (`GET /api/v1/health/invariants`).
//!
//! Both tools are GET-only. They need no API key, hold no wallet, and never
//! sign or send a transaction; they only answer "is this address official?"
//! and "do contract balances cover open obligations?" so the model can
//! refuse an impostor address before any funds move.
//! Requires `OPENAI_API_KEY` for the model call.

use anyhow::{Context, Result};
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::{DynamicTool, ToolExecutionError};

const VERIFY_URL: &str = "https://api.timotheia.com/api/v1/verify";
const INVARIANTS_URL: &str = "https://api.timotheia.com/api/v1/health/invariants";

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct VerifyArgs {
    /// Contract address to check, e.g. "0xb051549B70da74216468BdE2dbCBD0d7d2d5f5F9".
    address: String,
    /// Optional chain key to check on, e.g. "robinhood" or "base".
    /// Omit to check every chain Timotheia publishes.
    chain: Option<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct SolvencyArgs {}

/// Build the verify URL, rejecting anything that is not a plain address /
/// chain key so model-supplied text cannot smuggle extra query parameters.
fn verify_url(address: &str, chain: Option<&str>) -> Result<String, String> {
    let plain = |value: &str| {
        !value.is_empty()
            && value
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    };
    if !plain(address) {
        return Err(format!("`{address}` is not a plain contract address."));
    }
    match chain {
        Some(chain) if plain(chain) => Ok(format!("{VERIFY_URL}?address={address}&chain={chain}")),
        Some(chain) => Err(format!("`{chain}` is not a plain chain key.")),
        None => Ok(format!("{VERIFY_URL}?address={address}")),
    }
}

async fn fetch_json(url: &str, what: &str) -> Result<serde_json::Value> {
    reqwest::get(url)
        .await
        .with_context(|| format!("requesting {what}"))?
        .error_for_status()
        .with_context(|| format!("{what} returned an error status"))?
        .json()
        .await
        .with_context(|| format!("decoding {what}"))
}

/// Render a verify response as one verdict line. Pure formatting, so it can
/// be unit-tested without the network.
fn summarize_verify(response: &serde_json::Value) -> String {
    let field = |key: &str| {
        response
            .get(key)
            .and_then(|value| value.as_str())
            .unwrap_or_default()
    };
    if response.get("official").and_then(|v| v.as_bool()) == Some(true) {
        format!(
            "OFFICIAL: {} on {} is Timotheia's {} ({}), generation {}, \
             accepts new deals: {}.",
            field("address"),
            field("chain"),
            field("label"),
            field("role"),
            field("generation"),
            response
                .get("acceptsNewDeals")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        )
    } else {
        let reason = response
            .get("reason")
            .and_then(|r| r.get("message"))
            .and_then(|m| m.as_str())
            .unwrap_or("It is not in Timotheia's published official list.");
        format!(
            "NOT OFFICIAL: {} — {reason} Do not send funds to it.",
            field("address")
        )
    }
}

/// Render the solvency invariant as an overall verdict plus the chains the
/// check could not compute (reported as no-claim, never as a pass).
fn summarize_invariants(response: &serde_json::Value) -> String {
    let overall = response
        .get("overall")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let join = |key: &str| {
        response
            .get(key)
            .and_then(|v| v.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        item.as_str().map(str::to_string).or_else(|| {
                            item.get("chain")
                                .and_then(|c| c.as_str())
                                .map(str::to_string)
                        })
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default()
    };
    format!(
        "Solvency invariant overall: {overall} (as of {}). \
         Computed chains: {}. Not computed (no claim made): {}.",
        response
            .get("asOf")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown time"),
        join("computedChains"),
        join("notComputedChains"),
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct(
            "You help users avoid impostor settlement contracts. \
             Use the timotheia_verify_contract tool before trusting any \
             Timotheia contract address, and timotheia_solvency_check \
             before saying escrow funds are covered. Only report what \
             the tools return; a not-official verdict means warn the \
             user not to send funds.",
        )
        .tools([
            DynamicTool::typed(
                "timotheia_verify_contract",
                "Check whether an address is an official Timotheia \
                 settlement contract, optionally on one chain. \
                 Read-only; no wallet or API key involved.",
                |args: VerifyArgs| async move {
                    let url = verify_url(&args.address, args.chain.as_deref())
                        .map_err(ToolExecutionError::network)?;
                    let body = fetch_json(&url, "the Timotheia contract verify endpoint")
                        .await
                        .map_err(|error| ToolExecutionError::network(error.to_string()))?;
                    Ok(summarize_verify(&body))
                },
            )?,
            DynamicTool::typed(
                "timotheia_solvency_check",
                "Read Timotheia's escrow solvency invariant: whether \
                 contract balances cover open deal obligations, per \
                 chain. Read-only; no wallet or API key involved.",
                |_args: SolvencyArgs| async move {
                    let body = fetch_json(INVARIANTS_URL, "the Timotheia solvency invariant")
                        .await
                        .map_err(|error| ToolExecutionError::network(error.to_string()))?;
                    Ok(summarize_invariants(&body))
                },
            )?,
        ])
        .max_tokens(1024)
        .max_turns(4)
        .prompt(
            "Someone told me to fund the Timotheia escrow at \
             0xb051549B70da74216468BdE2dbCBD0d7d2d5f5F9 on robinhood. \
             Is that address official, and does the solvency check \
             currently hold?",
        )
        .await?;
    println!("{response}");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{summarize_invariants, summarize_verify, verify_url};
    use serde_json::json;

    #[test]
    fn builds_a_plain_verify_url() {
        assert_eq!(
            verify_url("0xabc123", Some("robinhood")).as_deref(),
            Ok("https://api.timotheia.com/api/v1/verify?address=0xabc123&chain=robinhood")
        );
        assert_eq!(
            verify_url("0xabc123", None).as_deref(),
            Ok("https://api.timotheia.com/api/v1/verify?address=0xabc123")
        );
    }

    #[test]
    fn rejects_query_smuggling() {
        assert!(verify_url("0xabc&chain=base", None).is_err());
        assert!(verify_url("0xabc", Some("base&admin=1")).is_err());
        assert!(verify_url("", None).is_err());
    }

    #[test]
    fn summarizes_an_official_contract() {
        let summary = summarize_verify(&json!({
            "official": true,
            "address": "0xabc123",
            "chain": "robinhood",
            "label": "Escrow (delivery_vs_payment), v5",
            "role": "escrow",
            "generation": "current",
            "acceptsNewDeals": true
        }));
        assert!(summary.starts_with("OFFICIAL: 0xabc123 on robinhood"));
        assert!(summary.contains("accepts new deals: true"));
    }

    #[test]
    fn warns_on_an_impostor_address() {
        let summary = summarize_verify(&json!({
            "official": false,
            "address": "0xdeadbeef",
            "reason": { "message": "This address is not an official Timotheia contract." }
        }));
        assert!(summary.starts_with("NOT OFFICIAL: 0xdeadbeef"));
        assert!(summary.contains("Do not send funds to it."));
    }

    #[test]
    fn summarizes_the_solvency_invariant() {
        let summary = summarize_invariants(&json!({
            "overall": "holds",
            "asOf": "2026-12-22T07:37:03.519Z",
            "computedChains": ["robinhood", "arc"],
            "notComputedChains": [{ "chain": "base", "status": "not_computed" }]
        }));
        assert!(summary.contains("overall: holds"));
        assert!(summary.contains("Computed chains: robinhood, arc"));
        assert!(summary.contains("no claim made): base"));
    }
}
