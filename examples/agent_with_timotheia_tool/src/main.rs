//! Demonstrates a Rig tool backed by a public HTTP API: the agent can look
//! up Timotheia escrow templates (delivery-vs-payment, agreements, streams)
//! through the read-only `GET /api/v1/templates` endpoint.
//!
//! The tool needs no API key and never signs or sends a transaction; it
//! only reads the public template catalogue so the model can explain which
//! template fits a trade before any wallet is involved.
//! Requires `OPENAI_API_KEY` for the model call.

use anyhow::{Context, Result};
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::{DynamicTool, ToolExecutionError};

const TEMPLATES_URL: &str = "https://api.timotheia.com/api/v1/templates";

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TemplateArgs {
    /// Optional template name to look up, e.g. "delivery_vs_payment".
    /// Omit to list every template.
    name: Option<String>,
}

/// Fetch the template catalogue and render it as one line per template:
/// `name — title: description`. Pure formatting lives in
/// [`summarize_templates`] so it can be unit-tested without the network.
async fn fetch_templates(name: Option<String>) -> Result<String> {
    let catalogue: serde_json::Value = reqwest::get(TEMPLATES_URL)
        .await
        .context("requesting the Timotheia template catalogue")?
        .error_for_status()
        .context("Timotheia template catalogue returned an error status")?
        .json()
        .await
        .context("decoding the Timotheia template catalogue")?;
    Ok(summarize_templates(&catalogue, name.as_deref()))
}

fn summarize_templates(catalogue: &serde_json::Value, name: Option<&str>) -> String {
    let Some(templates) = catalogue.get("templates").and_then(|t| t.as_array()) else {
        return "The template catalogue had no `templates` list.".to_string();
    };
    let lines: Vec<String> = templates
        .iter()
        .filter(|template| {
            name.is_none_or(|wanted| template.get("name").and_then(|n| n.as_str()) == Some(wanted))
        })
        .map(|template| {
            let field = |key: &str| {
                template
                    .get(key)
                    .and_then(|value| value.as_str())
                    .unwrap_or_default()
            };
            format!(
                "{} — {}: {}",
                field("name"),
                field("title"),
                field("description")
            )
        })
        .collect();
    if lines.is_empty() {
        match name {
            Some(wanted) => format!("No Timotheia template named `{wanted}`."),
            None => "The Timotheia template catalogue is empty.".to_string(),
        }
    } else {
        lines.join("\n")
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct(
            "You help users pick an escrow template for agent-to-agent trades. \
             Use the timotheia_templates tool before answering, and only \
             recommend templates it returns.",
        )
        .tools([DynamicTool::typed(
            "timotheia_templates",
            "List Timotheia escrow templates, or look one up by name. \
             Read-only; no wallet or API key involved.",
            |args: TemplateArgs| async move {
                fetch_templates(args.name)
                    .await
                    .map_err(|error| ToolExecutionError::network(error.to_string()))
            },
        )?])
        .max_tokens(1024)
        .max_turns(3)
        .prompt(
            "I want to sell tokens to another agent and only get paid when \
             they are delivered. Which Timotheia template fits, and why?",
        )
        .await?;
    println!("{response}");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::summarize_templates;
    use serde_json::json;

    fn catalogue() -> serde_json::Value {
        json!({
            "templates": [
                {
                    "name": "delivery_vs_payment",
                    "title": "Delivery vs payment",
                    "description": "Both sides settle in one atomic transaction."
                },
                {
                    "name": "stream",
                    "title": "Streaming payments",
                    "description": "Pay per second until the stream ends."
                }
            ]
        })
    }

    #[test]
    fn lists_every_template_without_a_filter() {
        let summary = summarize_templates(&catalogue(), None);
        assert!(summary.contains("delivery_vs_payment — Delivery vs payment"));
        assert!(summary.contains("stream — Streaming payments"));
    }

    #[test]
    fn filters_to_one_template_by_name() {
        let summary = summarize_templates(&catalogue(), Some("stream"));
        assert!(summary.contains("stream — Streaming payments"));
        assert!(!summary.contains("delivery_vs_payment"));
    }

    #[test]
    fn reports_an_unknown_template_name() {
        let summary = summarize_templates(&catalogue(), Some("nope"));
        assert_eq!(summary, "No Timotheia template named `nope`.");
    }

    #[test]
    fn tolerates_a_catalogue_without_templates() {
        let summary = summarize_templates(&json!({}), None);
        assert_eq!(summary, "The template catalogue had no `templates` list.");
    }
}
