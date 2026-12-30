//! Use a ChatGPT plan for inference with a Sign in with ChatGPT OAuth token.
//!
//! Obtain and refresh the token through OpenAI's [open-source sign-in flow](https://developers.openai.com/siwc/token-sharing-open-source/sign-in),
//! including ID-token verification and the `chatgpt.tokens.use.direct` grant.
//! Requests stream over HTTP. Rig groups local functions and custom tools in the `rig` namespace.
//! Tool choice accepts `auto`, `none`, or `required`.
//!
//! ```no_run
//! use rig_core::providers::chatgpt::siwc;
//! # fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let model = siwc::from_env()?.completion("gpt-6.1-sol");
//! # let _ = model;
//! # Ok(())
//! # }
//! ```

use crate::error::EncodeError;
use crate::json_utils::Lenient;
use crate::model::{ModelInfo, ModelList};
use crate::providers::internal::object;
use crate::providers::openai::responses_api::SystemInstructionsPlacement;
use crate::providers::openai::wire::{
    Dialect, DialectHooks, Quirks, ResponsesContract, ResponsesQuirks, Route,
};
use serde_json::{Map, Value};

/// The ChatGPT plan Responses endpoint. Reads `CHATGPT_SIWC_ACCESS_TOKEN`,
/// authorized for `https://api.openai.com/v1`, with no endpoint environment override.
pub const DIALECT: Dialect = Dialect {
    request_id_header: Some("x-request-id"),
    quirks: Quirks {
        hooks: Some(&HOOKS),
        completion_route: Route::Responses,
        accepts_file_ids: false,
        catalog_priced: false,
        responses: ResponsesQuirks {
            system_instructions: SystemInstructionsPlacement::AllInstructions,
            system_role: "developer",
            contract: ResponsesContract::Siwc,
            ..ResponsesQuirks::openai()
        },
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        "chatgpt-siwc",
        "https://api.openai.com/v1",
        "CHATGPT_SIWC_ACCESS_TOKEN",
    )
};

crate::client::macros::vendor!(DIALECT, "Sign in with ChatGPT");

const TOOL_NAMESPACE: &str = "rig";

static HOOKS: DialectHooks = DialectHooks {
    default_endpoint: None,
    model_route: None,
    completion_envelope: None,
    modality_envelope: None,
    model_listing: Some(catalogue),
};

fn catalogue(event: Value) -> ModelList {
    let models = event
        .arr("models")
        .iter()
        .filter(|model| model.str("visibility") == Some("list"))
        .filter_map(|model| {
            let mut info = ModelInfo::from_id(model.str("slug")?);
            info.name = model.str("display_name").map(str::to_owned);
            Some(info)
        })
        .collect();
    ModelList::new(models)
}

pub(crate) fn rewrite(body: &mut Map<String, Value>) -> Result<(), EncodeError> {
    if body.get("tool_choice").is_some_and(Value::is_object) {
        return Err(EncodeError::request(
            "SIWC tool choice must be auto, none, or required",
        ));
    }
    for field in [
        "background",
        "conversation",
        "max_output_tokens",
        "max_tool_calls",
        "metadata",
        "moderation",
        "multi_agent",
        "previous_response_id",
        "prompt",
        "prompt_cache_retention",
        "safety_identifier",
        "temperature",
        "top_logprobs",
        "top_p",
        "truncation",
        "user",
    ] {
        crate::json_utils::remove_preserving_order(body, field);
    }
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return Ok(());
    };
    if tools.is_empty() {
        return Ok(());
    }
    if !tools
        .iter()
        .all(|tool| matches!(tool.str("type"), Some("function" | "custom")))
    {
        return Err(EncodeError::request(
            "SIWC supports only local functions and custom tools",
        ));
    }
    let local = std::mem::take(tools);
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        for item in input.iter_mut().filter_map(Value::as_object_mut) {
            if calls_declared_tool(item, &local) {
                item.entry("namespace")
                    .or_insert_with(|| TOOL_NAMESPACE.into());
            }
        }
    }
    let namespace = object! {
        "type": "namespace",
        "name": TOOL_NAMESPACE,
        "description": "Tools provided by the application.",
        "tools": Value::Array(local)
    };
    body.insert("tools".into(), Value::Array(vec![namespace]));
    Ok(())
}

fn calls_declared_tool(item: &Map<String, Value>, tools: &[Value]) -> bool {
    matches!(
        item.get("type").and_then(Value::as_str),
        Some("function_call" | "custom_tool_call")
    ) && item
        .get("name")
        .is_some_and(|name| tools.iter().any(|tool| tool.get("name") == Some(name)))
}

#[cfg(test)]
mod tests;
