//! The Responses keys of OpenAI's options, and the reply fields only a
//! Responses reply carries.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::completion::Opt;
use crate::completion::provider_options::reply_field;

/// The keys only OpenAI's Responses route sends.
#[derive(Clone, Copy, Debug)]
pub struct OpenAiResponses(pub(super) ());

/// `input` items the caller built and holds, such as the window
/// `/responses/compact` returns, sent as given ahead of the items the
/// request's messages encode. The request's first tool results may answer
/// calls among them.
pub const INPUT: Opt<OpenAiResponses, Vec<Value>> = Opt::new(OpenAiResponses(()), &["input"]);
/// `reasoning.summary`, beside the `reasoning.effort` that
/// `GenerationOptions::reasoning` sends.
pub const REASONING_SUMMARY: Opt<OpenAiResponses, ReasoningSummary> =
    Opt::new(OpenAiResponses(()), &["reasoning", "summary"]);
/// `reasoning.mode`.
pub const REASONING_MODE: Opt<OpenAiResponses, ReasoningMode> =
    Opt::new(OpenAiResponses(()), &["reasoning", "mode"]);
/// `reasoning.context`.
pub const REASONING_CONTEXT: Opt<OpenAiResponses, ReasoningContext> =
    Opt::new(OpenAiResponses(()), &["reasoning", "context"]);
/// `include`: extra output to return. The wire adds
/// `reasoning.encrypted_content` itself when it replays reasoning.
pub const INCLUDE: Opt<OpenAiResponses, Vec<Include>> = Opt::new(OpenAiResponses(()), &["include"]);
/// `conversation`: the id of a stored conversation the request joins. The
/// history before it is then the provider's to hold.
pub const CONVERSATION: Opt<OpenAiResponses, String> =
    Opt::new(OpenAiResponses(()), &["conversation"]);
/// `truncation`: what the provider does when the input outgrows the
/// context window.
pub const TRUNCATION: Opt<OpenAiResponses, Truncation> =
    Opt::new(OpenAiResponses(()), &["truncation"]);
/// `context_management`: server-side compaction of the context.
pub const CONTEXT_MANAGEMENT: Opt<OpenAiResponses, Vec<ContextManagement>> =
    Opt::new(OpenAiResponses(()), &["context_management"]);
/// `prompt_cache_options.comparison_response_id`: an earlier response whose
/// cache use this one is compared with, beside the `ttl` and `mode` that
/// `GenerationOptions::cache` sends.
pub const PROMPT_CACHE_COMPARISON: Opt<OpenAiResponses, String> = Opt::new(
    OpenAiResponses(()),
    &["prompt_cache_options", "comparison_response_id"],
);
/// `background`: run the response asynchronously. HTTP only: a WebSocket
/// session refuses it through the request's
/// [`OnUnsupported`](crate::completion::OnUnsupported) policy.
pub const BACKGROUND: Opt<OpenAiResponses, bool> = Opt::new(OpenAiResponses(()), &["background"]);
/// `max_tool_calls`: the most built-in tool calls the response makes.
pub const MAX_TOOL_CALLS: Opt<OpenAiResponses, u32> =
    Opt::new(OpenAiResponses(()), &["max_tool_calls"]);
/// `top_logprobs`: 0 to 20 most likely tokens per position. A model that
/// samples only without reasoning refuses it while it reasons.
pub const TOP_LOGPROBS: Opt<OpenAiResponses, u8> = Opt::new(OpenAiResponses(()), &["top_logprobs"]);
/// `access_programs`: the access programs the request runs under.
pub const ACCESS_PROGRAMS: Opt<OpenAiResponses, AccessPrograms> =
    Opt::new(OpenAiResponses(()), &["access_programs"]);

/// How much of its reasoning the model summarizes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningSummary {
    /// The model's choice.
    Auto,
    /// A short summary.
    Concise,
    /// A detailed summary.
    Detailed,
}

/// The reasoning mode, independent of the effort. GPT-5.6 and later take
/// it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningMode {
    /// The default mode.
    Standard,
    /// Pro mode.
    Pro,
}

/// Which earlier turns' reasoning the model reuses. GPT-5.6 and later take
/// it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningContext {
    /// The model's choice.
    Auto,
    /// Reasoning from every earlier turn.
    AllTurns,
    /// Only the current turn's reasoning.
    CurrentTurn,
}

/// Extra output a response returns.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Include {
    /// `file_search_call.results`.
    #[serde(rename = "file_search_call.results")]
    FileSearchCallResults,
    /// `web_search_call.results`.
    #[serde(rename = "web_search_call.results")]
    WebSearchCallResults,
    /// `web_search_call.action.sources`.
    #[serde(rename = "web_search_call.action.sources")]
    WebSearchCallActionSources,
    /// `message.input_image.image_url`.
    #[serde(rename = "message.input_image.image_url")]
    MessageInputImageImageUrl,
    /// `computer_call_output.output.image_url`.
    #[serde(rename = "computer_call_output.output.image_url")]
    ComputerCallOutputOutputImageUrl,
    /// `code_interpreter_call.outputs`.
    #[serde(rename = "code_interpreter_call.outputs")]
    CodeInterpreterCallOutputs,
    /// `reasoning.encrypted_content`.
    #[serde(rename = "reasoning.encrypted_content")]
    ReasoningEncryptedContent,
    /// `message.output_text.logprobs`.
    #[serde(rename = "message.output_text.logprobs")]
    MessageOutputTextLogprobs,
}

/// What the provider does when the input outgrows the context window.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Truncation {
    /// Drop input items from the middle of the conversation.
    Auto,
    /// Fail the request.
    Disabled,
}

/// One `context_management` entry.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContextManagement {
    /// Compact the context once it reaches `compact_threshold` tokens, or
    /// at the provider's threshold.
    Compaction {
        /// The token count compaction starts at.
        #[serde(skip_serializing_if = "Option::is_none")]
        compact_threshold: Option<u32>,
    },
}

impl ContextManagement {
    /// Compaction at `threshold` tokens, or at the provider's threshold.
    pub fn compaction(threshold: Option<u32>) -> Self {
        Self::Compaction {
            compact_threshold: threshold,
        }
    }
}

/// The access programs a request runs under.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AccessPrograms {
    /// `cyber`: the cyber-security access program.
    pub cyber: CyberAccess,
}

impl AccessPrograms {
    /// The `cyber` program at `access`.
    pub fn cyber(access: CyberAccess) -> Self {
        Self { cyber: access }
    }
}

/// The cyber-security access program's level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CyberAccess {
    /// `standard`.
    Standard,
    /// `daybreak_blue`.
    DaybreakBlue,
    /// `daybreak_red`.
    DaybreakRed,
}

/// The `phase` of one `message` item of a Responses reply.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct ItemPhase {
    /// The item's `id`.
    pub id: String,
    /// The item's `phase`, such as `final_answer`, when it names one.
    pub phase: Option<String>,
}

/// The fields a Responses reply's envelope carries, as the OpenAI and
/// ChatGPT extras read them.
pub(crate) struct Envelope {
    pub(crate) service_tier: Option<String>,
    pub(crate) reasoning_effort: Option<String>,
    pub(crate) reasoning_summary: Option<String>,
    pub(crate) reasoning_mode: Option<String>,
    pub(crate) reasoning_context: Option<String>,
    pub(crate) prompt_cache_retention: Option<String>,
    pub(crate) incomplete_reason: Option<String>,
    pub(crate) phases: Option<Vec<ItemPhase>>,
}

impl Envelope {
    /// The envelope of `raw`. A `reasoning` that is not an object, as a
    /// compatible server's text reasoning, gives no reasoning fields.
    pub(crate) fn from_reply(raw: &Value) -> Result<Self, serde_json::Error> {
        let reasoning = raw.get("reasoning").filter(|value| value.is_object());
        let reasoning = |key: &str| match reasoning {
            Some(reasoning) => reply_field::<String>(reasoning, &format!("/{key}")),
            None => Ok(None),
        };
        let messages = raw
            .get("output")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
            .map(ItemPhase::deserialize)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            service_tier: reply_field(raw, "/service_tier")?,
            reasoning_effort: reasoning("effort")?,
            reasoning_summary: reasoning("summary")?,
            reasoning_mode: reasoning("mode")?,
            reasoning_context: reasoning("context")?,
            prompt_cache_retention: reply_field(raw, "/prompt_cache_retention")?,
            incomplete_reason: reply_field(raw, "/incomplete_details/reason")?,
            phases: (!messages.is_empty()).then_some(messages),
        })
    }
}

#[cfg(test)]
mod tests;
