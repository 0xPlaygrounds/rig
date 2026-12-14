//! The Responses keys of OpenAI's options, and the reply fields only a
//! Responses reply carries.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::completion::{OptionKey, Schema};

/// The keys only OpenAI's Responses route sends.
#[derive(Clone, Copy, Debug)]
pub struct OpenAiResponses(());

/// `input` items the caller built and holds, such as the window
/// `/responses/compact` returns, sent as given ahead of the items the
/// request's messages encode. The request's first tool results may answer
/// calls among them.
pub const INPUT: OptionKey<Schema<OpenAiResponses>, Vec<Value>> =
    OptionKey::new(OpenAiResponses(()), &["input"]);
/// `reasoning.summary`, beside the `reasoning.effort` that
/// `GenerationOptions::reasoning` sends.
pub const REASONING_SUMMARY: OptionKey<Schema<OpenAiResponses>, ReasoningSummary> =
    OptionKey::new(OpenAiResponses(()), &["reasoning", "summary"]);
/// `reasoning.mode`.
pub const REASONING_MODE: OptionKey<Schema<OpenAiResponses>, ReasoningMode> =
    OptionKey::new(OpenAiResponses(()), &["reasoning", "mode"]);
/// `reasoning.context`.
pub const REASONING_CONTEXT: OptionKey<Schema<OpenAiResponses>, ReasoningContext> =
    OptionKey::new(OpenAiResponses(()), &["reasoning", "context"]);
/// `include`: extra output to return. The wire adds
/// `reasoning.encrypted_content` itself when it replays reasoning.
pub const INCLUDE: OptionKey<Schema<OpenAiResponses>, Vec<Include>> =
    OptionKey::new(OpenAiResponses(()), &["include"]);
/// `conversation`: the id of a stored conversation the request joins. The
/// history before it is then the provider's to hold.
pub const CONVERSATION: OptionKey<Schema<OpenAiResponses>, String> =
    OptionKey::new(OpenAiResponses(()), &["conversation"]);
/// `truncation`: what the provider does when the input outgrows the
/// context window.
pub const TRUNCATION: OptionKey<Schema<OpenAiResponses>, Truncation> =
    OptionKey::new(OpenAiResponses(()), &["truncation"]);
/// `context_management`: server-side compaction of the context.
pub const CONTEXT_MANAGEMENT: OptionKey<Schema<OpenAiResponses>, Vec<ContextManagement>> =
    OptionKey::new(OpenAiResponses(()), &["context_management"]);
/// `prompt_cache_options.comparison_response_id`: an earlier response whose
/// cache use this one is compared with, beside the `ttl` and `mode` that
/// `GenerationOptions::cache` sends.
pub const PROMPT_CACHE_COMPARISON: OptionKey<Schema<OpenAiResponses>, String> = OptionKey::new(
    OpenAiResponses(()),
    &["prompt_cache_options", "comparison_response_id"],
);
/// `background`: run the response asynchronously. HTTP only: a WebSocket
/// session refuses it through the request's
/// [`OnUnsupported`](crate::completion::OnUnsupported) policy.
pub const BACKGROUND: OptionKey<Schema<OpenAiResponses>, bool> =
    OptionKey::new(OpenAiResponses(()), &["background"]);
/// `max_tool_calls`: the most built-in tool calls the response makes.
pub const MAX_TOOL_CALLS: OptionKey<Schema<OpenAiResponses>, u32> =
    OptionKey::new(OpenAiResponses(()), &["max_tool_calls"]);
/// `top_logprobs`: 0 to 20 most likely tokens per position. A model that
/// samples only without reasoning refuses it while it reasons.
pub const TOP_LOGPROBS: OptionKey<Schema<OpenAiResponses>, u8> =
    OptionKey::new(OpenAiResponses(()), &["top_logprobs"]);
/// `access_programs`: the access programs the request runs under.
pub const ACCESS_PROGRAMS: OptionKey<Schema<OpenAiResponses>, AccessPrograms> =
    OptionKey::new(OpenAiResponses(()), &["access_programs"]);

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

#[cfg(test)]
mod tests;
