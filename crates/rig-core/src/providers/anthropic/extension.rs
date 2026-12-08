//! Typed request options and reply extras for Anthropic's own Messages API.
//! [`AnthropicExt`] keys them by [`PROVIDER_NAME`](super::PROVIDER_NAME); the
//! Messages wire reads the entry only when its dialect is Anthropic, so a
//! gateway speaking the same format never receives them.
//!
//! A field marked "+ beta" needs its `anthropic-beta` flag set on the
//! provider with [`AnthropicConfig::with_beta`](super::AnthropicConfig::with_beta);
//! without it the API rejects the request.
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::anthropic::extension::{self as anthropic, InferenceGeo};
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(anthropic::METADATA_USER_ID, "user-7")
//!     .opt(anthropic::INFERENCE_GEO, InferenceGeo::Us);
//! # let _ = request;
//! ```

use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

use super::wire::MESSAGES_API;
use crate::completion::{
    IntoOpt, Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports,
};
use crate::message::Api;

/// The `anthropic-beta` flag fast mode needs.
pub const FAST_MODE_BETA: &str = "fast-mode-2026-02-01";
/// The `anthropic-beta` flag task budgets need.
pub const TASK_BUDGETS_BETA: &str = "task-budgets-2026-03-13";
/// The `anthropic-beta` flag [`Fallbacks::Default`] needs.
pub const SERVER_SIDE_FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
/// The `anthropic-beta` flag [`Fallbacks::Models`] needs.
pub const SERVER_SIDE_FALLBACK_MODELS_BETA: &str = "server-side-fallback-2026-06-01";
/// The `anthropic-beta` flag context editing needs.
pub const CONTEXT_MANAGEMENT_BETA: &str = "context-management-2025-06-27";
/// The `anthropic-beta` flag the MCP connector needs.
pub const MCP_CLIENT_BETA: &str = "mcp-client-2025-11-20";
/// The `anthropic-beta` flag cache diagnostics need.
pub const CACHE_DIAGNOSIS_BETA: &str = "cache-diagnosis-2026-04-07";

/// Anthropic's typed options and extras.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnthropicExt;

impl ProviderExtension for AnthropicExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = AnthropicExtras;
}

/// Anthropic's request keys. The Messages API is its one route, so every
/// key sits in the shared section.
#[derive(Clone, Copy, Debug)]
pub struct AnthropicMessages(());

impl Supports<AnthropicMessages> for AnthropicExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for AnthropicMessages {
    type Provider = AnthropicExt;
}

/// `top_k`: sample from the `k` most likely tokens. Refused on models that
/// fix their sampling.
pub const TOP_K: Opt<AnthropicMessages, u32> = Opt::new(AnthropicMessages(()), &["top_k"]);
/// `metadata.user_id`: an opaque id of the end user, at most 512
/// characters.
pub const METADATA_USER_ID: Opt<AnthropicMessages, String> =
    Opt::new(AnthropicMessages(()), &["metadata", "user_id"]);
/// `inference_geo`: where inference runs.
pub const INFERENCE_GEO: Opt<AnthropicMessages, InferenceGeo> =
    Opt::new(AnthropicMessages(()), &["inference_geo"]);
/// `speed`. [`Speed::Fast`] + beta [`FAST_MODE_BETA`], on Claude Fable 5.2,
/// Opus 5.5, Opus 5 and Opus 4.8 only; refused on other listed models.
pub const SPEED: Opt<AnthropicMessages, Speed> = Opt::new(AnthropicMessages(()), &["speed"]);
/// `output_config.task_budget` + beta [`TASK_BUDGETS_BETA`].
pub const TASK_BUDGET: Opt<AnthropicMessages, TaskBudget> =
    Opt::new(AnthropicMessages(()), &["output_config", "task_budget"]);
/// `fallbacks`: the models a refused request is re-run on, + beta
/// [`SERVER_SIDE_FALLBACK_BETA`] or [`SERVER_SIDE_FALLBACK_MODELS_BETA`].
pub const FALLBACKS: Opt<AnthropicMessages, Fallbacks> =
    Opt::new(AnthropicMessages(()), &["fallbacks"]);
/// `container`: the code-execution container to reuse, or the skills to
/// load into it. It replaces the container the history names.
pub const CONTAINER: Opt<AnthropicMessages, ContainerParam> =
    Opt::new(AnthropicMessages(()), &["container"]);
/// `context_management` + beta [`CONTEXT_MANAGEMENT_BETA`].
pub const CONTEXT_MANAGEMENT: Opt<AnthropicMessages, ContextManagement> =
    Opt::new(AnthropicMessages(()), &["context_management"]);
/// `mcp_servers` + beta [`MCP_CLIENT_BETA`]. Each server also needs an
/// `mcp_toolset` tool naming it.
pub const MCP_SERVERS: Opt<AnthropicMessages, Vec<McpServer>> =
    Opt::new(AnthropicMessages(()), &["mcp_servers"]);
/// `diagnostics.previous_message_id` + beta [`CACHE_DIAGNOSIS_BETA`]: `None`
/// sends `null` on a conversation's first request, `Some(id)` the previous
/// reply's id.
pub const DIAGNOSTICS_PREVIOUS_MESSAGE_ID: Opt<AnthropicMessages, Option<String>> = Opt::new(
    AnthropicMessages(()),
    &["diagnostics", "previous_message_id"],
);

/// A one-key object: `{key: value}`.
struct Nested<'a, T>(&'static str, &'a T);

impl<T: Serialize> Serialize for Nested<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(1))?;
        map.serialize_entry(self.0, self.1)?;
        map.end()
    }
}

/// Where inference runs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum InferenceGeo {
    /// `"us"`: in the United States only.
    Us,
    /// `"global"`: anywhere.
    Global,
}

/// The output speed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Speed {
    /// `"standard"`.
    Standard,
    /// `"fast"`: fast mode, at its own price.
    Fast,
}

/// A token budget the model paces an agentic loop by, at least 20000
/// tokens.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename = "tokens")]
pub struct TaskBudget {
    /// The whole budget.
    pub total: u32,
    /// What is left of it, when history was rewritten and the server can no
    /// longer count it. Unset, the server counts it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remaining: Option<u32>,
}

impl TaskBudget {
    /// A budget of `total` tokens the server counts down.
    pub fn new(total: u32) -> Self {
        Self {
            total,
            remaining: None,
        }
    }

    /// `self` with `remaining` tokens left.
    pub fn remaining(mut self, remaining: u32) -> Self {
        self.remaining = Some(remaining);
        self
    }
}

/// The models a refused request is re-run on.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fallbacks {
    /// `"default"`: Anthropic picks by refusal category. Beta
    /// [`SERVER_SIDE_FALLBACK_BETA`].
    Default,
    /// `[{"model": ..}, ..]`: these models, in order. Beta
    /// [`SERVER_SIDE_FALLBACK_MODELS_BETA`].
    Models(Vec<String>),
}

impl Serialize for Fallbacks {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Default => serializer.serialize_str("default"),
            Self::Models(models) => {
                serializer.collect_seq(models.iter().map(|model| Nested("model", model)))
            }
        }
    }
}

/// The container a request runs code in.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum ContainerParam {
    /// An existing container's id.
    Id(String),
    /// A container with skills loaded: `id` reuses one, unset starts one.
    Skills {
        /// The container to reuse.
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// The skills to load.
        skills: Vec<Skill>,
    },
}

impl IntoOpt<ContainerParam> for String {
    fn into_opt(self) -> ContainerParam {
        ContainerParam::Id(self)
    }
}

impl IntoOpt<ContainerParam> for &str {
    fn into_opt(self) -> ContainerParam {
        ContainerParam::Id(self.to_owned())
    }
}

/// A skill loaded into a container.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Skill {
    /// Who publishes it.
    #[serde(rename = "type")]
    pub kind: SkillKind,
    /// Its id: a prebuilt skill's name (`"xlsx"`) or a custom skill's id.
    pub skill_id: String,
    /// Its version, such as `"latest"`. Unset, the latest.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

impl Skill {
    /// The skill `skill_id` from `kind`, at its latest version.
    pub fn new(kind: SkillKind, skill_id: impl Into<String>) -> Self {
        Self {
            kind,
            skill_id: skill_id.into(),
            version: None,
        }
    }

    /// `self` at `version`.
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.version = Some(version.into());
        self
    }
}

/// Who publishes a skill.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SkillKind {
    /// `"anthropic"`: a prebuilt skill.
    Anthropic,
    /// `"custom"`: one the organization uploaded.
    Custom,
}

/// Context editing: the edits the server applies before the model reads the
/// conversation.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ContextManagement {
    /// Each edit as the API spells it, such as
    /// `{"type": "clear_tool_uses_20250919"}`. Edits are versioned server
    /// types, so they are written as JSON.
    pub edits: Vec<Value>,
}

impl ContextManagement {
    /// The edits `edits`.
    pub fn new(edits: Vec<Value>) -> Self {
        Self { edits }
    }
}

/// A remote MCP server the API connects to.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "type", rename = "url")]
pub struct McpServer {
    /// The server's URL.
    pub url: String,
    /// The name an `mcp_toolset` tool refers to it by.
    pub name: String,
    /// An OAuth token the API sends to it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub authorization_token: Option<String>,
}

impl McpServer {
    /// The server `name` at `url`, with no token.
    pub fn new(url: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            name: name.into(),
            authorization_token: None,
        }
    }

    /// `self` with `token` sent to the server.
    pub fn authorization_token(mut self, token: impl Into<String>) -> Self {
        self.authorization_token = Some(token.into());
        self
    }
}

/// The fields of an Anthropic Messages reply rig does not normalize. Each
/// is `None` when the reply leaves it out.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnthropicExtras {
    /// `stop_reason`, verbatim.
    pub stop_reason: Option<String>,
    /// `stop_sequence`: the stop sequence the turn ended on.
    pub stop_sequence: Option<String>,
    /// `stop_details`: why a refusal was declined.
    pub stop_details: Option<StopDetails>,
    /// `usage.cache_creation`: the cache writes per lifetime.
    pub cache_creation: Option<CacheCreation>,
    /// `usage.service_tier`: `standard`, `priority` or `batch`.
    pub service_tier: Option<String>,
    /// `usage.inference_geo`: where inference ran.
    pub inference_geo: Option<String>,
    /// `usage.speed`: the speed the reply ran at.
    pub speed: Option<String>,
    /// `usage.server_tool_use`: the server tools' request counts.
    pub server_tool_use: Option<ServerToolUse>,
    /// `container`: the code-execution container the reply ran in.
    pub container: Option<Container>,
    /// The model a leading `fallback` block switched to, when the request
    /// was refused and re-run on another model.
    pub fallback_model: Option<String>,
}

/// Why a reply was refused.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct StopDetails {
    /// `type`: `"refusal"`.
    #[serde(rename = "type", default)]
    pub kind: String,
    /// The policy category, such as `"cyber"`.
    pub category: Option<String>,
    /// A readable explanation.
    pub explanation: Option<String>,
}

/// The input tokens written to the cache, per cache lifetime.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct CacheCreation {
    /// Written with a five-minute lifetime.
    #[serde(default)]
    pub ephemeral_5m_input_tokens: u64,
    /// Written with a one-hour lifetime.
    #[serde(default)]
    pub ephemeral_1h_input_tokens: u64,
}

/// How many requests the server tools made.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct ServerToolUse {
    /// Web searches.
    #[serde(default)]
    pub web_search_requests: u64,
    /// Web fetches.
    #[serde(default)]
    pub web_fetch_requests: u64,
}

/// A code-execution container.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct Container {
    /// Its id, which a later request reuses.
    #[serde(default)]
    pub id: String,
    /// When it expires, as an RFC 3339 time.
    #[serde(default)]
    pub expires_at: String,
}

/// The reply fields [`AnthropicExtras`] reads.
#[derive(Deserialize)]
struct Reply {
    stop_reason: Option<String>,
    stop_sequence: Option<String>,
    stop_details: Option<StopDetails>,
    usage: Option<ReplyUsage>,
    container: Option<Container>,
    /// Read for its shape only; the first block is read from the reply.
    #[serde(default, rename = "content")]
    _content: Vec<serde::de::IgnoredAny>,
}

#[derive(Default, Deserialize)]
struct ReplyUsage {
    cache_creation: Option<CacheCreation>,
    service_tier: Option<String>,
    inference_geo: Option<String>,
    speed: Option<String>,
    server_tool_use: Option<ServerToolUse>,
}

impl ReplyExtras for AnthropicExtras {
    fn from_reply(api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        if api.as_str() != MESSAGES_API {
            return Err(serde::de::Error::custom(format!(
                "Anthropic extras read a Messages reply, not one from `{api}`"
            )));
        }
        let Reply {
            stop_reason,
            stop_sequence,
            stop_details,
            usage,
            container,
            _content,
        } = crate::json_utils::from_value::<Reply>(raw)?;
        let usage = usage.unwrap_or_default();
        let fallback_model = raw
            .pointer("/content/0")
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("fallback"))
            .and_then(|block| block.pointer("/to/model"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        Ok(Self {
            stop_reason,
            stop_sequence,
            stop_details,
            cache_creation: usage.cache_creation,
            service_tier: usage.service_tier,
            inference_geo: usage.inference_geo,
            speed: usage.speed,
            server_tool_use: usage.server_tool_use,
            container,
            fallback_model,
        })
    }
}

/// The reply fields every Messages-format dialect returns, which the
/// dialects' extras read on this route.
#[derive(Deserialize)]
pub(crate) struct MessagesStop {
    pub(crate) stop_reason: Option<String>,
    pub(crate) stop_sequence: Option<String>,
}

impl MessagesStop {
    /// The stop fields of `raw`, or `None` when `api` is not the Messages API.
    ///
    /// # Errors
    ///
    /// When `raw` is a Messages reply but not an object.
    pub(crate) fn of(api: &Api, raw: &Value) -> Result<Option<Self>, serde_json::Error> {
        (api.as_str() == MESSAGES_API)
            .then(|| crate::json_utils::from_value(raw))
            .transpose()
    }
}

#[cfg(test)]
mod tests;
