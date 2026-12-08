//! Together AI's typed request options and reply extras
//! (<https://docs.together.ai/reference/chat-completions-1>).
//!
//! ```
//! use rig_core::completion::CompletionRequest;
//! use rig_core::providers::together::extension as together;
//!
//! let request = CompletionRequest::new("hi")
//!     .opt(together::TOP_K, 40)
//!     .opt(together::REPETITION_PENALTY, 1.1);
//! # let _ = request;
//! ```

use serde_json::Value;

use crate::completion::provider_options::reply_field;
use crate::completion::{
    MapOpt, Opt, OptionSchema, ProviderExtension, ReplyExtras, SHARED, Supports,
};
use crate::message::Api;

/// Together AI's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TogetherExt;

impl ProviderExtension for TogetherExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
    type Extras = TogetherExtras;
}

/// The keys Together AI takes, on every route.
#[derive(Clone, Copy, Debug)]
pub struct TogetherShared(());

impl Supports<TogetherShared> for TogetherExt {
    const SECTION: &'static str = SHARED;
}

impl OptionSchema for TogetherShared {
    type Provider = TogetherExt;
}

/// `chat_template_kwargs`: arguments to the model's chat template, such as
/// `enable_thinking`.
pub const CHAT_TEMPLATE_KWARGS: MapOpt<TogetherShared, String, Value> =
    MapOpt::new(TogetherShared(()), &["chat_template_kwargs"]);
/// `top_k`: sample from the `k` most likely tokens.
pub const TOP_K: Opt<TogetherShared, i32> = Opt::new(TogetherShared(()), &["top_k"]);
/// `min_p`: the minimum probability of a token, relative to the most likely
/// one.
pub const MIN_P: Opt<TogetherShared, f64> = Opt::new(TogetherShared(()), &["min_p"]);
/// `repetition_penalty`: penalizes tokens already in the prompt and the
/// output.
pub const REPETITION_PENALTY: Opt<TogetherShared, f64> =
    Opt::new(TogetherShared(()), &["repetition_penalty"]);
/// `safety_model`: the moderation model that screens the request.
pub const SAFETY_MODEL: Opt<TogetherShared, String> =
    Opt::new(TogetherShared(()), &["safety_model"]);

/// Together AI's reply fields. Each is `None` when the reply lacks it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TogetherExtras {
    /// Warnings about the request.
    pub warnings: Option<Vec<Value>>,
    /// The first choice's reasoning.
    pub reasoning: Option<String>,
}

impl ReplyExtras for TogetherExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        Ok(Self {
            warnings: reply_field(raw, "/warnings")?,
            reasoning: reply_field(raw, "/choices/0/message/reasoning")?,
        })
    }
}

#[cfg(test)]
mod tests;
