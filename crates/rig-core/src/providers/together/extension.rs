//! Together AI's typed request options and reply keys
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

use crate::completion::{MapOpt, Opt, OptionSchema, ProviderExtension, SHARED, Supports};

/// Together AI's extension marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TogetherExt;

impl ProviderExtension for TogetherExt {
    const PROVIDER: &'static str = super::PROVIDER_NAME;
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

/// Together AI's reply keys.
pub mod reply {
    use serde_json::Value;

    use super::TogetherShared;
    use crate::completion::Extra;

    /// `warnings`: warnings about the request.
    pub const WARNINGS: Extra<TogetherShared, Vec<Value>> =
        Extra::new(TogetherShared(()), &["warnings"]);
    /// The first choice's `message.reasoning`.
    pub const REASONING: Extra<TogetherShared, String> = Extra::new(
        TogetherShared(()),
        &["choices", "0", "message", "reasoning"],
    );
}

#[cfg(test)]
mod tests;
