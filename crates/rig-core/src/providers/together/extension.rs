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

use crate::completion::{
    MapOptionKey, OptionKey, OptionSchema, ProviderExtension, SHARED, Schema, Supports,
};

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
pub const CHAT_TEMPLATE_KWARGS: MapOptionKey<Schema<TogetherShared>, String, Value> =
    MapOptionKey::new(TogetherShared(()), &["chat_template_kwargs"]);
/// `top_k`: sample from the `k` most likely tokens.
pub const TOP_K: OptionKey<Schema<TogetherShared>, i32> =
    OptionKey::new(TogetherShared(()), &["top_k"]);
/// `min_p`: the minimum probability of a token, relative to the most likely
/// one.
pub const MIN_P: OptionKey<Schema<TogetherShared>, f64> =
    OptionKey::new(TogetherShared(()), &["min_p"]);
/// `repetition_penalty`: penalizes tokens already in the prompt and the
/// output.
pub const REPETITION_PENALTY: OptionKey<Schema<TogetherShared>, f64> =
    OptionKey::new(TogetherShared(()), &["repetition_penalty"]);
/// `safety_model`: the moderation model that screens the request.
pub const SAFETY_MODEL: OptionKey<Schema<TogetherShared>, String> =
    OptionKey::new(TogetherShared(()), &["safety_model"]);

/// Together AI's reply keys.
pub mod reply {
    use serde_json::Value;

    use super::TogetherShared;
    use crate::completion::{ExtraKey, Schema};

    /// `warnings`: warnings about the request.
    pub const WARNINGS: ExtraKey<Schema<TogetherShared>, Vec<Value>> =
        ExtraKey::new(TogetherShared(()), &["warnings"]);
    /// The first choice's `message.reasoning`.
    pub const REASONING: ExtraKey<Schema<TogetherShared>, String> = ExtraKey::new(
        TogetherShared(()),
        &["choices", "0", "message", "reasoning"],
    );
}

#[cfg(test)]
mod tests;
