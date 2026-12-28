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

use crate::completion::{MapOptionKey, OptionKey, ProviderExtension, SHARED, Schema};

crate::completion::provider_options::provider_extension! {
    /// Together AI's extension marker.
    TogetherExt = super::PROVIDER_NAME;
    /// The keys Together AI takes, on every route.
    KEYS: TogetherShared = SHARED;
}

/// `chat_template_kwargs`: arguments to the model's chat template, such as
/// `enable_thinking`.
pub const CHAT_TEMPLATE_KWARGS: MapOptionKey<Schema<TogetherShared>, String, Value> =
    KEYS.map(&["chat_template_kwargs"]);
/// `top_k`: sample from the `k` most likely tokens.
pub const TOP_K: OptionKey<Schema<TogetherShared>, i32> = KEYS.option(&["top_k"]);
/// `min_p`: the minimum probability of a token, relative to the most likely
/// one.
pub const MIN_P: OptionKey<Schema<TogetherShared>, f64> = KEYS.option(&["min_p"]);
/// `repetition_penalty`: penalizes tokens already in the prompt and the
/// output.
pub const REPETITION_PENALTY: OptionKey<Schema<TogetherShared>, f64> =
    KEYS.option(&["repetition_penalty"]);
/// `safety_model`: the moderation model that screens the request.
pub const SAFETY_MODEL: OptionKey<Schema<TogetherShared>, String> = KEYS.option(&["safety_model"]);

/// Together AI's reply keys.
pub mod reply {
    use serde_json::Value;

    use super::{KEYS, TogetherShared};
    use crate::completion::{ExtraKey, Schema};

    /// `warnings`: warnings about the request.
    pub const WARNINGS: ExtraKey<Schema<TogetherShared>, Vec<Value>> = KEYS.extra(&["warnings"]);
    /// The first choice's `message.reasoning`.
    pub const REASONING: ExtraKey<Schema<TogetherShared>, String> =
        KEYS.extra(&["choices", "0", "message", "reasoning"]);
}

#[cfg(test)]
mod tests;
