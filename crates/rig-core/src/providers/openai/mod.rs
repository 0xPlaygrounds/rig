//! OpenAI: the client and its configuration, the Responses and Chat
//! Completions wires, and every OpenAI-shaped dialect.
//!
//! ```no_run
//! use rig_core::providers::openai;
//!
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let provider = openai::OpenAI::from_env()?;
//!
//! let gpt_5_2 = provider.responses(openai::GPT_5_2);
//! let chat = provider.chat(openai::GPT_5_2);
//! let embeddings = provider.embedding(openai::TEXT_EMBEDDING_3_SMALL, None);
//! # let _ = (gpt_5_2, chat, embeddings);
//! # Ok(())
//! # }
//! ```
//!
//! Each model pairs a wire, which says what to send and how to read the reply,
//! with the client's transport. A vendor that speaks this format builds its
//! client from its own module, such as [`crate::providers::deepseek::from_env`].

/// The provider key: the dialect name, a reply's `Origin::provider` and
/// the typed provider-options key.
pub const PROVIDER_NAME: &str = "openai";

/// OpenAI GPT Live 1 voice model (`gpt-live-1`).
pub const GPT_LIVE_1: &str = "gpt-live-1";

/// OpenAI GPT Live 1.1 voice model (`gpt-live-1.1`).
pub const GPT_LIVE_1_1: &str = "gpt-live-1.1";

pub mod completion;
pub mod decisions;
pub mod embedding;
pub mod extension;
pub mod gpt_live;
pub mod live_api;
pub(crate) mod options;
pub mod realtime;
pub mod responses_api;

/// The OpenAI wires: the configuration, the chat-completions wire and one
/// `Dialect` constant per OpenAI-shaped provider.
pub mod wire;

pub use crate::client::openai::OpenAI;
pub use wire::{OpenAIConfig, Route};

pub mod audio_generation;

pub mod image_generation;
pub use image_generation::*;

pub mod transcription;

pub use completion::*;
pub use embedding::*;

/// The nonempty string `item` states under `key`, without trimming it.
fn stated<'a>(item: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    item.get(key)?.as_str().filter(|s| !s.is_empty())
}

/// Sanitize nested schema definitions, properties, items, and combinators.
/// Require all properties, supply missing object properties and
/// `additionalProperties: false`, remove `$ref` siblings, and merge `oneOf`
/// into `anyOf`.
pub(crate) fn sanitize_schema(schema: &mut serde_json::Value) {
    crate::providers::internal::schema::sanitize_schema(
        schema,
        crate::providers::internal::schema::SanitizeOptions {
            strip_ref_siblings: true,
            inject_empty_properties: true,
            strip_numeric_constraints: false,
        },
    );
}

/// [`sanitize_schema`] for a strict tool on a dialect with `quirks`, in the
/// schema its strict mode takes.
///
/// # Errors
///
/// What the dialect's strict mode cannot express, such as a map, when the
/// tool has to go without strict mode.
pub(crate) fn sanitize_tool_schema(
    schema: &mut serde_json::Value,
    quirks: &wire::Quirks,
) -> Result<(), crate::error::EncodeError> {
    match quirks.strict_schema {
        wire::StrictSchema::OpenAi => {
            sanitize_schema(schema);
            Ok(())
        }
        wire::StrictSchema::DeepSeek => crate::providers::deepseek::strict_schema(schema),
    }
}

/// Return the resolved wire name and schema value (sanitized when
/// `output.sanitize` is `true`, verbatim when `false`) for either
/// structured-output endpoint.
pub(crate) fn structured_output_schema(
    output: &crate::completion::OutputSchema,
) -> (String, serde_json::Value) {
    let name = output.resolved_name();
    let mut value = output.to_value();
    if output.sanitize {
        sanitize_schema(&mut value);
    }
    (name, value)
}

/// `format` as the OpenAI live wires name an audio format.
pub(super) fn encode_audio_format(format: crate::live::AudioFormat) -> serde_json::Value {
    use crate::live::AudioFormat;
    match format {
        AudioFormat::Pcm16 { rate } => {
            serde_json::json!({"type": "audio/pcm", "rate": rate.get()})
        }
        AudioFormat::G711Mu => serde_json::json!({"type": "audio/pcmu"}),
        AudioFormat::G711A => serde_json::json!({"type": "audio/pcma"}),
    }
}

pub use audio_generation::{GPT_4O_MINI_TTS, TTS_1, TTS_1_HD};

pub use transcription::*;

/// Whether the OpenAI `model` reads images: every model but GPT-3.5, the
/// text-only GPT-4 snapshots, o1-mini, o1-preview, o3-mini and GPT-5.3 Codex
/// Spark. Chat and Responses both read this one list for an id the catalog
/// does not list.
pub(crate) fn reads_images(model: &str) -> bool {
    const TEXT_ONLY: [&str; 9] = [
        "gpt-3.5",
        "gpt-4-32k",
        "gpt-4-0125-preview",
        "gpt-4-1106-preview",
        "gpt-4-turbo-preview",
        "o1-mini",
        "o1-preview",
        "o3-mini",
        "gpt-5.3-codex-spark",
    ];
    let model = model.to_ascii_lowercase();
    !(matches!(model.as_str(), "gpt-4" | "gpt-4-0613" | "gpt-4-0314")
        || TEXT_ONLY.iter().any(|prefix| model.starts_with(prefix)))
}

#[cfg(test)]
mod tests;
