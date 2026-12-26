//! Mistral's model identifiers.
//!
//! [`from_env`] and [`new`] build a client on the [`MISTRAL`](crate::providers::openai::wire::MISTRAL) dialect.
//! Provider fields of a reply stay in the response's `raw` value.
//!
//! ```no_run
//! use rig_core::providers::mistral;
//!
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let mistral = mistral::from_env()?;
//! let small = mistral.chat(mistral::MISTRAL_SMALL);
//! let embed = mistral.embedding(mistral::MISTRAL_EMBED, None);
//! # let _ = (small, embed);
//! # Ok(())
//! # }
//! ```

pub mod extension;

/// The latest version of the `codestral` Mistral model
pub const CODESTRAL: &str = "codestral-latest";
/// The latest version of the `mistral-large` Mistral model
pub const MISTRAL_LARGE: &str = "mistral-large-latest";
/// The latest version of the `mistral-3b` Mistral completions model
pub const MINISTRAL_3B: &str = "ministral-3b-latest";
/// The latest version of the `mistral-8b` Mistral completions model
pub const MINISTRAL_8B: &str = "ministral-8b-latest";

/// The latest version of the `mistral-small` Mistral completions model
///
/// ```no_run
/// use rig_core::providers::mistral;
/// let model = mistral::from_env()?.chat(mistral::MISTRAL_SMALL);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub const MISTRAL_SMALL: &str = "mistral-small-latest";

/// Mistral's embedding model identifier.
///
/// ```no_run
/// use rig_core::providers::mistral;
/// let model = mistral::from_env()?.embedding(mistral::MISTRAL_EMBED, None);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub const MISTRAL_EMBED: &str = "mistral-embed";
/// Codestral embedding model with configurable output dimensions.
pub const CODESTRAL_EMBED: &str = "codestral-embed";

/// Maximum input count per embedding request.
pub const MAX_DOCUMENTS: usize = 256;

/// Voxtral Mini model (latest version)
///
/// `timestamp_granularities` (`["segment"]` or `["word"]`) in
/// `additional_params` fills
/// [`TranscriptionResponse::segments`](crate::transcription::TranscriptionResponse::segments),
/// one per word at word granularity. `diarize: true` with `["segment"]` adds
/// speaker labels such as `"speaker_1"`. Audio-second usage remains in
/// [`TranscriptionResponse::raw`](crate::transcription::TranscriptionResponse::raw).
///
/// ```no_run
/// use rig_core::providers::mistral;
/// let model = mistral::from_env()?.transcription(mistral::VOXTRAL_MINI);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub const VOXTRAL_MINI: &str = "voxtral-mini-latest";
/// Voxtral Small model (latest version)
pub const VOXTRAL_SMALL: &str = "voxtral-small-latest";

/// The provider key: the dialect name, a reply's `Origin::provider` and
/// the typed provider-options key.
pub const PROVIDER_NAME: &str = "mistral";

crate::client::macros::openai_vendor!(crate::providers::openai::wire::MISTRAL, "Mistral");
