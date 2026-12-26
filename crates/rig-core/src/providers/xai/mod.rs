//! xAI's model identifiers and its dialect.
//!
//! [`from_env`] and [`new`] build a client on [`DIALECT`], which uses the
//! Responses endpoint and reads `XAI_API_KEY`.
//!
//! ```no_run
//! use rig_core::providers::xai;
//!
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let grok = xai::from_env()?.completion(xai::GROK_3);
//! # let _ = grok;
//! # Ok(())
//! # }
//! ```

pub mod extension;
pub mod live;

pub use live::{GROK_VOICE_3, GROK_VOICE_LATEST};

/// xAI's text-to-speech model identifier.
///
/// The speech encoder omits the model field and uses `voice_id`, defaulting to `eve`.
///
/// ```
/// use rig_core::providers::xai::TTS_1;
/// assert_eq!(TTS_1, "tts-1");
/// ```
pub const TTS_1: &str = "tts-1";

/// xAI's image-generation model identifier.
///
/// ```
/// use rig_core::providers::xai::GROK_IMAGINE_IMAGE;
/// assert_eq!(GROK_IMAGINE_IMAGE, "grok-imagine-image");
/// ```
pub const GROK_IMAGINE_IMAGE: &str = "grok-imagine-image";
pub const GROK_IMAGINE_IMAGE_PRO: &str = "grok-imagine-image-pro";

pub const GROK_3: &str = "grok-3";
pub const GROK_3_MINI: &str = "grok-3-mini";
pub const GROK_2_IMAGE_1212: &str = "grok-2-image-1212";
pub const GROK_4: &str = "grok-4-0709";

use crate::providers::openai::responses_api::SystemInstructionsPlacement;
use crate::providers::openai::wire::{
    Dialect, ImageBody, Quirks, ResponsesContract, ResponsesQuirks, Route, SpeechBody,
};

/// The provider key: the dialect name, a reply's `Origin::provider` and
/// the typed provider-options key.
pub const PROVIDER_NAME: &str = "xai";

/// xAI endpoint and encoding configuration. Responses system messages remain
/// in `input`; error envelopes may arrive with HTTP 200. Completed function calls
/// arrive at `output_item.done`, and structured output cannot combine with tools.
pub const DIALECT: Dialect = Dialect {
    request_id_header: Some("x-request-id"),
    quirks: Quirks {
        option_policy: &crate::providers::openai::options::XAI,
        completion_route: Route::Responses,
        completion_path: "/v1/chat/completions",
        embeddings_path: "/v1/embeddings",
        models_path: "/v1/models",
        verify_path: "/v1/api-key",
        transcription_path: "/v1/audio/transcriptions",
        image_generation_path: "/v1/images/generations",
        audio_generation_path: "/v1/tts",
        image_body: ImageBody::Xai,
        speech_body: SpeechBody::Xai,
        responses: ResponsesQuirks {
            path: "/v1/responses",
            system_instructions: SystemInstructionsPlacement::InputSystemMessages,
            contract: ResponsesContract::Xai,
            ..ResponsesQuirks::openai()
        },
        ..Quirks::openai()
    },
    ..Dialect::gateway(PROVIDER_NAME, "https://api.x.ai", "XAI_API_KEY")
};

crate::client::macros::openai_vendor!(DIALECT, "xAI");

/// Whether the xAI `model`, an id the catalog does not list, reads images:
/// Grok 2 only in its vision models, and neither Grok 3 nor Grok Code.
pub(crate) fn reads_images(model: &str) -> bool {
    let model = model.to_ascii_lowercase();
    !((model.starts_with("grok-2") && !model.contains("vision"))
        || model.starts_with("grok-3")
        || model.starts_with("grok-code"))
}
