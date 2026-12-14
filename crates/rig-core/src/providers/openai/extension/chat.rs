//! The Chat Completions keys of OpenAI's options, and the token details
//! only a Chat reply carries.

use serde::{Deserialize, Serialize};

use crate::completion::{MapOptionKey, OptionKey, Schema};

/// The keys only Chat Completions takes
/// (<https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create>).
#[derive(Clone, Copy, Debug)]
pub struct OpenAiChat(pub(super) ());

/// `logit_bias`: bias per token id, from -100 to 100.
pub const LOGIT_BIAS: MapOptionKey<Schema<OpenAiChat>, u32, i32> =
    MapOptionKey::new(OpenAiChat(()), &["logit_bias"]);
/// `prediction`: predicted output, which speeds up a regeneration that
/// mostly repeats it.
pub const PREDICTION: OptionKey<Schema<OpenAiChat>, Prediction> =
    OptionKey::new(OpenAiChat(()), &["prediction"]);
/// `logprobs`: whether the reply carries each output token's log
/// probability.
pub const LOGPROBS: OptionKey<Schema<OpenAiChat>, bool> =
    OptionKey::new(OpenAiChat(()), &["logprobs"]);
/// `top_logprobs`: how many of the most likely tokens to report per
/// position, 0 to 20.
pub const TOP_LOGPROBS: OptionKey<Schema<OpenAiChat>, u8> =
    OptionKey::new(OpenAiChat(()), &["top_logprobs"]);
/// `frequency_penalty`: penalizes tokens by how often they already appear,
/// -2.0 to 2.0.
pub const FREQUENCY_PENALTY: OptionKey<Schema<OpenAiChat>, f64> =
    OptionKey::new(OpenAiChat(()), &["frequency_penalty"]);
/// `presence_penalty`: penalizes tokens that already appear, -2.0 to 2.0.
pub const PRESENCE_PENALTY: OptionKey<Schema<OpenAiChat>, f64> =
    OptionKey::new(OpenAiChat(()), &["presence_penalty"]);
/// `modalities`: the output modalities, for models that also speak.
pub const MODALITIES: OptionKey<Schema<OpenAiChat>, Vec<Modality>> =
    OptionKey::new(OpenAiChat(()), &["modalities"]);
/// `audio`: the spoken output, when `modalities` holds audio.
pub const AUDIO: OptionKey<Schema<OpenAiChat>, AudioOutput> =
    OptionKey::new(OpenAiChat(()), &["audio"]);
/// `web_search_options`: web search, for the search models.
pub const WEB_SEARCH_OPTIONS: OptionKey<Schema<OpenAiChat>, WebSearchOptions> =
    OptionKey::new(OpenAiChat(()), &["web_search_options"]);

/// Predicted output.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Prediction {
    /// Text the output is expected to mostly repeat.
    Content {
        /// The predicted text.
        content: String,
    },
}

impl Prediction {
    /// A prediction of `content`.
    pub fn content(content: impl Into<String>) -> Self {
        Self::Content {
            content: content.into(),
        }
    }
}

/// An output modality.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    /// Text.
    Text,
    /// Speech.
    Audio,
}

/// The spoken output's voice and encoding.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AudioOutput {
    /// The voice, such as `alloy`.
    pub voice: String,
    /// The encoding.
    pub format: AudioFormat,
}

impl AudioOutput {
    /// Speak with `voice` in `format`.
    pub fn new(voice: impl Into<String>, format: AudioFormat) -> Self {
        Self {
            voice: voice.into(),
            format,
        }
    }
}

/// A spoken output's encoding.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    /// WAV.
    Wav,
    /// AAC.
    Aac,
    /// MP3.
    Mp3,
    /// FLAC.
    Flac,
    /// Opus.
    Opus,
    /// Raw 16-bit PCM.
    Pcm16,
}

/// How a search model searches the web.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct WebSearchOptions {
    /// How much search context goes into the prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search_context_size: Option<SearchContextSize>,
    /// Where the user is, to localize results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_location: Option<UserLocation>,
}

impl WebSearchOptions {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Put `size` search context into the prompt.
    pub fn search_context_size(mut self, size: SearchContextSize) -> Self {
        self.search_context_size = Some(size);
        self
    }

    /// Localize results to `location`.
    pub fn user_location(mut self, location: ApproximateLocation) -> Self {
        self.user_location = Some(UserLocation::Approximate {
            approximate: location,
        });
        self
    }
}

/// How much search context goes into the prompt.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchContextSize {
    /// Least context, cheapest.
    Low,
    /// The default.
    Medium,
    /// Most context.
    High,
}

/// Where the user is.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum UserLocation {
    /// An approximate location.
    Approximate {
        /// The location.
        approximate: ApproximateLocation,
    },
}

/// An approximate location; every field is optional.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ApproximateLocation {
    /// The city, such as `San Francisco`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub city: Option<String>,
    /// The two-letter ISO country code, such as `US`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub country: Option<String>,
    /// The region, such as `California`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// The IANA time zone, such as `America/Los_Angeles`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
}

impl ApproximateLocation {
    /// No field set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the city.
    pub fn city(mut self, city: impl Into<String>) -> Self {
        self.city = Some(city.into());
        self
    }

    /// Set the two-letter country code.
    pub fn country(mut self, country: impl Into<String>) -> Self {
        self.country = Some(country.into());
        self
    }

    /// Set the region.
    pub fn region(mut self, region: impl Into<String>) -> Self {
        self.region = Some(region.into());
        self
    }

    /// Set the IANA time zone.
    pub fn timezone(mut self, timezone: impl Into<String>) -> Self {
        self.timezone = Some(timezone.into());
        self
    }
}

/// Where a Chat reply's prompt tokens went.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct PromptTokensDetails {
    /// Tokens read from the prompt cache.
    pub cached_tokens: Option<u64>,
    /// Audio input tokens.
    pub audio_tokens: Option<u64>,
    /// Tokens written to the prompt cache.
    pub cache_write_tokens: Option<u64>,
}

/// Where a Chat reply's completion tokens went.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct CompletionTokensDetails {
    /// Tokens spent reasoning.
    pub reasoning_tokens: Option<u64>,
    /// Audio output tokens.
    pub audio_tokens: Option<u64>,
    /// Predicted tokens that appeared in the output.
    pub accepted_prediction_tokens: Option<u64>,
    /// Predicted tokens that did not, billed as output.
    pub rejected_prediction_tokens: Option<u64>,
}
