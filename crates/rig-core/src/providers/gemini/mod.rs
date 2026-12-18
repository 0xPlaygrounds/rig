//! Gemini provider configuration and endpoint wires.
//!
//! ```no_run
//! use rig_core::providers::gemini;
//!
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let provider = gemini::Gemini::from_env()?;
//!
//! let embeddings = provider.embedding(gemini::EMBEDDING_001, None);
//! # Ok(())
//! # }
//! ```
//!
//! Pair a wire with a transport in a [`Model`](crate::driver::Model) to call it.

pub mod audio_generation;
pub mod cached_content;
pub mod caching;
pub mod completion;
pub mod embedding;
pub mod extension;
pub mod image_generation;
pub mod interactions_api;
pub mod live;
pub mod model_listing;
mod options;
pub mod streaming;
pub mod transcription;

pub use crate::client::gemini::Gemini;
pub use crate::client::gemini_caching::Caching;
pub use audio_generation::{GEMINI_3_8_FLASH_LITE_TTS, GEMINI_3_8_FLASH_TTS};
pub use cached_content::{CacheExpiry, CachedContent, CachedContents, NewCachedContent};
pub use caching::{AutoCache, CacheBook, CacheEvent, CacheReport, CreatedCache, Lease};
pub use completion::ThoughtReplay;
pub use embedding::{EMBEDDING_001, EMBEDDING_004};
pub use image_generation::{
    GEMINI_2_5_FLASH_IMAGE, GEMINI_3_1_FLASH_IMAGE, GEMINI_3_1_FLASH_LITE_IMAGE,
    GEMINI_3_PRO_IMAGE, GEMINI_NANO_BANANA_2_1,
};
pub use interactions_api::{DEEP_RESEARCH_MAX_PREVIEW_04_2026, DEEP_RESEARCH_PREVIEW_04_2026};
pub use model_listing::*;

use crate::client::env::{self, EnvError};
use crate::wire::{Body, Secret};
use serde_json::Value;

/// Stable descriptor name for both Gemini surfaces, as records and
/// telemetry spell it.
pub use completion::PROVIDER_NAME;

/// Where both Gemini surfaces live.
pub const BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// The environment variable holding the API key.
pub const API_KEY_ENV: &str = "GEMINI_API_KEY";

/// The settings of Gemini's GenerateContent and Interactions APIs:
/// serializable, and the key is never serialized. [`connect`](Self::connect)
/// puts it on a transport as a [`Gemini`] client.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeminiConfig {
    /// The API key, redacted in `Debug` and in serialized form.
    pub api_key: Secret,
    /// The API root every wire builds its URI from.
    pub base_url: String,
}

impl GeminiConfig {
    /// The provider configured with `api_key` and the public base URL.
    pub fn new(api_key: impl Into<Secret>) -> Self {
        Self {
            api_key: api_key.into(),
            base_url: BASE_URL.to_owned(),
        }
    }

    /// Load `GEMINI_API_KEY`, returning an error if it is missing or invalid.
    pub fn from_env() -> Result<Self, EnvError> {
        Ok(Self::new(env::required(API_KEY_ENV)?))
    }

    /// Send to a different API root (a proxy, a regional endpoint).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// A request to `path` under the API root, with the key in its header.
    /// The key stays out of the URI, which proxies, traces and errors keep,
    /// and out of the request's `Debug`. An unusable key fails at `body`.
    pub(crate) fn request(&self, method: http::Method, path: &str) -> http::request::Builder {
        let base = self.base_url.trim_end_matches('/');
        let builder = http::Request::builder()
            .method(method)
            .uri(format!("{base}/{}", path.trim_start_matches('/')));
        crate::providers::internal::credential_header(
            builder,
            Self::API_KEY_HEADER,
            self.api_key.expose(),
        )
    }

    fn get(&self, path: &str) -> Result<http::Request<Body>, http::Error> {
        self.request(http::Method::GET, path).body(Body::empty())
    }

    /// A JSON `POST` of `body` to `path` under the API root, as
    /// [`request`](Self::request) builds it.
    pub(crate) fn post_json(
        &self,
        path: &str,
        body: Body,
    ) -> Result<http::Request<Body>, crate::error::EncodeError> {
        Ok(self
            .request(http::Method::POST, path)
            .header(http::header::CONTENT_TYPE, "application/json")
            .body(body)?)
    }

    /// The header that authenticates every request.
    pub(crate) const API_KEY_HEADER: &'static str = "x-goog-api-key";
}

/// Take a string from a consumed reply, treating ill-typed fields as absent.
fn take_string(value: &mut Value, key: &str) -> Option<String> {
    match value.get_mut(key)? {
        Value::String(text) => Some(std::mem::take(text)),
        _ => None,
    }
}

/// Strip an optional `models/` resource prefix from a Gemini model name.
///
/// For rig's own crates; not covered by semver.
#[doc(hidden)]
pub fn bare_model(model: &str) -> &str {
    model.strip_prefix("models/").unwrap_or(model)
}

/// Bare Gemini model id without a leading `models/` resource prefix,
/// validated as a safe URI path segment.
///
/// For rig's own crates; not covered by semver.
#[doc(hidden)]
pub fn model_id(model: &str) -> Result<&str, crate::error::EncodeError> {
    let bare = bare_model(model);
    let valid = !bare.is_empty()
        && bare != "."
        && !bare.contains("..")
        && bare.bytes().all(|b| {
            b.is_ascii_graphic() && !matches!(b, b'/' | b'\\' | b'?' | b'#' | b'%' | b':')
        });
    if !valid {
        return Err(crate::error::EncodeError::request(format!(
            "model identifier is invalid: `{model}`"
        )));
    }
    Ok(bare)
}

/// Percent-encode the cursor as a single query value on either listing endpoint.
fn page_path(path: &str, size: usize, token: Option<&str>) -> String {
    let size = size.to_string();
    let page = ("pageSize", size.as_str());
    match token {
        Some(token) => {
            crate::providers::internal::with_query_pairs(path, &[page, ("pageToken", token)])
        }
        None => crate::providers::internal::with_query_pairs(path, &[page]),
    }
}

/// The size of a generated image. Each model takes some of them; the
/// API refuses the others.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ImageSize {
    /// `512`: 512 by 512 pixels at 1:1.
    #[serde(rename = "512")]
    FiveTwelve,
    /// `1K`: 1024 by 1024 pixels at 1:1, the API's default.
    #[serde(rename = "1K")]
    OneK,
    /// `2K`: 2048 by 2048 pixels at 1:1.
    #[serde(rename = "2K")]
    TwoK,
    /// `4K`: 4096 by 4096 pixels at 1:1.
    #[serde(rename = "4K")]
    FourK,
}

#[cfg(test)]
mod tests;
