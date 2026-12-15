//! Cohere's text-embedding and image-embedding wires (`POST /v1/embed`),
//! their reply types, and image-input validation.
//!
//! ```
//! use rig_core::providers::cohere::embeddings::FloatEmbeddings;
//! let vectors: FloatEmbeddings = serde_json::from_str(r#"{"float": [[0.5]]}"#)?;
//! assert_eq!(vectors.values.len(), 1);
//! # Ok::<(), serde_json::Error>(())
//! ```

use crate::error::{EncodeError, ProviderError};
use crate::operation::{Embedding, ImageEmbedding};
use crate::providers::internal::wire::classify_reply_or_message_envelope;
use crate::providers::internal::{credential_header, object};
use crate::wire::{Body, Capabilities, Descriptor, DocumentDecoder, Encoded, Framing, Mode, Wire};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};

use super::{CohereConfig, PROVIDER_NAME};

/// `embed-v4.0` embedding model
pub const EMBED_V4: &str = "embed-v4.0";
/// `embed-english-v3.0` embedding model
pub const EMBED_ENGLISH_V3: &str = "embed-english-v3.0";
/// `embed-english-light-v3.0` embedding model
pub const EMBED_ENGLISH_LIGHT_V3: &str = "embed-english-light-v3.0";
/// `embed-multilingual-v3.0` embedding model
pub const EMBED_MULTILINGUAL_V3: &str = "embed-multilingual-v3.0";
/// `embed-multilingual-light-v3.0` embedding model
pub const EMBED_MULTILINGUAL_LIGHT_V3: &str = "embed-multilingual-light-v3.0";

pub(crate) fn model_dimensions_from_identifier(identifier: &str) -> Option<usize> {
    match identifier {
        EMBED_V4 => Some(1_536),
        EMBED_ENGLISH_V3 | EMBED_MULTILINGUAL_V3 => Some(1_024),
        EMBED_ENGLISH_LIGHT_V3 | EMBED_MULTILINGUAL_LIGHT_V3 => Some(384),
        _ => None,
    }
}

impl CohereConfig {
    /// Build a text-embedding wire reporting the supplied or known model width,
    /// or zero if unknown. This width is metadata, not a request parameter.
    pub(crate) fn embedding(&self, model: impl Into<String>, ndims: Option<usize>) -> Embeddings {
        let model = model.into();
        let ndims = ndims
            .or_else(|| model_dimensions_from_identifier(&model))
            .unwrap_or_default();
        Embeddings {
            provider: self.clone(),
            model,
            ndims,
            input_type: DEFAULT_INPUT_TYPE.to_owned(),
        }
    }

    /// The image-embedding wire.
    ///
    /// Cohere Embed v3 embeds images with one fixed model, so this wire
    /// names no model.
    pub(crate) fn image_embedding(&self) -> ImageEmbeddings {
        ImageEmbeddings {
            provider: self.clone(),
        }
    }

    fn embed(&self, body: serde_json::Value) -> Result<Encoded, EncodeError> {
        let request = self
            .post("/v1/embed")
            .body(Body::Bytes(serde_json::to_vec(&body)?))?;
        Ok(Encoded::new(request, Framing::Whole))
    }

    /// One request, authenticated and typed as JSON.
    pub(super) fn post(&self, path: &str) -> http::request::Builder {
        credential_header(
            http::Request::post(format!("{}{path}", self.base_url))
                .header(http::header::CONTENT_TYPE, "application/json"),
            "authorization",
            &format!("Bearer {}", self.api_key.expose()),
        )
    }
}

/// Default retrieval role for embeddings of stored document chunks.
const DEFAULT_INPUT_TYPE: &str = "search_document";

/// The most texts Cohere embeds in one `/v1/embed` call.
const MAX_DOCUMENTS: usize = 96;

/// The width Cohere's image embeddings come back at.
const IMAGE_NDIMS: usize = 1_024;

/// The text-embedding wire: `POST /v1/embed`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Embeddings {
    /// The provider this wire speaks to.
    pub provider: CohereConfig,
    /// The model to address.
    pub model: String,
    /// The width this wire reports, from the caller or the model's published
    /// dimensions. `0` means neither named one.
    pub ndims: usize,
    /// Cohere's retrieval prompt: `search_document` for stored chunks,
    /// `search_query` for queries, `classification`, `clustering`.
    pub input_type: String,
}

impl Embeddings {
    /// Embed for a different purpose than storing chunks.
    pub fn with_input_type(mut self, input_type: impl Into<String>) -> Self {
        self.input_type = input_type.into();
        self
    }
}

impl Wire for Embeddings {
    type Op = Embedding;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Decoder = DocumentDecoder<Embedding, Result<EmbeddingResponse, String>>;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
            .model(self.model.as_str())
            .capabilities(Capabilities::embedding(MAX_DOCUMENTS, self.ndims))
    }

    fn encode(&self, texts: Vec<String>, _mode: Mode) -> Result<Encoded, EncodeError> {
        let body = object! {
            "model": self.model.as_str(),
            "texts": texts,
            "input_type": self.input_type.as_str(),
        };
        self.provider.embed(body)
    }

    /// The vectors, or the error envelope Cohere can answer a **200** with.
    fn decoder(&self) -> Self::Decoder {
        DocumentDecoder::new(
            |body| classify_reply_or_message_envelope(body, "embeddings"),
            |reply| {
                let reply = reply.map_err(ProviderError::from_provider_body)?;
                // Cohere's `/v1/embed` reply names no model.
                Ok(crate::embeddings::EmbeddingResponse {
                    response_id: Some(reply.id),
                    usage: usage_of(reply.meta),
                    ..crate::embeddings::EmbeddingResponse::from_vectors(reply.embeddings)
                })
            },
        )
    }
}

/// The image-embedding wire: `POST /v1/embed`, one image per request.
///
/// Cohere Embed v3 accepts a single image per call, so the wire's batch limit
/// is one image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageEmbeddings {
    /// The provider this wire speaks to.
    pub provider: CohereConfig,
}

impl Wire for ImageEmbeddings {
    type Op = ImageEmbedding;
    type Payload = crate::wire::Encoded;
    type Frame = crate::wire::WireFrame;
    type Decoder = DocumentDecoder<ImageEmbedding, Result<ImageEmbeddingResponse, String>>;
    type Reassembler = crate::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
            .model(EMBED_ENGLISH_V3)
            .capabilities(Capabilities::embedding(1, IMAGE_NDIMS))
    }

    fn encode(&self, images: Vec<Vec<u8>>, _mode: Mode) -> Result<Encoded, EncodeError> {
        // The wire's batch limit is one image: a caller splits larger
        // batches into one call per image.
        let [image] = images.as_slice() else {
            return Err(EncodeError::request(format!(
                "Cohere embeds one image per request, not {}",
                images.len()
            )));
        };
        let media_type = validate_image(image)?;
        let body = object! {
            "model": EMBED_ENGLISH_V3,
            "images": vec![image_data_url(image, media_type)],
            "input_type": "image",
            "embedding_types": vec!["float"],
        };
        drop(images);
        self.provider.embed(body)
    }

    /// The vector, or the error envelope Cohere can answer a **200** with.
    fn decoder(&self) -> Self::Decoder {
        DocumentDecoder::new(
            |body| classify_reply_or_message_envelope(body, "embeddings"),
            |reply| {
                let reply = reply.map_err(ProviderError::from_provider_body)?;
                // Each request carries one image, so any other vector count is invalid.
                if reply.embeddings.values.len() != 1 {
                    return Err(ProviderError::Response(format!(
                        "Expected 1 image embedding, got {}",
                        reply.embeddings.values.len()
                    )));
                }
                // The fold names the input: an image has no text, and its bytes
                // must never travel back in a response.
                Ok(crate::embeddings::EmbeddingResponse {
                    usage: usage_of(reply.meta),
                    response_id: reply.id,
                    ..crate::embeddings::EmbeddingResponse::from_vectors(reply.embeddings.values)
                })
            },
        )
    }
}

const MAX_IMAGE_BYTES: usize = 5_000_000;

/// One `/v1/embed` reply, as far as rig reads it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub id: String,
    pub embeddings: Vec<Vec<f64>>,
    pub meta: Option<Meta>,
}

/// A reply's `meta`: what the call billed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Meta {
    #[serde(default)]
    pub billed_units: BilledUnits,
}

/// Cohere's `meta.billed_units`. Token counters are absent when the request
/// was not billed in tokens (image embeds bill `images`), so they are
/// `Option`; the non-token counters default to zero.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BilledUnits {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<u32>,
    #[serde(default)]
    pub search_units: u32,
    #[serde(default)]
    pub classifications: u32,
    #[serde(default)]
    pub images: u32,
}

/// One Cohere `/v1/embed` answer for a single image, one per input image:
/// Cohere Embed v3 accepts a single image per call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageEmbeddingResponse {
    pub id: Option<String>,
    pub embeddings: FloatEmbeddings,
    pub meta: Option<Meta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FloatEmbeddings {
    #[serde(rename = "float")]
    pub values: Vec<Vec<f64>>,
}

/// Sum whichever billed counters `meta` reports. An embed normally bills
/// only input. Without either counter the total is unknown, not zero.
fn usage_of(meta: Option<Meta>) -> crate::completion::Usage {
    let billed = meta.map(|meta| meta.billed_units).unwrap_or_default();
    let input = billed.input_tokens.map(u64::from);
    let output = billed.output_tokens.map(u64::from);
    let total = match (input, output) {
        (None, None) => None,
        _ => Some(input.unwrap_or_default() + output.unwrap_or_default()),
    };
    crate::completion::Usage::new()
        .input_tokens(input)
        .output_tokens(output)
        .total_tokens(total)
}

#[derive(Debug, thiserror::Error)]
pub(super) enum ImageInputError {
    #[error("Cohere image embeddings support PNG, JPEG, WebP, or GIF file bytes")]
    UnsupportedFormat,
    #[error("Cohere image embeddings accept at most 5 MB per image; received {actual_bytes} bytes")]
    TooLarge { actual_bytes: usize },
}

/// Detect an accepted image media type. Returns a document error for unsupported
/// formats or inputs exceeding 5,000,000 bytes.
pub(super) fn validate_image(bytes: &[u8]) -> Result<&'static str, EncodeError> {
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(EncodeError::request(ImageInputError::TooLarge {
            actual_bytes: bytes.len(),
        }));
    }

    crate::embeddings::image_media_type(bytes)
        .ok_or_else(|| EncodeError::request(ImageInputError::UnsupportedFormat))
}

pub(super) fn image_data_url(bytes: &[u8], media_type: &str) -> String {
    let mut url = format!("data:{media_type};base64,");
    url.reserve_exact(base64::encoded_len(bytes.len(), true).unwrap_or_default());
    STANDARD.encode_string(bytes, &mut url);
    url
}

#[cfg(test)]
mod tests;
