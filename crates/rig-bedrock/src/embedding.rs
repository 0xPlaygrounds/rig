//! The Bedrock text-embedding wire over `InvokeModel`: one request per text.
//!
//! ```no_run
//! use rig_bedrock::{client::BedrockRuntime, embedding::{AMAZON_TITAN_EMBED_TEXT_V2_0, Embeddings}};
//! use rig_core::Model;
//!
//! let model = BedrockRuntime::from_env().embedding(AMAZON_TITAN_EMBED_TEXT_V2_0, Some(256));
//! # let _ = model;
//! ```

use rig_core::driver::{Exchange, Opened, Opening, Transport};
use rig_core::embeddings;
use rig_core::error::{EncodeError, ProviderError};
use rig_core::wire::{Capabilities, Decoder, Descriptor, Flow, Mode, Out, Wire, WireEvent};
use serde::{Deserialize, Serialize};

use crate::client::BedrockRuntime;
use crate::completion::PROVIDER_NAME;
use rig_core::Model;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingRequest {
    pub input_text: String,
    pub dimensions: usize,
    pub normalize: bool,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingResponse {
    pub embedding: Vec<f64>,
    pub input_text_token_count: usize,
}

/// `amazon.titan-embed-text-v1`
pub const AMAZON_TITAN_EMBED_TEXT_V1: &str = "amazon.titan-embed-text-v1";
/// `amazon.titan-embed-image-v1` multimodal embedding model
pub const AMAZON_TITAN_EMBED_IMAGE_V1: &str = "amazon.titan-embed-image-v1";
/// `amazon.titan-embed-text-v2:0`
pub const AMAZON_TITAN_EMBED_TEXT_V2_0: &str = "amazon.titan-embed-text-v2:0";
/// `cohere.embed-english-v3`
pub const COHERE_EMBED_ENGLISH_V3: &str = "cohere.embed-english-v3";
/// `cohere.embed-multilingual-v3`
pub const COHERE_EMBED_MULTILINGUAL_V3: &str = "cohere.embed-multilingual-v3";

/// The embedding endpoint for one model, at a caller-chosen width.
#[derive(Clone, Debug, PartialEq)]
pub struct Embeddings {
    pub model: String,
    pub ndims: Option<usize>,
}

impl BedrockRuntime {
    /// The embedding model for `model`, `ndims` wide when set.
    pub fn embedding(
        &self,
        model: impl Into<String>,
        ndims: Option<usize>,
    ) -> Model<Embeddings, Self> {
        Model::new(Embeddings::new(model, ndims), self.clone())
    }
}

impl Embeddings {
    pub fn new(model: impl Into<String>, ndims: Option<usize>) -> Self {
        Self {
            model: model.into(),
            ndims,
        }
    }
}

/// One batch's embedding requests: the model and each JSON body.
pub struct EmbeddingBatch {
    model: String,
    bodies: Vec<String>,
}

impl Wire for Embeddings {
    type Op = rig_core::operation::Embedding;
    type Payload = EmbeddingBatch;
    type Frame = Vec<EmbeddingResponse>;
    type Decoder = EmbeddingsDecoder;
    type Reassembler = rig_core::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
            .model(self.model.as_str())
            .capabilities(Capabilities::embedding(
                1024,
                self.ndims.unwrap_or_default(),
            ))
    }

    fn encode(&self, texts: Vec<String>, _mode: Mode) -> Result<EmbeddingBatch, EncodeError> {
        let bodies = texts
            .into_iter()
            .map(|input_text| {
                let request = EmbeddingRequest {
                    input_text,
                    dimensions: self.ndims.unwrap_or_default(),
                    normalize: true,
                };
                Ok(serde_json::to_string(&request)?)
            })
            .collect::<Result<_, EncodeError>>()?;
        Ok(EmbeddingBatch {
            model: self.model.clone(),
            bodies,
        })
    }

    fn decoder(&self) -> Self::Decoder {
        EmbeddingsDecoder
    }
}

impl Transport<Embeddings> for BedrockRuntime {
    fn send(&self, batch: EmbeddingBatch, _exchange: Exchange) -> Opening<Vec<EmbeddingResponse>> {
        let runtime = self.clone();
        // Every call completes inside the send, so the calls run under the
        // attempt's span; sequential requests limit load against account
        // quotas, and a failed text does not stop the rest.
        Opening::new(async move {
            let client = runtime.inner().await;
            let mut replies = Vec::with_capacity(batch.bodies.len());
            let mut failure = None;
            for body in batch.bodies {
                let reply = crate::client::invoke(client, &batch.model, body)
                    .await
                    .and_then(|response| {
                        String::from_utf8(response.body.into_inner())
                            .map_err(|error| ProviderError::Response(error.to_string()))
                    })
                    .and_then(|body| serde_json::from_str(&body).map_err(ProviderError::from));
                match reply {
                    Ok(response) if failure.is_none() => replies.push(response),
                    Ok(_) => {}
                    Err(error) => {
                        failure.get_or_insert(error);
                    }
                }
            }
            Ok(Opened::once(failure.map_or(Ok(replies), Err)))
        })
    }
}

/// Decodes one batch's native replies into an embedding response.
#[derive(Default)]
pub struct EmbeddingsDecoder;

impl Decoder<rig_core::operation::Embedding, Vec<EmbeddingResponse>> for EmbeddingsDecoder {
    type Event = Vec<EmbeddingResponse>;

    fn classify(&self, replies: Vec<EmbeddingResponse>) -> WireEvent<Vec<EmbeddingResponse>> {
        WireEvent::Known(replies)
    }

    fn decode(
        &mut self,
        replies: Vec<EmbeddingResponse>,
        mut out: Out<'_, rig_core::operation::Embedding>,
    ) -> Result<Flow, ProviderError> {
        let mut usage = rig_core::completion::Usage::new();
        let mut raw = Vec::with_capacity(replies.len());
        let mut vectors = Vec::with_capacity(replies.len());
        for response in replies {
            let tokens = response.input_text_token_count as u64;
            usage += rig_core::completion::Usage::new()
                .input_tokens(tokens)
                .total_tokens(tokens);
            raw.push(serde_json::to_value(&response)?);
            vectors.push(response.embedding);
        }
        out.raw(serde_json::Value::Array(raw));
        Ok(out.end(embeddings::EmbeddingResponse {
            usage,
            ..embeddings::EmbeddingResponse::from_vectors(vectors)
        }))
    }
}

#[cfg(test)]
mod tests;
