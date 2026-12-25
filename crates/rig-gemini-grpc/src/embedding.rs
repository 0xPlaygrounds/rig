//! The Gemini text-embedding wire over gRPC: one `EmbedContent` call per text.
//!
//! ```no_run
//! use rig_core::Model;
//! use rig_gemini_grpc::{GeminiGrpc, embedding::{EMBEDDING_001, Embeddings}};
//!
//! # async fn example() -> Result<(), rig_gemini_grpc::GeminiGrpcError> {
//! let model = GeminiGrpc::new("API_KEY").await?.embedding(EMBEDDING_001, None);
//! # let _ = model;
//! # Ok(())
//! # }
//! ```

pub use rig_core::providers::gemini::embedding::{EMBEDDING_001, EMBEDDING_004};

use rig_core::driver::{Exchange, Opened, Opening, Transport};
use rig_core::embeddings;
use rig_core::error::{EncodeError, ProviderError};
use rig_core::operation::Embedding;
use rig_core::wire::{Capabilities, Decoder, Descriptor, Flow, Mode, Out, Wire, WireEvent};

use super::GeminiGrpc;
use super::proto::{self, EmbedContentRequest};

/// The embedding endpoint for one model, at a chosen width.
#[derive(Clone, Debug, PartialEq)]
pub struct Embeddings {
    pub model: String,
    pub ndims: usize,
}

impl Embeddings {
    /// The endpoint for `model`, `dims` wide, or else as wide as the Gemini
    /// API embeds it by default
    /// ([`default_ndims`](rig_core::providers::gemini::embedding::default_ndims)).
    ///
    /// ```
    /// use rig_gemini_grpc::embedding::{EMBEDDING_001, Embeddings};
    ///
    /// assert_eq!(Embeddings::new(EMBEDDING_001, None).ndims, 3072);
    /// assert_eq!(Embeddings::new(EMBEDDING_001, Some(256)).ndims, 256);
    /// ```
    pub fn new(model: impl Into<String>, dims: Option<usize>) -> Self {
        let model = model.into();
        let ndims =
            dims.unwrap_or_else(|| rig_core::providers::gemini::embedding::default_ndims(&model));
        Self { model, ndims }
    }
}

impl Wire for Embeddings {
    type Op = Embedding;
    type Payload = Vec<EmbedContentRequest>;
    type Frame = Vec<proto::EmbedContentResponse>;
    type Decoder = EmbeddingsDecoder;
    type Reassembler = rig_core::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(super::completion::PROVIDER_NAME)
            .model(rig_core::providers::gemini::bare_model(&self.model))
            .capabilities(Capabilities::embedding(100, self.ndims))
    }

    fn encode(
        &self,
        texts: Vec<String>,
        _mode: Mode,
    ) -> Result<Vec<EmbedContentRequest>, EncodeError> {
        let width = i32::try_from(self.ndims).map_err(|_| {
            EncodeError::request(format!(
                "embedding width {} does not fit the request's i32 field",
                self.ndims
            ))
        })?;
        let model = format!(
            "models/{}",
            rig_core::providers::gemini::model_id(&self.model)?
        );
        Ok(texts
            .into_iter()
            .map(|text| EmbedContentRequest {
                model: model.clone(),
                content: Some(proto::Content {
                    parts: vec![proto::Part {
                        data: Some(proto::part::Data::Text(text)),
                        ..proto::Part::default()
                    }],
                    role: String::new(),
                }),
                task_type: None,
                title: None,
                output_dimensionality: Some(width),
            })
            .collect())
    }

    fn decoder(&self) -> Self::Decoder {
        EmbeddingsDecoder
    }
}

impl Transport<Embeddings> for GeminiGrpc {
    fn send(
        &self,
        requests: Vec<EmbedContentRequest>,
        _exchange: Exchange,
    ) -> Opening<Vec<proto::EmbedContentResponse>> {
        let mut client = self.grpc_client();
        // Sequential calls, each completed inside the send so they run under
        // the attempt's span; the first RPC error ends the batch.
        Opening::new(async move {
            let mut responses = Vec::with_capacity(requests.len());
            for request in requests {
                match client.embed_content(request).await {
                    Ok(response) => responses.push(response.into_inner()),
                    Err(status) => {
                        return Ok(Opened::failed(super::completion::rpc_error(&status)));
                    }
                }
            }
            Ok(Opened::once(Ok(responses)))
        })
    }
}

/// Decodes one batch's gRPC replies into an embedding response.
#[derive(Default)]
pub struct EmbeddingsDecoder;

impl Decoder<Embedding, Vec<proto::EmbedContentResponse>> for EmbeddingsDecoder {
    type Event = Vec<proto::EmbedContentResponse>;

    fn classify(
        &self,
        responses: Vec<proto::EmbedContentResponse>,
    ) -> WireEvent<Vec<proto::EmbedContentResponse>> {
        WireEvent::Known(responses)
    }

    fn decode(
        &mut self,
        responses: Self::Event,
        out: Out<'_, Embedding>,
    ) -> Result<Flow, ProviderError> {
        let vectors = responses
            .into_iter()
            .map(|response| {
                let embedding = response.embedding.ok_or_else(|| {
                    ProviderError::Response("No embedding in response".to_owned())
                })?;
                Ok(embedding.values.into_iter().map(f64::from).collect())
            })
            .collect::<Result<Vec<_>, ProviderError>>()?;
        // gRPC: the native answers are prost messages, not JSON, and
        // `EmbedContent` reports no usage or response id; `raw` stays `Null`.
        Ok(out.end(embeddings::EmbeddingResponse::from_vectors(vectors)))
    }
}

#[cfg(test)]
mod tests;
