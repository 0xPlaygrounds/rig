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
use rig_core::wire::{Capabilities, Decoder, Descriptor, Mode, Out, Wire, WireEvent};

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
    type Payload = Vec<(String, EmbedContentRequest)>;
    type Frame = (String, proto::EmbedContentResponse);
    type Event = (String, proto::EmbedContentResponse);
    type Reassembler = rig_core::wire::document::Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(super::completion::PROVIDER_NAME)
            .model(self.model.as_str())
            .capabilities(Capabilities::embedding(100, self.ndims))
    }

    fn encode(
        &self,
        texts: Vec<String>,
        _mode: Mode,
    ) -> Result<Vec<(String, EmbedContentRequest)>, EncodeError> {
        let width = i32::try_from(self.ndims).map_err(|_| {
            EncodeError::request(format!(
                "embedding width {} does not fit the request's i32 field",
                self.ndims
            ))
        })?;
        Ok(texts
            .into_iter()
            .map(|text| {
                let request = EmbedContentRequest {
                    model: format!("models/{}", self.model),
                    content: Some(proto::Content {
                        parts: vec![proto::Part {
                            data: Some(proto::part::Data::Text(text.clone())),
                            ..proto::Part::default()
                        }],
                        role: String::new(),
                    }),
                    task_type: None,
                    title: None,
                    output_dimensionality: Some(width),
                };
                (text, request)
            })
            .collect())
    }

    fn decoder(
        &self,
    ) -> impl Decoder<Self::Op, Self::Frame, Event = Self::Event>
    + rig_core::wasm_compat::WasmCompatSend
    + 'static {
        EmbeddingsDecoder::default()
    }
}

impl Transport<Embeddings> for GeminiGrpc {
    fn send(
        &self,
        requests: Vec<(String, EmbedContentRequest)>,
        _exchange: Exchange,
    ) -> Opening<(String, proto::EmbedContentResponse)> {
        let mut client = self.grpc_client();
        // Sequential calls, each completed inside the send so they run under
        // the attempt's span; the first RPC error ends the batch.
        Opening::new(async move {
            let mut frames = Vec::with_capacity(requests.len());
            for (text, request) in requests {
                match client.embed_content(request).await {
                    Ok(response) => frames.push(Ok((text, response.into_inner()))),
                    Err(status) => {
                        frames.push(Err(super::completion::rpc_error(&status)));
                        break;
                    }
                }
            }
            Ok(Opened::new(futures::stream::iter(frames)))
        })
    }
}

/// Collects every text's vector into one response.
#[derive(Default)]
pub struct EmbeddingsDecoder {
    embeddings: Vec<embeddings::Embedding>,
    failure: Option<ProviderError>,
}

impl Decoder<Embedding, (String, proto::EmbedContentResponse)> for EmbeddingsDecoder {
    type Event = (String, proto::EmbedContentResponse);

    fn classify(
        &self,
        frame: (String, proto::EmbedContentResponse),
    ) -> WireEvent<(String, proto::EmbedContentResponse)> {
        WireEvent::Known(frame)
    }

    fn decode<'id>(
        &mut self,
        (document, response): Self::Event,
        _out: Out<'id, Embedding>,
    ) -> Result<(), ProviderError> {
        match response.embedding {
            Some(embedding) => self.embeddings.push(embeddings::Embedding {
                document,
                vec: embedding.values.into_iter().map(f64::from).collect(),
            }),
            None => {
                self.failure.get_or_insert(ProviderError::Response(
                    "No embedding in response".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// The transport sends every text before its frames end, so the batch
    /// ends there.
    fn eof<'id>(&mut self, out: Out<'id, Embedding>) -> Result<(), ProviderError> {
        if let Some(error) = self.failure.take() {
            return Err(error);
        }
        // gRPC: the native answers are prost messages, not JSON, and
        // `EmbedContent` reports no usage or response id; `raw` stays `Null`.
        out.end(embeddings::EmbeddingResponse::new(std::mem::take(
            &mut self.embeddings,
        )));
        Ok(())
    }
}

#[cfg(test)]
mod tests;
