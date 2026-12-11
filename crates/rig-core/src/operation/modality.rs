//! Buffered embedding, reranking, transcription, image, and audio operations.
//!
//! ```
//! use rig_core::wire::Capabilities;
//!
//! let capabilities = Capabilities::embedding(32, 768).declaring(Some(768));
//! assert_eq!(capabilities.declared, Some(768));
//! ```

use std::convert::Infallible;

use super::Whole;
use crate::audio_generation::{AudioGenerationRequest, AudioGenerationResponse};
use crate::embeddings::Embedding as Vector;
use crate::error::ProviderError;
use crate::image_generation::{ImageGenerationRequest, ImageGenerationResponse};
use crate::provider_response::reported;
use crate::rerank::RerankResponse;
use crate::telemetry::{GenAiOperation, SpanBuilder, SpanCombinator};
use crate::transcription::{TranscriptionRequest, TranscriptionResponse};
use crate::wire::{Call, Capabilities, Fold, Free, Operation, Reply};

/// A reranking request: the query, the documents to order, and the batch
/// limit's subject.
///
/// The consumer trait takes `(&str, Vec<String>)`; the operation takes one
/// request value, as every other operation does. It is also the rerank
/// effect's payload.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RerankRequest {
    /// What the documents are ordered against.
    pub query: String,
    /// The documents to order, in input order.
    pub documents: Vec<String>,
}

/// Declare one unary modality operation.
macro_rules! modality_operation {
    (
        $(#[$doc:meta])*
        $op:ident {
            request: $request:ty,
            response: $response:ty,
            telemetry: $telemetry:ident,
            fold: $fold:ty,
            seed: $seed:expr,
        }
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $op;

        impl Operation for $op {
            type Request = $request;
            type Event = Infallible;
            type End = $response;
            type Response = $response;
            type Fold = Traced<Self, $fold>;
            type Emit = Free;

            fn fold(request: &Self::Request, call: &mut Call<'_>) -> Self::Fold {
                let telemetry = call
                    .wire
                    .telemetry
                    .map_or(GenAiOperation::$telemetry, |telemetry| telemetry(call.mode));
                debug_assert!(!telemetry.is_completion());
                let span = if let Some(existing) = call.reused_span() {
                    existing
                } else {
                    SpanBuilder::new(
                        call.wire.name,
                        call.wire.model.unwrap_or_default(),
                        telemetry,
                    )
                    .build()
                };
                call.instrument(span.clone());
                #[allow(clippy::redundant_closure_call)]
                let inner = ($seed)(request, &*call);
                Traced {
                    inner,
                    span,
                    record: |span, response| {
                        span.record_response(
                            response.response_id.as_deref(),
                            response.model.as_deref(),
                            &response.usage,
                        )
                    },
                }
            }
        }
    };
    ($(#[$doc:meta])* $op:ident($request:ty => $response:ty, $telemetry:ident)) => {
        modality_operation!($(#[$doc])* $op {
            request: $request, response: $response, telemetry: $telemetry,
            fold: Whole<Self>, seed: |_: &_, _: &Call<'_>| Whole::stamping(stamp_fn!($response)),
        });
    };
}

/// A fold whose response is recorded on the call's telemetry span.
pub struct Traced<Op: Operation, F> {
    inner: F,
    span: tracing::Span,
    record: fn(&tracing::Span, &Op::Response),
}

impl<Op, F> Fold<Op> for Traced<Op, F>
where
    Op: Operation,
    F: Fold<Op>,
{
    fn absorb(&mut self, event: &Op::Event) -> Result<(), ProviderError> {
        self.inner.absorb(event)
    }

    fn finish(self, end: Op::End, reply: Reply) -> Result<Op::Response, ProviderError> {
        let response = self.inner.finish(end, reply)?;
        (self.record)(&self.span, &response);
        Ok(response)
    }
}

/// Build a stamping function that writes the provider, transport request id
/// and reply document onto a modality response, dropping empty model or id.
macro_rules! stamp_fn {
    ($response:ty) => {
        |response: &mut $response, reply: &Reply| {
            response.provider.clone_from(&reply.provider);
            response.provider_request_id = reported(reply.provider_request_id.clone());
            response.raw.clone_from(&reply.raw);
            response.model = reported(response.model.take());
            response.response_id = reported(response.response_id.take());
        }
    };
}

modality_operation!(
    /// Embedding a batch of texts.
    Embedding {
        request: Vec<String>,
        response: crate::embeddings::EmbeddingResponse,
        telemetry: Embeddings,
        fold: Embedded,
        seed: |texts: &Vec<String>, call: &Call<'_>| Embedded::over(texts.clone(), call),
    }
);

modality_operation!(
    /// Embedding a batch of images from their encoded file bytes.
    ImageEmbedding {
        request: Vec<Vec<u8>>,
        response: crate::embeddings::EmbeddingResponse,
        telemetry: Embeddings,
        fold: Embedded,
        seed: |images: &Vec<Vec<u8>>, call: &Call<'_>| Embedded::over(
            images.iter().map(|bytes| crate::embeddings::image_document(bytes)).collect(),
            call,
        ),
    }
);

modality_operation!(
    /// Ordering documents by relevance to a query.
    Rerank(RerankRequest => RerankResponse, Rerank)
);

modality_operation!(
    /// Transcribes audio using provider-specific request encoding.
    Transcription(TranscriptionRequest => TranscriptionResponse, Transcription)
);

modality_operation!(
    /// Generating an image.
    ImageGeneration(ImageGenerationRequest => ImageGenerationResponse, ImageGeneration)
);

/// Generating speech.
///
/// Unary calls return the complete [`AudioGenerationResponse`]. Streaming calls
/// on raw-audio wires yield [`bytes::Bytes`] chunks incrementally as they
/// arrive while folding the full audio into the final response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioGeneration;

impl Operation for AudioGeneration {
    type Request = AudioGenerationRequest;
    type Event = bytes::Bytes;
    type End = AudioGenerationResponse;
    type Response = AudioGenerationResponse;
    type Fold = Traced<Self, AudioFold>;
    type Emit = Free;

    fn fold(_request: &Self::Request, call: &mut Call<'_>) -> Self::Fold {
        let telemetry = call
            .wire
            .telemetry
            .map_or(GenAiOperation::AudioGeneration, |telemetry| {
                telemetry(call.mode)
            });
        debug_assert!(!telemetry.is_completion());
        let span = if let Some(existing) = call.reused_span() {
            existing
        } else {
            SpanBuilder::new(
                call.wire.name,
                call.wire.model.unwrap_or_default(),
                telemetry,
            )
            .build()
        };
        call.instrument(span.clone());
        Traced {
            inner: AudioFold { audio: Vec::new() },
            span,
            record: |span, response| {
                span.record_response(
                    response.response_id.as_deref(),
                    response.model.as_deref(),
                    &response.usage,
                )
            },
        }
    }
}

/// Folds streamed [`bytes::Bytes`] audio chunks into an
/// [`AudioGenerationResponse`] while preserving whole-document replies from
/// JSON-envelope speech providers.
pub struct AudioFold {
    audio: Vec<u8>,
}

impl Fold<AudioGeneration> for AudioFold {
    fn absorb(&mut self, chunk: &bytes::Bytes) -> Result<(), ProviderError> {
        self.audio.extend_from_slice(chunk);
        Ok(())
    }

    fn finish(
        self,
        mut response: AudioGenerationResponse,
        reply: Reply,
    ) -> Result<AudioGenerationResponse, ProviderError> {
        if response.audio.is_empty() && !self.audio.is_empty() {
            response.audio = self.audio;
        }
        stamp_fn!(AudioGenerationResponse)(&mut response, &reply);
        Ok(response)
    }
}

/// Pairs a reply's vectors positionally with the request's documents.
/// Finishing rejects unequal vector and document counts, and widths that
/// contradict the width the caller declared.
pub struct Embedded {
    documents: Vec<String>,
    /// The provider and capabilities the reply is checked against.
    provider: String,
    capabilities: Capabilities,
}

impl Embedded {
    /// A fold that will zip its vectors onto `documents`, for the model
    /// `call` describes.
    pub fn over(documents: Vec<String>, call: &Call<'_>) -> Self {
        Self {
            documents,
            provider: call.wire.name.to_owned(),
            capabilities: call.wire.capabilities,
        }
    }

    /// The reply's vectors, paired with the inputs they belong to.
    fn zipped(self, vectors: Vec<Vector>) -> Result<Vec<Vector>, ProviderError> {
        self.capabilities.honour_declaration(
            &self.provider,
            vectors.iter().map(|vector| vector.vec.len()),
        )?;
        if vectors.len() != self.documents.len() {
            return Err(ProviderError::Response(format!(
                "provider returned {} embeddings for {} documents",
                vectors.len(),
                self.documents.len()
            )));
        }
        Ok(self
            .documents
            .into_iter()
            .zip(vectors)
            .map(|(document, vector)| Vector {
                document,
                vec: vector.vec,
            })
            .collect())
    }
}

impl<Op> Fold<Op> for Embedded
where
    Op: Operation<
            Event = Infallible,
            End = crate::embeddings::EmbeddingResponse,
            Response = crate::embeddings::EmbeddingResponse,
        >,
{
    fn absorb(&mut self, event: &Infallible) -> Result<(), ProviderError> {
        match *event {}
    }

    fn finish(
        self,
        mut response: crate::embeddings::EmbeddingResponse,
        reply: Reply,
    ) -> Result<crate::embeddings::EmbeddingResponse, ProviderError> {
        response.embeddings = self.zipped(std::mem::take(&mut response.embeddings))?;
        stamp_fn!(crate::embeddings::EmbeddingResponse)(&mut response, &reply);
        Ok(response)
    }
}
