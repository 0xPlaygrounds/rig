//! Buffered embedding, reranking, transcription, image, and audio operations.
//!
//! ```
//! use rig_core::wire::Capabilities;
//!
//! let capabilities = Capabilities::embedding(32, 768).declaring(Some(768));
//! assert_eq!(capabilities.declared, Some(768));
//! ```

use std::convert::Infallible;

use crate::audio_generation::{AudioGenerationRequest, AudioGenerationResponse};
use crate::embeddings::{EmbeddingResponse, image_document};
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

/// One reply's telemetry and modality-specific state.
pub struct Buffered<Op: Operation, S> {
    state: S,
    span: tracing::Span,
    stamp: fn(&mut Op::Response, Reply, &tracing::Span),
}

/// The state a modality needs before the common metadata stamp.
pub trait Buffer<R> {
    /// One streamed chunk, or `Infallible` for a whole response.
    type Event;
    /// Accumulate a chunk before forwarding it to the caller.
    fn absorb(&mut self, event: &Self::Event) -> Result<(), ProviderError>;
    /// Validate and complete the decoded response.
    fn assemble(self, response: &mut R) -> Result<(), ProviderError>;
}

impl<Op, R, S> Fold<Op> for Buffered<Op, S>
where
    S: Buffer<R>,
    Op: Operation<Event = S::Event, End = R, Response = R>,
{
    fn absorb(&mut self, event: &S::Event) -> Result<(), ProviderError> {
        self.state.absorb(event)
    }

    fn finish(self, mut response: R, reply: Reply) -> Result<R, ProviderError> {
        self.state.assemble(&mut response)?;
        (self.stamp)(&mut response, reply, &self.span);
        Ok(response)
    }
}

impl<R> Buffer<R> for () {
    type Event = Infallible;

    fn absorb(&mut self, event: &Infallible) -> Result<(), ProviderError> {
        match *event {}
    }

    fn assemble(self, _: &mut R) -> Result<(), ProviderError> {
        Ok(())
    }
}

fn instrument(call: &mut Call<'_>, default: GenAiOperation) -> tracing::Span {
    let telemetry = call
        .wire
        .telemetry
        .map_or(default, |telemetry| telemetry(call.mode));
    debug_assert!(!telemetry.is_completion());
    let span = call.reused_span().unwrap_or_else(|| {
        SpanBuilder::new(
            call.wire.name,
            call.wire.model.unwrap_or_default(),
            telemetry,
        )
        .build()
    });
    call.instrument(span.clone());
    span
}

macro_rules! modality_operation {
    (
        $(#[$doc:meta])*
        $op:ident($request:ty => $response:ty, $telemetry:ident,
            $state:ty, |$input:ident, $call:ident| $seed:expr)
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $op;

        impl Operation for $op {
            type Request = $request;
            type Event = <$state as Buffer<$response>>::Event;
            type End = $response;
            type Response = $response;
            type Fold = Buffered<Self, $state>;
            type Emit = Free;

            fn fold($input: &Self::Request, $call: &mut Call<'_>) -> Self::Fold {
                Buffered {
                    span: instrument($call, GenAiOperation::$telemetry),
                    state: $seed,
                    stamp: |response, reply, span| {
                        response.provider = reply.provider;
                        response.provider_request_id = reported(reply.provider_request_id);
                        response.raw = reply.raw;
                        response.model = reported(response.model.take());
                        response.response_id = reported(response.response_id.take());
                        span.record_response(
                            response.response_id.as_deref(),
                            response.model.as_deref(),
                            &response.usage,
                        );
                    },
                }
            }
        }
    };
    ($(#[$doc:meta])* $op:ident($request:ty => $response:ty, $telemetry:ident)) => {
        modality_operation!($(#[$doc])* $op($request => $response, $telemetry, (), |_request, call| ()));
    };
}

modality_operation!(
    /// Embedding a batch of texts.
    Embedding(Vec<String> => EmbeddingResponse, Embeddings,
        Embedded, |texts, call| Embedded::over(texts.clone(), call))
);

modality_operation!(
    /// Embedding a batch of images from their encoded file bytes.
    ImageEmbedding(Vec<Vec<u8>> => EmbeddingResponse, Embeddings,
        Embedded, |images, call| Embedded::over(
            images.iter().map(|bytes| image_document(bytes)).collect(),
            call,
        ))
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

modality_operation!(
    /// Generating speech.
    ///
    /// Unary calls return the complete [`AudioGenerationResponse`]. Streaming
    /// calls on raw-audio wires yield [`bytes::Bytes`] chunks incrementally as
    /// they arrive while the fold accumulates the full audio in memory;
    /// pair streaming calls with
    /// [`Limits::max_response_bytes`](crate::driver::Limits::max_response_bytes)
    /// to bound memory use.
    AudioGeneration(AudioGenerationRequest => AudioGenerationResponse, AudioGeneration,
        Vec<u8>, |_request, call| Vec::new())
);

impl Buffer<AudioGenerationResponse> for Vec<u8> {
    type Event = bytes::Bytes;

    fn absorb(&mut self, chunk: &bytes::Bytes) -> Result<(), ProviderError> {
        self.extend_from_slice(chunk);
        Ok(())
    }

    fn assemble(self, response: &mut AudioGenerationResponse) -> Result<(), ProviderError> {
        if response.audio.is_empty() {
            if self.is_empty() {
                return Err(ProviderError::Response(
                    "audio generation returned empty audio".to_owned(),
                ));
            }
            response.audio = self;
        }
        Ok(())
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
}

impl Buffer<EmbeddingResponse> for Embedded {
    type Event = Infallible;

    fn absorb(&mut self, event: &Infallible) -> Result<(), ProviderError> {
        match *event {}
    }

    fn assemble(self, response: &mut EmbeddingResponse) -> Result<(), ProviderError> {
        let vectors = &mut response.embeddings;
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
        for (vector, document) in vectors.iter_mut().zip(self.documents) {
            vector.document = document;
        }
        Ok(())
    }
}
