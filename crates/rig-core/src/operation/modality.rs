//! Buffered embedding, reranking, transcription, image, and audio operations.
//!
//! ```
//! use rig_core::wire::Capabilities;
//!
//! let capabilities = Capabilities::embedding(32, 768).declaring(Some(768));
//! assert_eq!(capabilities.declared, Some(768));
//! ```

use std::convert::Infallible;
use std::num::NonZeroUsize;

use crate::audio_generation::{AudioGenerationRequest, AudioGenerationResponse};
use crate::embeddings::{EmbeddingResponse, image_document};
use crate::error::{
    ProviderError,
    ResponseFault::{Mismatch, Missing},
};
use crate::image_generation::{ImageGenerationRequest, ImageGenerationResponse};
use crate::provider_response::reported;
use crate::rerank::RerankResponse;
use crate::telemetry::{GenAiOperation, SpanCombinator};
use crate::transcription::{TranscriptionRequest, TranscriptionResponse};
use crate::wire::{Call, Fold, Free, Operation, Reply};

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

macro_rules! modality_operation {
    (
        $(#[$doc:meta])*
        $op:ident($request:ty => $response:ty, $telemetry:ident,
            $state:ty, |$input:ident, $call:ident| $seed:expr)
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
        pub struct $op;

        impl Operation for $op {
            type Request = $request;
            type Event = <$state as Buffer<$response>>::Event;
            type End = $response;
            type Response = $response;
            type Fold = Buffered<Self, $state>;
            type Emit = Free;

            fn fold($input: &Self::Request, $call: &mut Call<'_>) -> Self::Fold {
                let model = $call.wire.model.unwrap_or_default();
                Buffered {
                    span: $call.start_span(model, GenAiOperation::$telemetry, std::convert::identity),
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

            fn clone_request(request: &Self::Request) -> Option<Self::Request> {
                Some(request.clone())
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
                return Err(ProviderError::response(
                    Missing,
                    "audio generation returned empty audio",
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
    /// The declared width and the provider to name on a mismatch.
    declared: Option<(NonZeroUsize, String)>,
}

impl Embedded {
    /// A fold that will zip its vectors onto `documents`, for the model
    /// `call` describes.
    pub fn over(documents: Vec<String>, call: &Call<'_>) -> Self {
        // Zero means an unknown width, not a declaration.
        let width = call.wire.capabilities.declared.and_then(NonZeroUsize::new);
        Self {
            documents,
            declared: width.map(|width| (width, call.wire.name.to_owned())),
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
        if let Some((width, provider)) = self.declared
            && let Some(vector) = vectors
                .iter()
                .find(|vector| vector.vec.len() != width.get())
        {
            return Err(ProviderError::MismatchedDimensions {
                provider,
                requested: width.get(),
                returned: vector.vec.len(),
            });
        }
        if vectors.len() != self.documents.len() {
            return Err(ProviderError::response(
                Mismatch,
                format!(
                    "provider returned {} embeddings for {} documents",
                    vectors.len(),
                    self.documents.len()
                ),
            ));
        }
        for (vector, document) in vectors.iter_mut().zip(self.documents) {
            vector.document = document;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
