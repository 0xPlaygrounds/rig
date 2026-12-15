//! Batched embedding generation for documents implementing [`Embed`].
//!
//! ```no_run
//! use rig_core::DynModel;
//! use rig_core::embeddings::EmbeddingBatch;
//! use rig_core::operation::Embedding;
//!
//! # async fn example(model: DynModel<Embedding>) -> Result<(), Box<dyn std::error::Error>> {
//! let documents = EmbeddingBatch::new(["first document", "second document"])?
//!     .embed(model).await?;
//! # let _ = documents;
//! # Ok(())
//! # }
//! ```

use std::cmp::max;

use futures::{StreamExt, stream};

use crate::driver::DynModel;
use crate::embeddings::{Embed, EmbedError, Embedding, EmbeddingResponse, embed::TextEmbedder};
use crate::error::ProviderError;
use crate::operation::Embedding as EmbeddingOp;

/// Documents and their text fragments in insertion order, prepared without a model.
#[must_use = "call embed to send this batch to an embedding model"]
pub struct EmbeddingBatch<T> {
    documents: Vec<(T, usize)>,
    texts: Vec<String>,
}

impl<T: Embed> EmbeddingBatch<T> {
    /// Extract texts synchronously, returning the first extraction error.
    pub fn new(documents: impl IntoIterator<Item = T>) -> Result<Self, EmbedError> {
        let mut batch = Self {
            documents: Vec::new(),
            texts: Vec::new(),
        };
        for document in documents {
            batch.push(document)?;
        }
        Ok(batch)
    }

    /// Append one document. A failed extraction leaves the batch unchanged.
    pub fn push(&mut self, document: T) -> Result<(), EmbedError> {
        let mut out = TextEmbedder::default();
        document.embed(&mut out)?;
        self.documents.push((document, out.texts.len()));
        self.texts.extend(out.texts);
        Ok(())
    }

    /// Generate embeddings for all documents in this batch.
    ///
    /// Returns `(document, embeddings)` pairs. A document may produce one or many
    /// embeddings depending on how its [`Embed`] implementation uses [`TextEmbedder`].
    ///
    /// Preserves document insertion order and each document's text order,
    /// regardless of batch completion order. Providers must return embeddings
    /// in input order within each batch; this is not checked.
    ///
    /// Propagates provider and transport errors, including a reply whose
    /// embedding count differs from the texts sent. Returns an error
    /// identifying the document, before sending anything, if it produces no
    /// text; empty embedded collections produce no text.
    pub fn embed(
        self,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> impl Future<Output = Result<Vec<(T, Vec<Embedding>)>, ProviderError>>
    + crate::wasm_compat::WasmCompatSend
    where
        T: crate::wasm_compat::WasmCompatSend,
    {
        let model = model.into();
        async move {
            use stream::TryStreamExt;
            let Self { documents, texts } = self;
            if let Some(index) = documents.iter().position(|(_, len)| *len == 0) {
                return Err(ProviderError::Response(format!(
                    "document {index} produced no text to embed, so it has no \
                     embeddings to return; an empty collection in an `#[embed]` \
                     field embeds nothing"
                )));
            }
            // Batches finish in any order; numbering them keeps a document that
            // spans batches in order. Every reply holds one embedding per text.
            let model = &model;
            let max_documents = max(1, model.capabilities().max_documents);
            let mut batches: Vec<(usize, Vec<Embedding>)> = stream::iter(texts)
                .chunks(max_documents)
                .enumerate()
                .map(|(at, batch)| async move {
                    let response: EmbeddingResponse = model.call(batch).await?;
                    Ok::<_, ProviderError>((at, response.embeddings))
                })
                .buffer_unordered(max(1, 1024 / max_documents))
                .try_collect()
                .await?;
            batches.sort_unstable_by_key(|(at, _)| *at);
            let mut embeddings = batches.into_iter().flat_map(|(_, batch)| batch);

            Ok(documents
                .into_iter()
                .map(|(doc, len)| (doc, embeddings.by_ref().take(len).collect()))
                .collect())
        }
    }
}

#[cfg(test)]
mod tests;
