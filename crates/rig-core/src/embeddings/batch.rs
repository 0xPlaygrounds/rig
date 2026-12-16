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
use serde::Serialize;

use crate::driver::DynModel;
use crate::embeddings::{Embed, EmbedError, Embedding, EmbeddingResponse, ToolSchema, to_texts};
use crate::error::ProviderError;
use crate::operation::Embedding as EmbeddingOp;
use crate::vector_store::in_memory_store::{InMemoryVectorIndex, InMemoryVectorStore};
use crate::wasm_compat::WasmCompatSend;

/// Documents and their text fragments in insertion order, prepared without a model.
#[must_use = "embed or index this batch to send it to an embedding model"]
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
        let texts = to_texts(&document)?;
        self.documents.push((document, texts.len()));
        self.texts.extend(texts);
        Ok(())
    }

    /// Generate embeddings for all documents in this batch.
    ///
    /// Returns `(document, embeddings)` pairs. A document may produce one or many
    /// embeddings, one per fragment returned by [`to_texts`].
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
    ) -> impl Future<Output = Result<Vec<(T, Vec<Embedding>)>, ProviderError>> + WasmCompatSend
    where
        T: WasmCompatSend,
    {
        let model = model.into();
        async move { Ok(self.pairs(&model).await?.collect()) }
    }

    async fn pairs(
        self,
        model: &DynModel<EmbeddingOp>,
    ) -> Result<impl Iterator<Item = (T, Vec<Embedding>)>, ProviderError> {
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
            .map(move |(doc, len)| (doc, embeddings.by_ref().take(len).collect())))
    }
}

impl<T: Embed + Serialize + WasmCompatSend> EmbeddingBatch<T> {
    /// Embed this batch and use the same model for in-memory search.
    /// Assigns IDs `doc0`, `doc1`, ... in input order. Returns the errors of
    /// [`Self::embed`]. For separate document and query models, use
    /// [`Self::embed`] followed by [`InMemoryVectorStore::index`].
    /// Searching the index requires `T: WasmCompatSync`. For tool retrieval
    /// use [`EmbeddingBatch::in_memory_tool_index`] instead.
    pub fn in_memory_index(
        self,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> impl Future<Output = Result<InMemoryVectorIndex<T>, ProviderError>> + WasmCompatSend {
        let model = model.into();
        async move {
            let store = InMemoryVectorStore::from_documents(self.pairs(&model).await?);
            Ok(store.index(model))
        }
    }

    /// Like [`Self::in_memory_index`], calling `id` once per document in input
    /// order after embedding succeeds. A duplicate ID replaces the document
    /// without moving its slot. The future holds `id` across embedding requests.
    pub fn in_memory_index_with_id(
        self,
        model: impl Into<DynModel<EmbeddingOp>>,
        id: impl FnMut(&T) -> String,
    ) -> impl Future<Output = Result<InMemoryVectorIndex<T>, ProviderError>> {
        let model = model.into();
        async move {
            let store =
                InMemoryVectorStore::from_documents_with_id_f(self.pairs(&model).await?, id);
            Ok(store.index(model))
        }
    }
}

impl EmbeddingBatch<ToolSchema> {
    /// Build a searchable tool index keyed by dispatch name, not document number.
    /// Uses the same model for queries and returns the errors of [`Self::embed`].
    pub fn in_memory_tool_index(
        self,
        model: impl Into<DynModel<EmbeddingOp>>,
    ) -> impl Future<Output = Result<InMemoryVectorIndex<ToolSchema>, ProviderError>> + WasmCompatSend
    {
        self.in_memory_index_with_id(model, |tool| tool.name.clone())
    }
}

#[cfg(test)]
mod tests;
