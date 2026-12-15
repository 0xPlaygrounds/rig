//! In-memory vector storage with cosine scoring. A search scores every
//! document by default; [`InMemoryVectorStore::builder`] opts into scoring
//! only approximate candidates ([`IndexStrategy::LSH`]) on large stores.
//!
//! ```
//! use rig_core::vector_store::in_memory_store::InMemoryVectorStore;
//!
//! let namespace = String::from("prices");
//! let store = InMemoryVectorStore::from_documents_with_id_f(
//!     [(1.5_f64, Vec::new())],
//!     |price| format!("{namespace}:{price}"),
//! );
//! assert_eq!(store.len(), 1);
//! ```
use std::{cmp::Reverse, collections::BinaryHeap};

use indexmap::IndexMap;
use ordered_float::OrderedFloat;
use serde::Serialize;

use super::{
    IndexStrategy, ProjectedIndex, SearchProjection, VectorStoreError, request::VectorSearchRequest,
};
use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};
use crate::{
    driver::DynModel,
    embeddings::{
        Embedding,
        distance::{dot, dot_n, magnitude},
    },
    operation::Embedding as EmbeddingOp,
    vector_store::{lsh::LSHIndex, request::Filter},
};

/// Stores serializable documents and their embeddings by document ID.
/// Documents do not need equality or ordering implementations.
#[derive(Clone)]
pub struct InMemoryVectorStore<D: Serialize> {
    /// Each document and its embeddings, stored densely in insertion order
    /// for cache-friendly exact scans and O(1) LSH slot indexing.
    embeddings: IndexMap<String, Stored<D>>,
    index_strategy: IndexStrategy,
    /// Every stored embedding's buckets under [`IndexStrategy::LSH`], made
    /// for the width of the first non-empty embedding.
    lsh: Option<LSHIndex>,
}

/// A document, its embeddings and their lengths, measured once at insert so a
/// query scores each embedding with one dot product.
#[derive(Clone)]
struct Stored<D> {
    doc: D,
    embeddings: Vec<Embedding>,
    magnitudes: Vec<f64>,
}

impl<D> Stored<D> {
    fn index(&self, lsh: &mut LSHIndex, key: &str, slot: usize) {
        let slot = u32::try_from(slot).unwrap_or(u32::MAX);
        for embedding in &self.embeddings {
            lsh.insert_with_slot(key, slot, &embedding.vec);
        }
    }
}

impl IndexStrategy {
    fn prepare<'a>(
        self,
        lsh: &'a mut Option<LSHIndex>,
        embeddings: &[Embedding],
    ) -> Option<&'a mut LSHIndex> {
        if lsh.is_none()
            && let Self::LSH {
                num_tables,
                num_hyperplanes,
            } = self
            && let Some(width) = embeddings.iter().map(|e| e.vec.len()).find(|&w| w > 0)
        {
            *lsh = Some(LSHIndex::new(width, num_tables, num_hyperplanes));
        }
        lsh.as_mut()
    }
}

impl<D: Serialize> Default for InMemoryVectorStore<D> {
    fn default() -> Self {
        Self {
            embeddings: IndexMap::new(),
            index_strategy: IndexStrategy::default(),
            lsh: None,
        }
    }
}

impl<D: Serialize> InMemoryVectorStore<D> {
    /// A builder for a store with a chosen [`IndexStrategy`].
    pub fn builder() -> InMemoryVectorStoreBuilder<D> {
        InMemoryVectorStoreBuilder::new()
    }

    /// Create a new [InMemoryVectorStore] from documents and their corresponding embeddings.
    /// Ids are automatically generated have will have the form `"doc{n}"` where `n`
    /// is the index of the document.
    pub fn from_documents(documents: impl IntoIterator<Item = (D, Vec<Embedding>)>) -> Self {
        let mut store = Self::default();
        store.add_documents(documents);
        store
    }

    /// Create a new [InMemoryVectorStore] from documents and their corresponding embeddings with ids.
    pub fn from_documents_with_ids(
        documents: impl IntoIterator<Item = (impl ToString, D, Vec<Embedding>)>,
    ) -> Self {
        let mut store = Self::default();
        store.add_documents_with_ids(documents);
        store
    }

    /// Creates a store, calling `f` once per document in input order.
    /// The callback may capture and mutate state. Duplicate IDs replace earlier documents.
    pub fn from_documents_with_id_f(
        documents: impl IntoIterator<Item = (D, Vec<Embedding>)>,
        f: impl FnMut(&D) -> String,
    ) -> Self {
        let mut store = Self::default();
        store.add_documents_with_id_f(documents, f);
        store
    }

    /// Inserts or replaces the document `id`, and its embeddings' buckets.
    fn insert(&mut self, id: String, doc: D, embeddings: Vec<Embedding>) {
        let lsh = self.index_strategy.prepare(&mut self.lsh, &embeddings);
        let magnitudes = embeddings.iter().map(|e| magnitude(&e.vec)).collect();
        let stored = Stored {
            doc,
            embeddings,
            magnitudes,
        };
        let (slot, replaced) = self.embeddings.insert_full(id, stored);
        if let Some(lsh) = lsh
            && let Some((key, entry)) = self.embeddings.get_index(slot)
        {
            if let Some(replaced) = replaced {
                for embedding in &replaced.embeddings {
                    lsh.remove(key, &embedding.vec);
                }
            }
            entry.index(lsh, key, slot);
        }
    }

    /// Implement vector search on [InMemoryVectorStore].
    /// Selects documents by descending score, then ascending ID.
    ///
    /// The metadata `filter` and similarity `threshold` are applied *during* the
    /// scan, before the top-`n` selection, so results match backends that filter
    /// server-side rather than returning the unfiltered top-`n`.
    fn vector_search<'a>(
        &'a self,
        prompt_embedding: &Embedding,
        n: usize,
        filter: Option<&Filter<serde_json::Value>>,
        threshold: Option<f64>,
    ) -> Result<BinaryHeap<Reverse<RankingItem<'a, D>>>, VectorStoreError> {
        if n == 0 && filter.is_none() {
            return Ok(BinaryHeap::new());
        }
        let limit = n.min(self.embeddings.len());
        let prompt = prompt_embedding.vec.as_slice();
        let mut scorer = BatchScorer::new(prompt, limit, threshold);
        let mut visit = |(id, stored): (&'a String, &'a Stored<D>)| {
            if let Some(filter) = filter
                && !filter.satisfies(&serde_json::to_value(&stored.doc)?)
            {
                return Ok::<_, serde_json::Error>(());
            }
            scorer.push(id, stored);
            Ok(())
        };
        if let Some(lsh) = &self.lsh {
            lsh.try_visit(prompt, |_, slot| {
                self.embeddings.get_index(slot).map_or(Ok(()), &mut visit)
            })?;
        } else {
            self.embeddings.iter().try_for_each(visit)?;
        }
        let docs = scorer.finish();

        // Log selected documents with their distances (the joined string is only
        // built when INFO logging is actually enabled for the "rig" target).
        if tracing::enabled!(target: "rig", tracing::Level::INFO) {
            tracing::info!(target: "rig",
                "Selected documents: {}",
                docs.iter()
                    .map(|Reverse(RankingItem(distance, id, _))| format!("{id} ({distance})"))
                    .collect::<Vec<String>>()
                    .join(", ")
            );
        }

        Ok(docs)
    }

    /// Add documents and their corresponding embeddings to the store.
    /// IDs have the form `"doc{n}"`, starting at the current document count and
    /// skipping occupied IDs so existing documents are never overwritten.
    pub fn add_documents(&mut self, documents: impl IntoIterator<Item = (D, Vec<Embedding>)>) {
        let mut index = self.embeddings.len();
        for (doc, embeddings) in documents {
            let mut id = format!("doc{index}");
            while self.embeddings.contains_key(&id) {
                index += 1;
                id = format!("doc{index}");
            }
            self.insert(id, doc, embeddings);
            index += 1;
        }
    }

    /// Add documents and their corresponding embeddings to the store with ids.
    pub fn add_documents_with_ids(
        &mut self,
        documents: impl IntoIterator<Item = (impl ToString, D, Vec<Embedding>)>,
    ) {
        for (id, doc, embeddings) in documents {
            self.insert(id.to_string(), doc, embeddings);
        }
    }

    /// Adds documents, calling `f` once per document in input order.
    /// The callback may capture and mutate state. Duplicate IDs replace existing documents.
    pub fn add_documents_with_id_f(
        &mut self,
        documents: impl IntoIterator<Item = (D, Vec<Embedding>)>,
        mut f: impl FnMut(&D) -> String,
    ) {
        for (doc, embeddings) in documents {
            self.insert(f(&doc), doc, embeddings);
        }
    }
}

/// Builds an [`InMemoryVectorStore`] with a chosen [`IndexStrategy`]
/// ([`IndexStrategy::BruteForce`] unless set).
///
/// ```
/// use rig_core::vector_store::{IndexStrategy, in_memory_store::InMemoryVectorStore};
///
/// let store = InMemoryVectorStore::<String>::builder()
///     .index_strategy(IndexStrategy::LSH { num_tables: 8, num_hyperplanes: 12 })
///     .build();
/// assert!(store.is_empty());
/// ```
pub struct InMemoryVectorStoreBuilder<D: Serialize> {
    store: InMemoryVectorStore<D>,
}

impl<D: Serialize> Default for InMemoryVectorStoreBuilder<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: Serialize> InMemoryVectorStoreBuilder<D> {
    /// An empty builder.
    pub fn new() -> Self {
        Self {
            store: InMemoryVectorStore::default(),
        }
    }

    /// Sets how searches pick the documents they score, indexing the
    /// documents already added.
    pub fn index_strategy(mut self, index_strategy: IndexStrategy) -> Self {
        let store = &mut self.store;
        store.index_strategy = index_strategy;
        store.lsh = None;
        if matches!(index_strategy, IndexStrategy::LSH { .. }) {
            for (slot, (key, stored)) in store.embeddings.iter().enumerate() {
                if let Some(lsh) = index_strategy.prepare(&mut store.lsh, &stored.embeddings) {
                    stored.index(lsh, key, slot);
                }
            }
        }
        self
    }

    /// Adds documents as [`InMemoryVectorStore::add_documents`] does.
    pub fn documents(mut self, documents: impl IntoIterator<Item = (D, Vec<Embedding>)>) -> Self {
        self.store.add_documents(documents);
        self
    }

    /// Adds documents as [`InMemoryVectorStore::add_documents_with_ids`] does.
    pub fn documents_with_ids(
        mut self,
        documents: impl IntoIterator<Item = (impl ToString, D, Vec<Embedding>)>,
    ) -> Self {
        self.store.add_documents_with_ids(documents);
        self
    }

    /// The store.
    pub fn build(self) -> InMemoryVectorStore<D> {
        self.store
    }
}

/// A score and document ID define the ranking key; the payload does not.
struct RankingItem<'a, D: Serialize>(OrderedFloat<f64>, &'a String, &'a D);

impl<D: Serialize> PartialEq for RankingItem<'_, D> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}

impl<D: Serialize> Eq for RankingItem<'_, D> {}

/// Greater is a higher score, or the lesser document ID at an equal score, so
/// retrieval is independent of hash-map iteration order.
impl<D: Serialize> Ord for RankingItem<'_, D> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0).then_with(|| other.1.cmp(self.1))
    }
}

impl<D: Serialize> PartialOrd for RankingItem<'_, D> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Pending single-embedding candidate waiting for an 8-way batched dot product.
struct Pending<'a, D> {
    id: &'a String,
    doc: &'a D,
    vec: &'a [f64],
    magnitude: f64,
}

/// Scores single-embedding candidates in batches of eight against `prompt` so
/// independent `f64` reductions run concurrently while preserving exact
/// chunked summation bits and top-`n` heap pruning.
struct BatchScorer<'p, 'a, D: Serialize> {
    prompt: &'p [f64],
    prompt_magnitude: f64,
    n: usize,
    threshold: Option<f64>,
    docs: BinaryHeap<Reverse<RankingItem<'a, D>>>,
    batch: [Option<Pending<'a, D>>; 8],
    len: usize,
}

impl<'p, 'a, D: Serialize> BatchScorer<'p, 'a, D> {
    fn new(prompt: &'p [f64], n: usize, threshold: Option<f64>) -> Self {
        Self {
            prompt,
            prompt_magnitude: magnitude(prompt),
            n,
            threshold,
            docs: BinaryHeap::with_capacity(n.min(1024)),
            batch: Default::default(),
            len: 0,
        }
    }

    #[inline]
    fn consider(&mut self, score: f64, id: &'a String, doc: &'a D) {
        if self.n == 0 || !score.is_finite() || self.threshold.is_some_and(|t| score < t) {
            return;
        }
        let item = RankingItem(OrderedFloat(score), id, doc);
        if self.docs.len() < self.n {
            self.docs.push(Reverse(item));
        } else if let Some(mut worst) = self.docs.peek_mut()
            && item > worst.0
        {
            *worst = Reverse(item);
        }
    }

    #[inline]
    fn push(&mut self, id: &'a String, stored: &'a Stored<D>) {
        if let ([emb], [mag]) = (stored.embeddings.as_slice(), stored.magnitudes.as_slice())
            && emb.vec.len() == self.prompt.len()
        {
            if let Some(slot) = self.batch.get_mut(self.len) {
                *slot = Some(Pending {
                    id,
                    doc: &stored.doc,
                    vec: emb.vec.as_slice(),
                    magnitude: *mag,
                });
                self.len += 1;
                if self.len == self.batch.len() {
                    let batch = std::mem::take(&mut self.batch);
                    self.len = 0;
                    self.score_batch(&batch);
                }
            }
            return;
        }
        let scores = stored
            .embeddings
            .iter()
            .zip(&stored.magnitudes)
            .map(|(e, length)| dot(&e.vec, self.prompt) / (length * self.prompt_magnitude));
        if let Some(best) = scores.filter(|s| s.is_finite()).map(OrderedFloat).max() {
            self.consider(best.0, id, &stored.doc);
        }
    }

    /// Score a full batch or the four-wide prefix of the final batch.
    fn score_batch<const N: usize>(&mut self, batch: &[Option<Pending<'a, D>>; N]) {
        let vectors = batch
            .each_ref()
            .map(|slot| slot.as_ref().map_or(self.prompt, |p| p.vec));
        let dots = dot_n(self.prompt, vectors);
        for (slot, d) in batch.iter().zip(dots) {
            if let Some(p) = slot {
                self.consider(d / (p.magnitude * self.prompt_magnitude), p.id, p.doc);
            }
        }
    }

    fn finish(mut self) -> BinaryHeap<Reverse<RankingItem<'a, D>>> {
        let batch = std::mem::take(&mut self.batch);
        let pending = batch.get(..self.len).unwrap_or_default();
        let (groups, tail) = pending.as_chunks::<4>();
        for group in groups {
            self.score_batch(group);
        }
        for p in tail.iter().flatten() {
            let d = dot(p.vec, self.prompt);
            self.consider(d / (p.magnitude * self.prompt_magnitude), p.id, p.doc);
        }
        self.docs
    }
}

impl<D: Serialize> InMemoryVectorStore<D> {
    pub fn index(self, model: impl Into<DynModel<EmbeddingOp>>) -> InMemoryVectorIndex<D> {
        InMemoryVectorIndex::new(model, self)
    }

    /// Every document id with its document and embeddings.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &D, &[Embedding])> {
        self.embeddings
            .iter()
            .map(|(id, stored)| (id, &stored.doc, stored.embeddings.as_slice()))
    }

    pub fn len(&self) -> usize {
        self.embeddings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.embeddings.is_empty()
    }
}

/// A vector store paired with a query embedding model. Stored vectors must use
/// the same embedding space and dimensions as query vectors. Results are ordered
/// by descending best finite cosine similarity, then ascending document ID,
/// among the documents the store's [`IndexStrategy`] scores.
pub struct InMemoryVectorIndex<D: Serialize> {
    model: DynModel<EmbeddingOp>,
    pub store: InMemoryVectorStore<D>,
}

impl<D: Serialize> InMemoryVectorIndex<D> {
    pub fn new(model: impl Into<DynModel<EmbeddingOp>>, store: InMemoryVectorStore<D>) -> Self {
        Self {
            model: model.into(),
            store,
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &D, &[Embedding])> {
        self.store.iter()
    }

    pub fn len(&self) -> usize {
        self.store.len()
    }

    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }
}

impl<D> ProjectedIndex for InMemoryVectorIndex<D>
where
    D: Serialize + WasmCompatSend + WasmCompatSync,
{
    type Filter = Filter<serde_json::Value>;

    async fn search<P: SearchProjection>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<P>, VectorStoreError> {
        let samples =
            usize::try_from(req.samples()).map_err(|_| VectorStoreError::SamplesOutOfRange {
                requested: req.samples(),
                max: usize::MAX as u64,
            })?;
        let prompt_embedding = self.model.embed_text(req.query()).await?;
        let docs =
            self.store
                .vector_search(&prompt_embedding, samples, req.filter(), req.threshold())?;
        docs.into_sorted_vec()
            .into_iter()
            .map(|Reverse(RankingItem(distance, id, doc))| {
                P::project_json(distance.0, id.clone(), || Ok(serde_json::to_value(doc)?))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
