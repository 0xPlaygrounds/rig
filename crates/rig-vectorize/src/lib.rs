//! Cloudflare Vectorize vector store for Rig.
//!
//! [`VectorizeVectorStore`] queries a Vectorize index over Cloudflare's HTTP API,
//! narrowed by a [`VectorizeFilter`] metadata filter.
//!
//! # Example
//!
//! ```no_run
//! use rig_core::providers::openai;
//! use rig_vectorize::VectorizeVectorStore;
//!
//! # fn example() -> anyhow::Result<()> {
//! let openai = openai::OpenAI::from_env()?;
//! let embedding_model = openai.embedding(openai::TEXT_EMBEDDING_3_SMALL, None);
//!
//! let vector_store = VectorizeVectorStore::new(
//!     embedding_model,
//!     "your-account-id",
//!     "your-index-name",
//!     std::env::var("CLOUDFLARE_API_TOKEN")?,
//! );
//! # let _ = vector_store;
//! # Ok(())
//! # }
//! ```

mod client;

pub use client::{
    DeleteByIdsRequest, DeleteResult, ListVectorsResult, QueryRequest, QueryResult, ReturnMetadata,
    UpsertRequest, UpsertResult, VectorIdEntry, VectorInput, VectorMatch, VectorizeClient,
    VectorizeError, VectorizeFilter,
};

use client::{QueryRequest as ApiQueryRequest, VectorInput as ApiVectorInput};
use rig_core::vector_store::request::VectorSearchRequest;
use rig_core::vector_store::{InsertDocuments, ProjectedIndex, SearchProjection, VectorStoreError};
use rig_core::wasm_compat::WasmCompatSend;
use rig_core::{Embed, embeddings::Embedding};
use serde::Serialize;
use uuid::Uuid;

impl From<VectorizeError> for VectorStoreError {
    fn from(err: VectorizeError) -> Self {
        VectorStoreError::datastore(err)
    }
}

/// Vector store backed by a Cloudflare Vectorize index.
///
/// Queries are embedded with the same model that populated the index, so
/// results are meaningless under another model.
#[derive(Debug, Clone)]
pub struct VectorizeVectorStore {
    model: rig_core::DynModel<rig_core::operation::Embedding>,
    client: VectorizeClient,
}

impl VectorizeVectorStore {
    /// Creates a store over the named index, authenticating with a Cloudflare API
    /// token. Inserting documents additionally requires write permission.
    pub fn new(
        model: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
        account_id: impl Into<String>,
        index_name: impl Into<String>,
        api_token: impl Into<String>,
    ) -> Self {
        Self {
            model: model.into(),
            client: VectorizeClient::new(account_id, index_name, api_token),
        }
    }
}

impl ProjectedIndex for VectorizeVectorStore {
    type Filter = VectorizeFilter;

    /// Returns matches keyed by vector id, with metadata as the document. A match without
    /// metadata deserializes from JSON null, which fails for most document types.
    async fn search<P: SearchProjection>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<P>, VectorStoreError> {
        if let Some(filter) = req.filter() {
            filter.validate()?;
        }

        let embedding = self.model.embed_text(req.query()).await?;

        let query_request = ApiQueryRequest {
            vector: embedding.vec,
            top_k: req.samples(),
            return_values: Some(false),
            return_metadata: Some(if P::WITH_DOCUMENT {
                ReturnMetadata::All
            } else {
                ReturnMetadata::None
            }),
            filter: req.filter().map(|f| f.clone().into_inner()),
        };

        let result = self.client.query(query_request).await?;

        result
            .matches
            .into_iter()
            .filter(|m| req.threshold().is_none_or(|t| m.score >= t))
            .map(|m| {
                P::project(m.score, m.id, || {
                    Ok(rig_core::json_utils::from_value(
                        &m.metadata.unwrap_or_default(),
                    )?)
                })
            })
            .collect()
    }
}

impl InsertDocuments for VectorizeVectorStore {
    /// Upserts one vector per embedding, storing the document as metadata under a
    /// fresh identifier, in batches of a thousand vectors.
    async fn insert_documents<Doc: Serialize + Embed + WasmCompatSend>(
        &self,
        documents: Vec<(Doc, Vec<Embedding>)>,
    ) -> Result<(), VectorStoreError> {
        let vectors =
            rig_core::vector_store::flatten_embedded(documents, |metadata, embedding| {
                Ok(ApiVectorInput {
                    id: Uuid::new_v4().to_string(),
                    values: embedding.vec,
                    metadata: Some(metadata.clone()),
                    namespace: None,
                })
            })?;

        if vectors.is_empty() {
            return Ok(());
        }

        tracing::debug!("Upserting {} vectors to Vectorize", vectors.len());

        const BATCH_SIZE: usize = 1000;

        for batch in vectors.chunks(BATCH_SIZE) {
            let request = UpsertRequest {
                vectors: batch.to_vec(),
            };

            self.client.upsert(request).await?;
        }

        Ok(())
    }
}
