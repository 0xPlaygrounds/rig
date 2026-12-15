//! Qdrant vector store for Rig.
//!
//! [`QdrantVectorStore`] runs dense vector search against a Qdrant collection,
//! optionally narrowed by a [`QdrantFilter`]. The `rig` facade re-exports this
//! crate as `rig::qdrant` under the `qdrant` feature.

mod filter;

pub use filter::QdrantFilter;
use qdrant_client::{
    Payload, Qdrant,
    qdrant::{
        PointId, PointStruct, Query, QueryPoints, UpsertPointsBuilder, point_id::PointIdOptions,
    },
};
use rig_core::{
    Embed,
    embeddings::Embedding,
    vector_store::{
        InsertDocuments, ProjectedIndex, SearchProjection, VectorStoreError,
        request::VectorSearchRequest,
    },
    wasm_compat::WasmCompatSend,
};
use serde::Serialize;
use uuid::Uuid;

/// Vector store backed by a Qdrant collection.
///
/// Queries are embedded with the same model that populated the collection,
/// so results are meaningless under another model.
pub struct QdrantVectorStore {
    model: rig_core::DynModel<rig_core::operation::Embedding>,
    client: Qdrant,
    query_params: QueryPoints,
}

impl QdrantVectorStore {
    /// Creates a store over the collection named by `query_params`. Each search
    /// respects a preset query, overriding the limit, threshold and filter.
    /// ID searches also omit payloads.
    pub fn new(
        client: Qdrant,
        model: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
        query_params: QueryPoints,
    ) -> Self {
        Self {
            client,
            model: model.into(),
            query_params,
        }
    }

    pub fn client(&self) -> &Qdrant {
        &self.client
    }
}

impl InsertDocuments for QdrantVectorStore {
    async fn insert_documents<Doc: Serialize + Embed + WasmCompatSend>(
        &self,
        documents: Vec<(Doc, Vec<Embedding>)>,
    ) -> Result<(), VectorStoreError> {
        for (document, embeddings) in documents {
            let payload = Payload::try_from(serde_json::to_value(&document)?)
                .map_err(VectorStoreError::datastore)?;
            let payloads = std::iter::repeat_n(payload, embeddings.len());
            let points = embeddings
                .into_iter()
                .zip(payloads)
                .map(|(embedding, payload)| {
                    let vector: Vec<f32> = embedding.vec.into_iter().map(|x| x as f32).collect();
                    PointStruct::new(Uuid::new_v4().to_string(), vector, payload)
                })
                .collect::<Vec<_>>();
            let request =
                UpsertPointsBuilder::new(&self.query_params.collection_name, points).wait(true);
            self.client
                .upsert_points(request)
                .await
                .map_err(VectorStoreError::datastore)?;
        }

        Ok(())
    }
}

/// Renders a point id as a string, erroring when the id is absent.
fn stringify_id(id: PointId) -> Result<String, VectorStoreError> {
    match id.point_id_options {
        Some(PointIdOptions::Num(num)) => Ok(num.to_string()),
        Some(PointIdOptions::Uuid(uuid)) => Ok(uuid),
        None => Err(VectorStoreError::MissingIdError(
            "Qdrant point carries no id".to_string(),
        )),
    }
}

fn missing_point_id() -> VectorStoreError {
    VectorStoreError::MissingIdError("Qdrant search result carries no point id".to_string())
}

impl ProjectedIndex for QdrantVectorStore {
    type Filter = QdrantFilter;

    /// Returns the nearest points with their payloads as documents. Errors when a point
    /// lacks an id or its payload does not deserialize into the requested type.
    async fn search<P: SearchProjection>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<P>, VectorStoreError> {
        let mut params = self.query_params.clone();
        if params.query.is_none() {
            params.query = Some(Query::new_nearest(req.embed_f32(&self.model).await?));
        }
        params.limit = Some(req.samples());
        params.score_threshold = req.threshold().map(|x| x as f32);
        params.filter = req
            .into_filter()
            .map(QdrantFilter::interpret)
            .transpose()?
            .flatten();

        if !P::WITH_DOCUMENT {
            params.with_payload = None;
            params.with_vectors = None;
        }
        self.client
            .query(params)
            .await
            .map_err(VectorStoreError::datastore)?
            .result
            .into_iter()
            .map(|point| {
                let id = stringify_id(point.id.ok_or_else(missing_point_id)?)?;
                P::project(point.score as f64, id, || {
                    Ok(rig_core::json_utils::from_value(&serde_json::to_value(
                        point.payload,
                    )?)?)
                })
            })
            .collect()
    }
}
