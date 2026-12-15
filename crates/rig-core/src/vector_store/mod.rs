//! Vector-store insertion and similarity-search interfaces.
//! [`VectorStoreIndex`] implementations also implement [`Tool`] when their
//! filter is deserializable and uses JSON values.
//!
//! ```
//! use rig_core::vector_store::in_memory_store::InMemoryVectorStore;
//!
//! let store = InMemoryVectorStore::<String>::from_documents([]);
//! assert!(store.is_empty());
//! ```

use http::StatusCode;
pub use request::VectorSearchRequest;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::error::ProviderError;
use crate::{
    Embed,
    embeddings::Embedding,
    tool::{Tool, ToolContext},
    vector_store::request::{FilterError, SearchFilter},
    wasm_compat::{WasmCompatSend, WasmCompatSync},
};

pub mod in_memory_store;
pub mod lsh;
pub mod request;

/// How the in-memory vector store picks the documents a search scores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IndexStrategy {
    /// Scores every document: exact results.
    #[default]
    BruteForce,
    /// Scores only the documents sharing an [`lsh::LSHIndex`] bucket with the
    /// query, exactly. Faster on large stores, but a true neighbor in no
    /// shared bucket is missed, so a search can return fewer or other results
    /// than [`Self::BruteForce`].
    LSH {
        /// Hash tables; more find more true neighbors. `0` scores every
        /// document, like [`Self::BruteForce`].
        num_tables: usize,
        /// Hyperplanes per table (at most 64); more make smaller buckets.
        num_hyperplanes: usize,
    },
}

/// Errors from vector store operations.
#[derive(Debug, thiserror::Error)]
pub enum VectorStoreError {
    /// Embedding generation failed while preparing a vector query or insert.
    #[error("Embedding error: {0}")]
    EmbeddingError(#[from] ProviderError),

    /// JSON serialization or deserialization failed.
    #[error("Json error: {0}")]
    JsonError(#[from] serde_json::Error),

    /// Backend-specific datastore error.
    #[error("Datastore error: {0}")]
    DatastoreError(
        #[cfg(not(target_family = "wasm"))]
        #[from]
        Box<dyn std::error::Error + Send + Sync>,
        #[cfg(target_family = "wasm")]
        #[from]
        Box<dyn std::error::Error>,
    ),

    /// Filter construction or translation failed.
    #[error("Filter error: {0}")]
    FilterError(#[from] FilterError),

    /// A document was missing an ID required by the backend.
    #[error("Missing Id: {0}")]
    MissingIdError(String),

    /// HTTP request failed for an external vector store service.
    ///
    /// Non-success responses arrive as the status-bearing
    /// [`crate::http_client::Error`] variants, so callers can still inspect
    /// the status code; response-less transport failures arrive as
    /// [`crate::http_client::Error::Transient`] or
    /// [`crate::http_client::Error::Permanent`].
    #[error("HTTP request error: {0}")]
    Http(#[from] crate::http_client::Error),

    /// External vector store service returned an error response.
    #[error("External call to API returned an error. Error code: {0} Message: {1}")]
    ExternalAPIError(StatusCode, String),

    /// The requested sample count exceeds what the backend can express.
    #[error("Requested {requested} samples, but this vector store returns at most {max}")]
    SamplesOutOfRange {
        /// Sample count from the search request.
        requested: u64,
        /// Largest sample count the backend accepts.
        max: u64,
    },
}

impl VectorStoreError {
    /// Wraps a backend error as [`VectorStoreError::DatastoreError`].
    ///
    /// Handles the wasm/non-wasm trait-bound split in one place; use as
    /// `.map_err(VectorStoreError::datastore)`.
    pub fn datastore(
        e: impl std::error::Error + WasmCompatSend + WasmCompatSync + 'static,
    ) -> Self {
        Self::DatastoreError(Box::new(e))
    }
}

/// Serializes each document to JSON once, then applies `f` to every
/// `(document, embedding)` pair, flattening the results into a single vector.
///
/// This is the shared shape of most [`InsertDocuments`] implementations:
/// build one backend record per embedding, carrying the owning document's
/// serialized form.
pub fn flatten_embedded<Doc: Serialize, R>(
    documents: Vec<(Doc, Vec<Embedding>)>,
    mut f: impl FnMut(&Value, Embedding) -> Result<R, VectorStoreError>,
) -> Result<Vec<R>, VectorStoreError> {
    let mut records = Vec::new();
    for (document, embeddings) in documents {
        let json_document = serde_json::to_value(&document)?;
        for embedding in embeddings {
            records.push(f(&json_document, embedding)?);
        }
    }
    Ok(records)
}

/// Trait for inserting documents and embeddings into a vector store.
pub trait InsertDocuments: WasmCompatSend + WasmCompatSync {
    /// Insert precomputed embeddings for each document.
    ///
    /// Callers must supply at least one embedding per document. Empty-list
    /// behavior is backend-dependent and is not uniformly validated.
    fn insert_documents<Doc: Serialize + Embed + WasmCompatSend>(
        &self,
        documents: Vec<(Doc, Vec<Embedding>)>,
    ) -> impl std::future::Future<Output = Result<(), VectorStoreError>> + WasmCompatSend;
}

/// Trait for querying a vector store by similarity.
pub trait VectorStoreIndex: WasmCompatSend + WasmCompatSync {
    /// The filter type for this backend.
    type Filter: SearchFilter + WasmCompatSend + WasmCompatSync;

    /// Returns the top N most similar documents, most similar first.
    fn top_n<T: DeserializeOwned + WasmCompatSend>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> impl std::future::Future<Output = Result<Vec<VectorSearchResult<T>>, VectorStoreError>>
    + WasmCompatSend;

    /// Returns the top N most similar document IDs, most similar first.
    fn top_n_ids(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> impl std::future::Future<Output = Result<Vec<VectorSearchIdResult>, VectorStoreError>>
    + WasmCompatSend;
}

/// One document returned by [`VectorStoreIndex::top_n`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorSearchResult<T> {
    /// Backend similarity score. Its scale and direction follow the backend's metric.
    pub score: f64,
    /// Backend document ID.
    pub id: String,
    /// The stored document, deserialized as `T`.
    pub document: T,
}

/// One document ID returned by [`VectorStoreIndex::top_n_ids`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorSearchIdResult {
    /// Backend similarity score. Its scale and direction follow the backend's metric.
    pub score: f64,
    /// Backend document ID.
    pub id: String,
}

impl<T> VectorSearchResult<T> {
    /// Creates a match with its original score, ID and decoded document.
    pub fn new(score: f64, id: String, document: T) -> Self {
        Self {
            score,
            id,
            document,
        }
    }
}

impl VectorSearchIdResult {
    /// Creates a match with its original score and ID.
    pub fn new(score: f64, id: String) -> Self {
        Self { score, id }
    }
}

/// An index that implements both [`VectorStoreIndex`] searches with one query.
/// Select columns using [`SearchProjection::WITH_DOCUMENT`] and pass each
/// result's document decoder to [`SearchProjection::project`]. For different
/// wire rows, match [`SearchProjection::COLUMNS`] to return a typed batch.
pub trait ProjectedIndex: WasmCompatSend + WasmCompatSync {
    /// The backend's search filter.
    type Filter: SearchFilter + WasmCompatSend + WasmCompatSync;

    /// Runs the requested projection, preserving backend scores and order.
    fn search<P: SearchProjection>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> impl std::future::Future<Output = Result<Vec<P>, VectorStoreError>> + WasmCompatSend;
}

mod sealed {
    pub trait Projection {}
    impl<T> Projection for super::VectorSearchResult<T> {}
    impl Projection for super::VectorSearchIdResult {}
}

/// Identifies which typed batch a backend should return. Each variant carries
/// an identity function that gives the chosen batch the generic result type.
pub enum Columns<P: SearchProjection> {
    /// Only IDs and scores are needed.
    Ids(fn(Vec<VectorSearchIdResult>) -> Vec<P>),
    /// The backend also needs to decode each document.
    Documents(fn(Vec<VectorSearchResult<P::Document>>) -> Vec<P>),
}

/// The fields needed by a vector search result. Only [`VectorSearchResult`]
/// and [`VectorSearchIdResult`] select a projection.
pub trait SearchProjection: sealed::Projection + Sized {
    /// The type to decode when a document is requested.
    type Document: DeserializeOwned;
    /// The requested batch shape for backends with different wire rows.
    const COLUMNS: Columns<Self>;
    /// Whether to request the document from the backend.
    const WITH_DOCUMENT: bool = matches!(Self::COLUMNS, Columns::Documents(_));

    /// Builds one hit. Only document projections invoke `decode`.
    fn project(
        score: f64,
        id: String,
        decode: impl FnOnce() -> Result<Self::Document, VectorStoreError>,
    ) -> Result<Self, VectorStoreError>;

    /// Decodes a JSON document with [`crate::json_utils::from_value`]. ID-only
    /// searches invoke neither the metadata conversion nor the decoder.
    fn project_json(
        score: f64,
        id: String,
        metadata: impl FnOnce() -> Result<Value, VectorStoreError>,
    ) -> Result<Self, VectorStoreError> {
        Self::project(score, id, || {
            Ok(crate::json_utils::from_value(&metadata()?)?)
        })
    }
}

impl<T: DeserializeOwned> SearchProjection for VectorSearchResult<T> {
    type Document = T;
    const COLUMNS: Columns<Self> = Columns::Documents(std::convert::identity);

    fn project(
        score: f64,
        id: String,
        decode: impl FnOnce() -> Result<T, VectorStoreError>,
    ) -> Result<Self, VectorStoreError> {
        Ok(Self::new(score, id, decode()?))
    }
}

impl SearchProjection for VectorSearchIdResult {
    type Document = ();
    const COLUMNS: Columns<Self> = Columns::Ids(std::convert::identity);

    fn project(
        score: f64,
        id: String,
        _: impl FnOnce() -> Result<(), VectorStoreError>,
    ) -> Result<Self, VectorStoreError> {
        Ok(Self::new(score, id))
    }
}

impl<I: ProjectedIndex> VectorStoreIndex for I {
    type Filter = I::Filter;

    async fn top_n<T: DeserializeOwned + WasmCompatSend>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        self.search(req).await
    }

    async fn top_n_ids(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        self.search(req).await
    }
}

impl<T: VectorStoreIndex> Tool for T
where
    T::Filter: SearchFilter<Value = Value> + DeserializeOwned,
{
    const NAME: &'static str = "search_vector_store";
    type Error = VectorStoreError;
    type Args = VectorSearchRequest<T::Filter>;
    type Output = Vec<VectorSearchResult<Value>>;

    fn description(&self) -> String {
        "Retrieves the most relevant documents from a vector store based on a query.".to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The query string to search for relevant documents in the vector store."
                },
                "samples": {
                    "type": "integer",
                    "description": "The maximum number of samples / documents to retrieve.",
                    "default": 5,
                    "minimum": 1
                },
                "threshold": {
                    "type": "number",
                    "description": "Similarity search threshold. If present, any result with a distance less than this may be omitted from the final result."
                }
            },
            "required": ["query", "samples"]
        })
    }

    async fn call(
        &self,
        _: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        self.top_n(args).await
    }
}

#[cfg(test)]
mod tests;
