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

    #[cfg(not(target_family = "wasm"))]
    /// Backend-specific datastore error.
    #[error("Datastore error: {0}")]
    DatastoreError(#[from] Box<dyn std::error::Error + Send + Sync + 'static>),

    /// Filter construction or translation failed.
    #[error("Filter error: {0}")]
    FilterError(#[from] FilterError),

    #[cfg(target_family = "wasm")]
    /// Backend-specific datastore error.
    #[error("Datastore error: {0}")]
    DatastoreError(#[from] Box<dyn std::error::Error + 'static>),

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
    #[cfg(not(target_family = "wasm"))]
    pub fn datastore(e: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::DatastoreError(Box::new(e))
    }

    /// Wraps a backend error as [`VectorStoreError::DatastoreError`].
    #[cfg(target_family = "wasm")]
    pub fn datastore(e: impl std::error::Error + 'static) -> Self {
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

const SEARCH_TOOL_NAME: &str = "search_vector_store";

fn search_tool_parameters() -> Value {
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
            },
            // Untyped so object-, string-, and arbitrary-JSON backend filters
            // all pass local schema validation before `F`'s deserializer runs.
            "filter": {
                "description": "Optional filter expression to narrow results by metadata."
            }
        },
        "required": ["query", "samples"]
    })
}

/// Drops the untyped `filter` property when `name` and `schema` match the
/// built-in `search_vector_store` tool schema.
///
/// Strict tool encoders call this before closing objects and rewriting
/// `required`, so `search_vector_store` keeps `strict: true` while every other
/// tool and every structured-output schema stays untouched.
pub(crate) fn omit_filter_for_strict_tool(name: &str, schema: &mut Value) {
    if name != SEARCH_TOOL_NAME || *schema != search_tool_parameters() {
        return;
    }
    if let Some(properties) = schema.get_mut("properties").and_then(Value::as_object_mut) {
        crate::json_utils::remove_preserving_order(properties, "filter");
    }
}

impl<T, F> Tool for T
where
    F: SearchFilter<Value = serde_json::Value>
        + WasmCompatSend
        + WasmCompatSync
        + serde::de::DeserializeOwned,
    T: VectorStoreIndex<Filter = F>,
{
    const NAME: &'static str = SEARCH_TOOL_NAME;
    type Error = VectorStoreError;
    type Args = VectorSearchRequest<F>;
    type Output = Vec<VectorSearchResult<Value>>;

    fn description(&self) -> String {
        "Retrieves the most relevant documents from a vector store based on a query.".to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        search_tool_parameters()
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
