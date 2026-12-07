//! Milvus vector store for Rig.
//!
//! [`MilvusVectorStore`] inserts and searches entities through the Milvus v2
//! HTTP API, narrowed by a [`Filter`] expression. The `rig` facade re-exports
//! this crate as `rig::milvus` under the `milvus` feature.

mod filter;

pub use filter::{Filter, MilvusValue};

use reqwest::StatusCode;
use rig_core::{
    Embed,
    embeddings::Embedding,
    vector_store::{
        InsertDocuments, VectorSearchIdResult, VectorSearchResult, VectorStoreError,
        VectorStoreIndex,
        request::{SearchFilter, VectorSearchRequest},
    },
    wasm_compat::WasmCompatSend,
};
use rig_reqwest::from_reqwest;
use serde::{Deserialize, Serialize, de::DeserializeOwned};

/// Vector store backed by a [Milvus](https://milvus.io/) collection.
///
/// Queries are embedded with the same model that populated the collection,
/// so results are meaningless under another model.
pub struct MilvusVectorStore {
    model: rig_core::DynModel<rig_core::operation::Embedding>,
    base_url: String,
    client: reqwest::Client,
    database_name: String,
    collection_name: String,
    token: Option<String>,
}

/// One row written by [`InsertDocuments`], holding the document serialized as a
/// JSON string alongside its embedding and source text.
#[derive(Debug, Serialize, Deserialize)]
pub struct CreateRecord {
    document: String,
    embedded_text: String,
    embedding: Vec<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct InsertRequest<'a> {
    data: Vec<CreateRecord>,
    collection_name: &'a str,
    db_name: &'a str,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchRequest<'a> {
    collection_name: &'a str,
    db_name: &'a str,
    data: Vec<f64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    filter: String,
    anns_field: &'a str,
    limit: u64,
    output_fields: Vec<&'a str>,
}

/// Status fields of the Milvus response envelope. `code` is 0 or 200 on
/// success, depending on the Milvus release, and otherwise `message` explains
/// the failure.
#[derive(Debug, Deserialize)]
struct Status {
    code: i64,
    #[serde(default)]
    message: Option<String>,
}

/// Rows of a search response envelope.
#[derive(Debug, Deserialize)]
struct SearchData<T> {
    data: Vec<T>,
}

/// Checks the status of an HTTP 200 body, ignoring its data. A failing Milvus
/// code is an error carrying the code and any message from the service.
fn check_status(body: &str) -> Result<(), VectorStoreError> {
    let Status { code, message } = serde_json::from_str(body)?;
    if matches!(code, 0 | 200) {
        return Ok(());
    }

    let message = match message.filter(|message| !message.is_empty()) {
        Some(message) => format!("Milvus code {code}: {message}"),
        None => format!("Milvus code {code}"),
    };
    Err(VectorStoreError::ExternalAPIError(StatusCode::OK, message))
}

/// Decodes the rows of an HTTP 200 search body after checking its status.
/// Missing or null data is an error.
fn decode_rows<T: DeserializeOwned>(body: &str) -> Result<Vec<T>, VectorStoreError> {
    check_status(body)?;

    Ok(serde_json::from_str::<SearchData<T>>(body)?.data)
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchResultData<T> {
    id: i64,
    distance: f64,
    document: T,
}

/// Row shape for the id-only search path.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchResultDataOnlyId {
    id: i64,
    distance: f64,
}

impl MilvusVectorStore {
    /// Creates a store over a collection reached at `base_url`, which is the
    /// Milvus instance or Zilliz cluster endpoint. Requests are unauthenticated
    /// until [`MilvusVectorStore::auth`] supplies credentials.
    pub fn new(
        model: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
        base_url: String,
        database_name: String,
        collection_name: String,
    ) -> Self {
        Self {
            model: model.into(),
            base_url,
            client: reqwest::Client::new(),
            database_name,
            collection_name,
            token: None,
        }
    }

    /// Sets the credentials sent as a `Bearer username:password` authorization
    /// header on every request.
    pub fn auth(mut self, username: &str, password: &str) -> Self {
        let str = format!("{username}:{password}");
        self.token = Some(str);

        self
    }

    fn create_insert_request(&self, data: Vec<CreateRecord>) -> InsertRequest<'_> {
        InsertRequest {
            data,
            collection_name: &self.collection_name,
            db_name: &self.database_name,
        }
    }

    /// Builds the search body. Any request threshold becomes a
    /// `distance >= threshold` condition combined with the request filter.
    fn create_search_request(
        &self,
        data: Vec<f64>,
        req: &VectorSearchRequest<Filter>,
        id_only: bool,
    ) -> SearchRequest<'_> {
        const OUTPUT_FIELDS: [&str; 4] = ["id", "distance", "document", "embeddedText"];
        const OUTPUT_FIELDS_ID_ONLY: [&str; 2] = ["id", "distance"];

        let output_fields = if id_only {
            OUTPUT_FIELDS_ID_ONLY.to_vec()
        } else {
            OUTPUT_FIELDS.to_vec()
        };

        let threshold = req
            .threshold()
            .map(|thresh| Filter::gte("distance", thresh.into()));

        let filter = match (threshold, req.filter()) {
            (Some(thresh), Some(filter)) => thresh.and(filter.clone()).into_inner(),
            (Some(thresh), _) => thresh.into_inner(),
            (_, Some(filter)) => filter.clone().into_inner(),
            _ => String::new(),
        };

        SearchRequest {
            collection_name: &self.collection_name,
            db_name: &self.database_name,
            data,
            filter,
            anns_field: "embedding",
            limit: req.samples(),
            output_fields,
        }
    }

    /// Posts a body to the `operation` entity endpoint and returns the response
    /// body. A non-200 status is an error carrying the response body.
    async fn post_entity(
        &self,
        operation: &str,
        body: &impl Serialize,
    ) -> Result<String, VectorStoreError> {
        let url = format!("{}/v2/vectordb/entities/{operation}", self.base_url);
        let mut request = self.client.post(url).body(serde_json::to_string(body)?);
        if let Some(ref token) = self.token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }

        let res = request.send().await.map_err(from_reqwest)?;
        let status = res.status();
        let text = res.text().await.map_err(from_reqwest)?;
        if status != StatusCode::OK {
            return Err(VectorStoreError::ExternalAPIError(status, text));
        }

        Ok(text)
    }

    /// Embeds the query and returns the rows the search endpoint reports.
    async fn search<Row: DeserializeOwned>(
        &self,
        req: &VectorSearchRequest<Filter>,
        id_only: bool,
    ) -> Result<Vec<Row>, VectorStoreError> {
        let embedding = self.model.embed_text(req.query()).await?;
        let body = self.create_search_request(embedding.vec, req, id_only);

        decode_rows(&self.post_entity("search", &body).await?)
    }
}

impl InsertDocuments for MilvusVectorStore {
    async fn insert_documents<Doc: Serialize + Embed + WasmCompatSend>(
        &self,
        documents: Vec<(Doc, Vec<Embedding>)>,
    ) -> Result<(), VectorStoreError> {
        let data =
            rig_core::vector_store::flatten_embedded(documents, |json_document, embedding| {
                Ok(CreateRecord {
                    document: serde_json::to_string(json_document)?,
                    embedded_text: embedding.document,
                    embedding: embedding.vec,
                })
            })?;

        let body = self
            .post_entity("insert", &self.create_insert_request(data))
            .await?;

        check_status(&body)
    }
}

impl VectorStoreIndex for MilvusVectorStore {
    type Filter = Filter;

    /// Returns matches scored by distance, in the order Milvus reports.
    async fn top_n<T: DeserializeOwned + WasmCompatSend>(
        &self,
        req: VectorSearchRequest<Filter>,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        let rows: Vec<SearchResultData<T>> = self.search(&req, false).await?;

        let res = rows
            .into_iter()
            .map(|x| VectorSearchResult {
                score: x.distance,
                id: x.id.to_string(),
                document: x.document,
            })
            .collect();

        Ok(res)
    }

    /// Like `top_n` but returns only scores and ids, without requesting documents.
    async fn top_n_ids(
        &self,
        req: VectorSearchRequest<Filter>,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        let rows: Vec<SearchResultDataOnlyId> = self.search(&req, true).await?;

        let res = rows
            .into_iter()
            .map(|x| VectorSearchIdResult {
                score: x.distance,
                id: x.id.to_string(),
            })
            .collect();

        Ok(res)
    }
}

#[cfg(test)]
mod tests;
