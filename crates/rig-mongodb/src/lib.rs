//! MongoDB vector store for Rig.
//!
//! [`MongoDbVectorIndex`] queries an existing MongoDB Atlas Vector Search index
//! through an aggregation pipeline, filtered by [`MongoDbSearchFilter`]. The
//! `rig` facade re-exports this crate as `rig::mongodb` under the `mongodb`
//! feature.
//!
//! Creating an index appends `rig-mongodb` and its version to the client's
//! handshake metadata, so servers can attribute the traffic.

use futures::StreamExt;
use mongodb::bson::{self, Bson, Document, doc, to_bson};

use rig_core::{
    Embed,
    embeddings::embedding::Embedding,
    vector_store::{
        InsertDocuments, VectorSearchIdResult, VectorSearchResult, VectorStoreError,
        VectorStoreIndex,
        request::{DynamicSearchFilter, Filter, FilterError, SearchFilter, VectorSearchRequest},
    },
    wasm_compat::WasmCompatSend,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchIndex {
    id: String,
    name: String,
    #[serde(rename = "type")]
    index_type: String,
    status: String,
    queryable: bool,
    latest_definition: LatestDefinition,
}

impl SearchIndex {
    async fn get_search_index<C: Send + Sync>(
        collection: mongodb::Collection<C>,
        index_name: &str,
    ) -> Result<SearchIndex, VectorStoreError> {
        collection
            .list_search_indexes()
            .name(index_name)
            .await
            .map_err(VectorStoreError::datastore)?
            .with_type::<SearchIndex>()
            .next()
            .await
            .transpose()
            .map_err(VectorStoreError::datastore)?
            .ok_or_else(|| VectorStoreError::DatastoreError("Index not found".into()))
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct LatestDefinition {
    fields: Vec<Field>,
}

impl LatestDefinition {
    /// The path of the first `vector` field; other fields, such as `filter`
    /// fields, are skipped.
    fn vector_path(self) -> Result<String, VectorStoreError> {
        self.fields
            .into_iter()
            .find(|field| field.field_type == FieldType::Vector)
            .map(|field| field.path)
            .ok_or_else(|| VectorStoreError::DatastoreError("No vector fields found".into()))
    }
}

/// One indexed field. Only the type and path are read, so `filter` fields,
/// which have no vector options, decode too.
#[derive(Debug, Serialize, Deserialize)]
struct Field {
    #[serde(rename = "type")]
    field_type: FieldType,
    path: String,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum FieldType {
    Vector,
    #[serde(other)]
    Other,
}

/// Vector index over a MongoDB collection.
///
/// Queries are embedded with the same model that populated the collection,
/// so results are meaningless under another model.
///
/// # Example
/// ```no_run
/// use rig_mongodb::{MongoDbVectorIndex, SearchParams};
/// use rig_core::{providers::openai::{self, OpenAI}, vector_store::{VectorStoreIndex, VectorSearchRequest}};
///
/// # async fn example() -> anyhow::Result<()> {
/// #[derive(serde::Deserialize, serde::Serialize, Debug)]
/// struct WordDefinition {
///     #[serde(rename = "_id")]
///     id: String,
///     definition: String,
///     embedding: Vec<f64>,
/// }
///
/// let mongodb_client = mongodb::Client::with_uri_str("mongodb://localhost:27017").await?; // <-- replace with your mongodb uri.
/// let openai = OpenAI::from_env()?;
///
/// let collection = mongodb_client.database("db").collection::<WordDefinition>(""); // <-- replace with your mongodb collection.
///
/// // <-- replace with your embedding model.
/// let model = openai.embedding(openai::TEXT_EMBEDDING_ADA_002, None);
/// let index = MongoDbVectorIndex::new(
///     collection,
///     model,
///     "vector_index", // <-- replace with the name of the index in your mongodb collection.
///     SearchParams::new(), // <-- field name in `Document` that contains the embeddings.
/// )
/// .await?;
///
/// let req = VectorSearchRequest::builder()
///     .query("My boss says I zindle too much, what does that mean?")
///     .samples(1)
///     .build();
///
/// // Query the index
/// let definitions = index
///     .top_n::<WordDefinition>(req)
///     .await?;
/// # Ok(())
/// # }
/// # let _ = example();
/// ```
pub struct MongoDbVectorIndex<C>
where
    C: Send + Sync,
{
    collection: mongodb::Collection<C>,
    model: rig_core::DynModel<rig_core::operation::Embedding>,
    index_name: String,
    embedded_field: String,
    search_params: SearchParams,
}

impl<C> MongoDbVectorIndex<C>
where
    C: Send + Sync,
{
    /// Embeds the query and runs the pipeline with the given `$project` stage.
    /// Errors when a result lacks a numeric `score` or an `_id`, whose BSON
    /// rendering (including quotes for strings) becomes the returned id.
    async fn run_search_pipeline(
        &self,
        req: &VectorSearchRequest<MongoDbSearchFilter>,
        project_stage: bson::Document,
    ) -> Result<Vec<(f64, String, serde_json::Value)>, VectorStoreError> {
        let bounds = search_bounds(&self.search_params, req.samples())?;
        let prompt_embedding = self.model.embed_text(req.query()).await?;
        let search = (self.index_name.as_str(), self.embedded_field.as_str());
        let pipeline = search_pipeline(search, bounds, prompt_embedding.vec, req, project_stage);

        let mut cursor = self
            .collection
            .aggregate(pipeline)
            .await
            .map_err(VectorStoreError::datastore)?
            .with_type::<serde_json::Value>();

        let mut results = Vec::new();
        while let Some(doc) = cursor.next().await {
            let doc = doc.map_err(VectorStoreError::datastore)?;
            let score = doc
                .get("score")
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| {
                    VectorStoreError::DatastoreError(
                        "MongoDB vector search result missing numeric score".into(),
                    )
                })?;
            let id = doc
                .get("_id")
                .ok_or_else(|| {
                    VectorStoreError::MissingIdError(
                        "MongoDB vector search result missing _id".to_string(),
                    )
                })?
                .to_string();
            results.push((score, id, doc));
        }

        tracing::info!(target: "rig",
            "Selected documents: {}",
            results.iter()
                .map(|(distance, id, _)| format!("{id} ({distance})"))
                .collect::<Vec<String>>()
                .join(", ")
        );

        Ok(results)
    }
}

/// The `$vectorSearch` limit for `samples` and, for approximate search, its
/// candidate count: the configured one, else ten times the limit. Errors when
/// either does not fit the stage's 32-bit counts, or when an approximate
/// search is configured with fewer candidates than the limit.
fn search_bounds(
    params: &SearchParams,
    samples: u64,
) -> Result<(u32, Option<u32>), VectorStoreError> {
    let too_many = || {
        let reason = format!("MongoDB vector search cannot take {samples} samples");
        VectorStoreError::DatastoreError(reason.into())
    };
    let limit = u32::try_from(samples).map_err(|_| too_many())?;
    let candidates = match (params.exact, params.num_candidates) {
        (Some(true), _) => None,
        (_, Some(candidates)) => Some(candidates),
        (_, None) => Some(limit.checked_mul(10).ok_or_else(too_many)?),
    };
    if let Some(candidates) = candidates.filter(|candidates| *candidates < limit) {
        let reason = format!(
            "MongoDB approximate vector search of {limit} samples needs at least as many candidates, but `num_candidates` is {candidates}"
        );
        return Err(VectorStoreError::DatastoreError(reason.into()));
    }
    Ok((limit, candidates))
}

/// The aggregation pipeline over the index and vector path `search`:
/// `$vectorSearch` with the request's filter, the score exposed as `score`,
/// a `$match` keeping scores at or above any request threshold, then
/// `project_stage`. A search with no candidate count is exact.
fn search_pipeline(
    (index_name, path): (&str, &str),
    (limit, candidates): (u32, Option<u32>),
    query_vector: Vec<f64>,
    req: &VectorSearchRequest<MongoDbSearchFilter>,
    project_stage: Document,
) -> Vec<Document> {
    let filter = req.filter().cloned().map(MongoDbSearchFilter::into_inner);
    let mut search = doc! {
        "index": index_name,
        "path": path,
        "queryVector": query_vector,
        "limit": limit,
        "filter": filter.unwrap_or_default(),
        "exact": candidates.is_none(),
    };
    search.extend(candidates.map(|candidates| ("numCandidates".to_owned(), candidates.into())));
    let score = doc! { "$addFields": { "score": { "$meta": "vectorSearchScore" } } };
    let threshold = req.threshold();
    let reaches = threshold.map(|least| doc! { "$match": { "score": { "$gte": least } } });
    let stages = [doc! { "$vectorSearch": search }, score].into_iter();
    stages.chain(reaches).chain([project_stage]).collect()
}

/// What is stored for one embedding of `document`: the document, the embedded
/// text, and the vector at `path`, whose dots nest it in subdocuments. Errors
/// when `path` has an empty segment, passes through a value that is not a
/// document, or names a field that is already stored.
fn embedded_document(
    path: &str,
    document: Bson,
    embedding: Embedding,
) -> Result<Document, VectorStoreError> {
    let mut stored = doc! { "document": document, "embedded_text": embedding.document };
    let refused = |reason: String| VectorStoreError::DatastoreError(reason.into());
    if path.split('.').any(str::is_empty) {
        return Err(refused(format!(
            "vector path `{path}` has an empty segment"
        )));
    }
    let mut parents = path.split('.');
    let leaf = parents.next_back().unwrap_or_default();
    let mut holder = &mut stored;
    for key in parents {
        let inner = holder
            .entry(key.to_owned())
            .or_insert_with(|| doc! {}.into());
        holder = inner.as_document_mut().ok_or_else(|| {
            refused(format!(
                "vector path `{path}` passes through non-document `{key}`"
            ))
        })?;
    }
    if holder.contains_key(leaf) {
        return Err(refused(format!(
            "vector path `{path}` names a field the stored document already has"
        )));
    }
    holder.insert(leaf, embedding.vec);
    Ok(stored)
}

impl<C> MongoDbVectorIndex<C>
where
    C: Send + Sync,
{
    /// Creates an index handle after confirming the named search index exists and
    /// is queryable. The embedded field is taken from the index's first `vector`
    /// field. Errors when the index is missing, not queryable, or defines no
    /// `vector` field. See the MongoDB [documentation](https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-type/)
    /// on creating vector indexes.
    ///
    /// Appends `rig-mongodb` and its version to the collection's client
    /// handshake metadata, so servers can attribute the traffic. Connections
    /// the client opened before this call keep their old metadata.
    pub async fn new(
        collection: mongodb::Collection<C>,
        model: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
        index_name: &str,
        search_params: SearchParams,
    ) -> Result<Self, VectorStoreError> {
        let driver_info = mongodb::options::DriverInfo::builder()
            .name("rig-mongodb")
            .version(env!("CARGO_PKG_VERSION").to_string())
            .build();
        collection
            .client()
            .append_metadata(driver_info)
            .map_err(VectorStoreError::datastore)?;
        let search_index = SearchIndex::get_search_index(collection.clone(), index_name).await?;

        if !search_index.queryable {
            return Err(VectorStoreError::DatastoreError(
                "Index is not queryable".into(),
            ));
        }

        let embedded_field = search_index.latest_definition.vector_path()?;

        Ok(Self {
            collection,
            model: model.into(),
            index_name: index_name.to_string(),
            embedded_field,
            search_params,
        })
    }
}

/// Backend search tuning for the `$vectorSearch` stage. See
/// [MongoDB Vector Search](https://www.mongodb.com/docs/atlas/atlas-vector-search/vector-search-stage/).
#[derive(Default)]
pub struct SearchParams {
    exact: Option<bool>,
    num_candidates: Option<u32>,
}

impl SearchParams {
    /// Initializes a new `SearchParams` with default values.
    pub fn new() -> Self {
        Self {
            exact: None,
            num_candidates: None,
        }
    }

    /// Selects exact (ENN) search instead of the default approximate (ANN) search.
    pub fn exact(mut self, exact: bool) -> Self {
        self.exact = Some(exact);
        self
    }

    /// Sets how many nearest neighbors approximate search considers. Exact
    /// search ignores it, as MongoDB rejects the two together.
    pub fn num_candidates(mut self, num_candidates: u32) -> Self {
        self.num_candidates = Some(num_candidates);
        self
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MongoDbSearchFilter(Document);

impl SearchFilter for MongoDbSearchFilter {
    type Value = Bson;

    fn eq(key: impl AsRef<str>, value: Self::Value) -> Self {
        let key = key.as_ref().to_owned();
        Self(doc! { key: value })
    }

    fn gt(key: impl AsRef<str>, value: Self::Value) -> Self {
        let key = key.as_ref().to_owned();
        Self(doc! { key: { "$gt": value } })
    }

    fn lt(key: impl AsRef<str>, value: Self::Value) -> Self {
        let key = key.as_ref().to_owned();
        Self(doc! { key: { "$lt": value } })
    }

    fn and(self, rhs: Self) -> Self {
        Self(doc! { "$and": [ self.0, rhs.0 ]})
    }

    fn or(self, rhs: Self) -> Self {
        Self(doc! { "$or": [ self.0, rhs.0 ]})
    }
}

impl MongoDbSearchFilter {
    fn into_inner(self) -> Document {
        self.0
    }

    pub fn gte(key: impl Into<String>, value: <Self as SearchFilter>::Value) -> Self {
        let key = key.into();
        Self(doc! { key: { "$gte": value } })
    }

    pub fn lte(key: impl Into<String>, value: <Self as SearchFilter>::Value) -> Self {
        let key = key.into();
        Self(doc! { key: { "$lte": value } })
    }

    pub fn not(self) -> Self {
        Self(doc! { "$nor": [self.0] })
    }

    /// Matches values at `key` whose BSON type alias is `typ`.
    pub fn is_type(key: impl Into<String>, typ: &'static str) -> Self {
        let key = key.into();
        Self(doc! { key: { "$type": typ } })
    }

    pub fn size(key: impl Into<String>, size: i32) -> Self {
        let key = key.into();
        Self(doc! { key: { "$size": size } })
    }

    /// Matches arrays at `key` containing every one of `values`.
    pub fn all(key: impl Into<String>, values: Vec<Bson>) -> Self {
        let key = key.into();
        Self(doc! { key: { "$all": values } })
    }

    /// Matches arrays at `key` with at least one element satisfying `condition`.
    pub fn any(key: impl Into<String>, condition: Document) -> Self {
        let key = key.into();
        Self(doc! { key: { "$elemMatch": condition } })
    }
}

impl DynamicSearchFilter for MongoDbSearchFilter {
    /// Fails with [`FilterError::Serialization`] for a value BSON cannot represent.
    fn from_dynamic_filter(filter: Filter<serde_json::Value>) -> Result<Self, FilterError> {
        filter.try_interpret(|v| to_bson(&v).map_err(|e| FilterError::Serialization(e.to_string())))
    }
}

impl<C> VectorStoreIndex for MongoDbVectorIndex<C>
where
    C: Sync + Send,
{
    type Filter = MongoDbSearchFilter;

    /// Returns matches with the search score. The embedding field is
    /// projected out, so `T` must not require it.
    async fn top_n<T: DeserializeOwned + WasmCompatSend>(
        &self,
        req: VectorSearchRequest<MongoDbSearchFilter>,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        let project_stage = doc! {
            "$project": {
                self.embedded_field.clone(): 0
            }
        };

        self.run_search_pipeline(&req, project_stage)
            .await?
            .into_iter()
            .map(|(score, id, doc)| {
                let doc_t: T =
                    rig_core::json_utils::from_value(&doc).map_err(VectorStoreError::JsonError)?;
                Ok(VectorSearchResult {
                    score,
                    id,
                    document: doc_t,
                })
            })
            .collect()
    }

    /// Like `top_n` but projects only the id and score.
    async fn top_n_ids(
        &self,
        req: VectorSearchRequest<MongoDbSearchFilter>,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        let project_stage = doc! {
            "$project": {
                "_id": 1,
                "score": 1
            },
        };

        Ok(self
            .run_search_pipeline(&req, project_stage)
            .await?
            .into_iter()
            .map(|(score, id, _)| VectorSearchIdResult { score, id })
            .collect())
    }
}

impl<C> InsertDocuments for MongoDbVectorIndex<C>
where
    C: Send + Sync,
{
    async fn insert_documents<Doc: Serialize + Embed + WasmCompatSend>(
        &self,
        documents: Vec<(Doc, Vec<Embedding>)>,
    ) -> Result<(), VectorStoreError> {
        let mongo_documents =
            rig_core::vector_store::flatten_embedded(documents, |json_doc, embedding| {
                let document = to_bson(json_doc).map_err(VectorStoreError::datastore)?;
                embedded_document(&self.embedded_field, document, embedding)
            })?;

        let collection = self.collection.clone_with_type::<mongodb::bson::Document>();

        collection
            .insert_many(mongo_documents)
            .await
            .map_err(VectorStoreError::datastore)?;

        Ok(())
    }
}

#[cfg(test)]
mod tests;
