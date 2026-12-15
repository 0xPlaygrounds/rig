//! ScyllaDB vector store for Rig.
//!
//! [`ScyllaDbVectorStore`] stores documents and embeddings in a ScyllaDB table
//! and scores candidates with cosine similarity in the client process. The `rig`
//! facade re-exports this crate as `rig::scylladb` under the `scylladb` feature.

use rig_core::{
    Embed,
    embeddings::Embedding,
    vector_store::{
        InsertDocuments, ProjectedIndex, SearchProjection, VectorStoreError,
        request::{
            DynamicSearchFilter, Filter, FilterError, SearchFilter, SqlCondition,
            VectorSearchRequest,
        },
    },
    wasm_compat::WasmCompatSend,
};
use scylla::{
    client::{Compression, session::Session, session_builder::SessionBuilder},
    statement::prepared::PreparedStatement,
    value::CqlValue,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    hash::Hash,
    sync::{Arc, RwLock},
};
use uuid::Uuid;

/// Vector store backed by a ScyllaDB table.
///
/// Queries are embedded with the same model that populated the table, so
/// results are meaningless under another model. Every search reads the matching
/// rows and ranks them client-side.
pub struct ScyllaDbVectorStore {
    model: rig_core::DynModel<rig_core::operation::Embedding>,
    pub session: Arc<Session>,
    keyspace: String,
    table: String,
    /// Vector width enforced on insertion.
    dimensions: usize,
    insert_stmt: PreparedStatement,
    search_stmt: PreparedStatement,
    get_by_id_stmt: PreparedStatement,
    /// Additional scans keyed by projection and condition, not bound values.
    cache: Arc<RwLock<HashMap<String, PreparedStatement>>>,
}

/// Converts a JSON value into a bindable CQL value. Nulls become
/// [`CqlValue::Empty`] and unrepresentable numbers are rejected.
fn cql_value_from_json(value: serde_json::Value) -> Result<CqlValue, FilterError> {
    use scylla::value::CqlVarint;
    use serde_json::Value;

    match value {
        Value::Bool(b) => Ok(CqlValue::Boolean(b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(CqlValue::BigInt(i))
            } else if let Some(u) = n.as_u64() {
                // The leading zero byte keeps the big-endian varint positive.
                let mut bytes = vec![0u8];
                bytes.extend_from_slice(&u.to_be_bytes());
                Ok(CqlValue::Varint(CqlVarint::from_signed_bytes_be(bytes)))
            } else if let Some(f) = n.as_f64() {
                Ok(CqlValue::Double(f))
            } else {
                Err(FilterError::Expected {
                    expected: "Valid number".into(),
                    got: "Invalid number".into(),
                })
            }
        }
        Value::String(s) => Ok(CqlValue::Text(s)),
        Value::Array(arr) => Ok(CqlValue::List(
            arr.into_iter()
                .map(cql_value_from_json)
                .collect::<Result<_, _>>()?,
        )),
        Value::Object(map) => {
            let pairs = map
                .into_iter()
                .map(|(k, v)| Ok((CqlValue::Text(k), cql_value_from_json(v)?)))
                .collect::<Result<Vec<_>, FilterError>>()?;
            Ok(CqlValue::Map(pairs))
        }
        Value::Null => Ok(CqlValue::Empty),
    }
}

/// Bind placeholder token CQL expects.
const PLACEHOLDER: &str = "?";

/// CQL `WHERE` fragment with its bind values. Keys are spliced into the
/// statement verbatim; only values are bound.
#[derive(Clone, Debug)]
pub struct ScyllaSearchFilter(SqlCondition<CqlValue>);

/// Hashes only the condition text, since bound values do not change the
/// prepared statement.
impl Hash for ScyllaSearchFilter {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.condition().hash(state);
    }
}

impl SearchFilter for ScyllaSearchFilter {
    type Value = CqlValue;

    fn eq(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self(SqlCondition::binary(key, "=", PLACEHOLDER, value))
    }

    fn gt(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self(SqlCondition::binary(key, ">", PLACEHOLDER, value))
    }

    fn lt(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self(SqlCondition::binary(key, "<", PLACEHOLDER, value))
    }

    fn and(self, rhs: Self) -> Self {
        Self(self.0.and(rhs.0))
    }

    fn or(self, rhs: Self) -> Self {
        Self(self.0.or(rhs.0))
    }
}

impl ScyllaSearchFilter {
    fn condition(&self) -> &str {
        self.0.condition()
    }

    fn params(&self) -> &[CqlValue] {
        self.0.params()
    }

    pub fn not(self) -> Self {
        Self(self.0.not())
    }

    pub fn gte(key: impl Into<String>, value: <Self as SearchFilter>::Value) -> Self {
        let key = key.into();
        Self(SqlCondition::binary(key, ">=", PLACEHOLDER, value))
    }

    pub fn lte(key: impl Into<String>, value: <Self as SearchFilter>::Value) -> Self {
        let key = key.into();
        Self(SqlCondition::binary(key, "<=", PLACEHOLDER, value))
    }

    pub fn ne(key: impl Into<String>, value: <Self as SearchFilter>::Value) -> Self {
        let key = key.into();
        Self(SqlCondition::binary(key, "!=", PLACEHOLDER, value))
    }

    pub fn member(key: impl Into<String>, values: Vec<<Self as SearchFilter>::Value>) -> Self {
        let key = key.into();
        Self(SqlCondition::list(key, "IN", PLACEHOLDER, values))
    }
}

impl DynamicSearchFilter for ScyllaSearchFilter {
    fn from_dynamic_filter(filter: Filter<serde_json::Value>) -> Result<Self, FilterError> {
        filter.try_interpret(cql_value_from_json)
    }
}

/// Column order shared by inserts, lookups and full-document scans.
const DOCUMENT_COLUMNS: &str = "id, vector, metadata, created_at";

impl ScyllaDbVectorStore {
    /// Creates a store, creating the keyspace and table when absent and
    /// preparing the fixed statements.
    ///
    /// The keyspace is created with `SimpleStrategy` at replication factor one.
    /// `keyspace` and `table` are spliced into every statement verbatim.
    /// `dimensions` is the vector width insertion enforces.
    pub async fn new(
        model: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
        session: Session,
        keyspace: &str,
        table: &str,
        dimensions: usize,
    ) -> Result<Self, VectorStoreError> {
        let session = Arc::new(session);

        let create_keyspace_cql = format!(
            "CREATE KEYSPACE IF NOT EXISTS {keyspace} WITH REPLICATION = {{
                'class': 'SimpleStrategy',
                'replication_factor': 1
            }}"
        );
        session
            .query_unpaged(create_keyspace_cql, &[])
            .await
            .map_err(VectorStoreError::datastore)?;

        // Embeddings are stored as float lists because scoring happens client-side.
        let create_table_cql = format!(
            "CREATE TABLE IF NOT EXISTS {keyspace}.{table} (
                id UUID PRIMARY KEY,
                vector LIST<FLOAT>,
                metadata TEXT,
                created_at BIGINT
            )"
        );
        session
            .query_unpaged(create_table_cql, &[])
            .await
            .map_err(VectorStoreError::datastore)?;

        let insert_stmt = session
            .prepare(format!(
                "INSERT INTO {keyspace}.{table} ({DOCUMENT_COLUMNS}) VALUES (?, ?, ?, ?)"
            ))
            .await
            .map_err(VectorStoreError::datastore)?;

        let select = format!("SELECT {DOCUMENT_COLUMNS} FROM {keyspace}.{table}");
        let search_stmt = session
            .prepare(select.clone())
            .await
            .map_err(VectorStoreError::datastore)?;

        let get_by_id_stmt = session
            .prepare(format!("{select} WHERE id = ?"))
            .await
            .map_err(VectorStoreError::datastore)?;

        Ok(Self {
            model: model.into(),
            session,
            keyspace: keyspace.to_string(),
            table: table.to_string(),
            dimensions,
            insert_stmt,
            search_stmt,
            get_by_id_stmt,
            cache: Default::default(),
        })
    }

    pub fn session(&self) -> &Arc<Session> {
        &self.session
    }

    pub fn keyspace(&self) -> &str {
        &self.keyspace
    }

    pub fn table(&self) -> &str {
        &self.table
    }

    /// Looks up one stored document by row id, returning `None` when no row
    /// matches. Errors when `id` is not a UUID or the payload does not
    /// deserialize into `T`.
    pub async fn get_by_id<T: for<'a> Deserialize<'a> + Send>(
        &self,
        id: &str,
    ) -> Result<Option<T>, VectorStoreError> {
        let uuid = Uuid::parse_str(id).map_err(VectorStoreError::datastore)?;

        let result = self
            .session
            .execute_unpaged(&self.get_by_id_stmt, (uuid,))
            .await
            .map_err(VectorStoreError::datastore)?;

        let rows_result = result
            .into_rows_result()
            .map_err(VectorStoreError::datastore)?;

        rows_result
            .rows::<(Uuid, Vec<f32>, String, i64)>()
            .map_err(VectorStoreError::datastore)?
            .next()
            .transpose()
            .map_err(VectorStoreError::datastore)?
            .map(|(_, _, metadata, _)| serde_json::from_str(&metadata))
            .transpose()
            .map_err(VectorStoreError::JsonError)
    }

    /// Scores candidates against one query, returning zero for a zero norm.
    /// The dot product uses the shared prefix, the norms the full vectors.
    fn cosine_similarity(query: &[f32]) -> impl Fn(&[f32]) -> f32 {
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let query_norm = norm(query);
        move |vector| {
            let vector_norm = norm(vector);
            if query_norm == 0.0 || vector_norm == 0.0 {
                return 0.0;
            }
            let dot: f32 = query.iter().zip(vector).map(|(a, b)| a * b).sum();
            dot / (query_norm * vector_norm)
        }
    }

    /// Reuses the default scan or prepares one for this projection and predicate.
    async fn scan<P: SearchProjection>(
        &self,
        filter: Option<&ScyllaSearchFilter>,
    ) -> Result<PreparedStatement, VectorStoreError> {
        if P::WITH_DOCUMENT && filter.is_none() {
            return Ok(self.search_stmt.clone());
        }
        let columns = if P::WITH_DOCUMENT {
            DOCUMENT_COLUMNS
        } else {
            "id, vector"
        };
        let mut query = format!("SELECT {columns} FROM {}.{}", self.keyspace, self.table);
        if let Some(filter) = filter {
            query.push_str(&format!(" WHERE {} ALLOW FILTERING", filter.condition()));
        }
        if let Some(statement) = self
            .cache
            .read()
            .ok()
            .and_then(|cache| cache.get(&query).cloned())
        {
            return Ok(statement);
        }
        let statement = self
            .session
            .prepare(query.clone())
            .await
            .map_err(VectorStoreError::datastore)?;
        let mut cache = self.cache.write().map_err(|e| {
            VectorStoreError::DatastoreError(format!("Error writing statement cache: {e}").into())
        })?;
        cache.insert(query, statement.clone());
        Ok(statement)
    }
}

impl InsertDocuments for ScyllaDbVectorStore {
    async fn insert_documents<Doc: Serialize + Embed + WasmCompatSend>(
        &self,
        documents: Vec<(Doc, Vec<Embedding>)>,
    ) -> Result<(), VectorStoreError> {
        for (document, embeddings) in documents {
            let metadata = serde_json::to_string(&document)?;
            let now = chrono::Utc::now().timestamp();

            for embedding in embeddings.into_iter() {
                let vector: Vec<f32> = embedding.vec.into_iter().map(|x| x as f32).collect();

                if vector.len() != self.dimensions {
                    return Err(VectorStoreError::DatastoreError(
                        format!(
                            "Vector dimension mismatch: expected {}, got {}",
                            self.dimensions,
                            vector.len()
                        )
                        .into(),
                    ));
                }

                let id = Uuid::new_v4();

                self.session
                    .execute_unpaged(&self.insert_stmt, (id, vector, &metadata, now))
                    .await
                    .map_err(VectorStoreError::datastore)?;
            }
        }

        Ok(())
    }
}

impl ProjectedIndex for ScyllaDbVectorStore {
    type Filter = ScyllaSearchFilter;

    /// Returns matches scored by cosine similarity and keyed by row id. Scoring reads
    /// every row the filter admits, so cost grows with the scanned table.
    async fn search<P: SearchProjection>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<P>, VectorStoreError> {
        let query_vector = req.embed_f32(&self.model).await?;

        let statement = self.scan::<P>(req.filter()).await?;
        let params = req
            .filter()
            .map(ScyllaSearchFilter::params)
            .unwrap_or_default();

        let results = self
            .session
            .execute_unpaged(&statement, params)
            .await
            .map_err(VectorStoreError::datastore)?;

        let rows_result = results
            .into_rows_result()
            .map_err(VectorStoreError::datastore)?;

        let score_vector = Self::cosine_similarity(&query_vector);
        let mut candidates = Vec::new();
        let mut consider = |id: Uuid, vector: Vec<f32>, metadata: String| {
            let score = score_vector(&vector) as f64;
            if !req.threshold().is_some_and(|threshold| score < threshold) {
                candidates.push((score, id, metadata));
            }
        };
        if P::WITH_DOCUMENT {
            for row in rows_result
                .rows::<(Uuid, Vec<f32>, String, i64)>()
                .map_err(VectorStoreError::datastore)?
            {
                let (id, vector, metadata, _) = row.map_err(VectorStoreError::datastore)?;
                consider(id, vector, metadata);
            }
        } else {
            for row in rows_result
                .rows::<(Uuid, Vec<f32>)>()
                .map_err(VectorStoreError::datastore)?
            {
                let (id, vector) = row.map_err(VectorStoreError::datastore)?;
                consider(id, vector, String::new());
            }
        }

        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        candidates.truncate(req.samples() as usize);

        candidates
            .into_iter()
            .map(|(score, id, metadata)| {
                P::project(score, id.to_string(), || {
                    Ok(serde_json::from_str(&metadata)?)
                })
            })
            .collect()
    }
}

/// Opens an LZ4-compressed session to a single known node.
pub async fn create_session(uri: &str) -> Result<Session, VectorStoreError> {
    SessionBuilder::new()
        .known_node(uri)
        .compression(Some(Compression::Lz4))
        .build()
        .await
        .map_err(VectorStoreError::datastore)
}

#[cfg(test)]
mod tests;
