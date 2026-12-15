//! PostgreSQL and pgvector vector store for Rig.
//!
//! [`PostgresVectorStore`] searches a table holding a `pgvector` embedding
//! column using a [`PgVectorDistanceFunction`] and optional [`PgSearchFilter`]
//! conditions. With the `memory` feature, `PostgresSessionStore` keeps
//! rig-memory sessions in the same database with separate named scopes. The `rig` facade re-exports
//! this crate as `rig::postgres` under the `postgres` feature, and enables
//! `memory` when its own `memory` feature is enabled too.

use std::{fmt::Display, ops::RangeInclusive};

use rig_core::{
    Embed,
    embeddings::Embedding,
    vector_store::{
        Columns, InsertDocuments, ProjectedIndex, SearchProjection, VectorSearchIdResult,
        VectorSearchResult, VectorStoreError,
        request::{InfixFilter, SearchFilter, SqlCondition, VectorSearchRequest},
    },
    wasm_compat::WasmCompatSend,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use sqlx::{PgPool, Postgres, postgres::PgArguments, query::QueryAs};
use uuid::Uuid;

#[cfg(feature = "memory")]
mod memory;
#[cfg(feature = "memory")]
pub use memory::PostgresSessionStore;

/// Vector store over a Postgres table. Queries are embedded with the same model
/// that populated the table, so results are meaningless under another model.
pub struct PostgresVectorStore {
    model: rig_core::DynModel<rig_core::operation::Embedding>,
    pg_pool: PgPool,
    documents_table: String,
    distance_function: PgVectorDistanceFunction,
}

/// pgvector distance operators. `Hamming` and `Jaccard` apply to binary vectors,
/// and all operators except L2, inner product, and cosine require pgvector 0.7.
pub enum PgVectorDistanceFunction {
    L2,
    InnerProduct,
    Cosine,
    L1,
    Hamming,
    Jaccard,
}

impl PgVectorDistanceFunction {
    /// Distance operator and prefix turning `(distance)` into a higher-is-better score.
    fn sql(&self) -> (&'static str, &'static str) {
        match self {
            Self::L2 => ("<->", "-"),
            Self::InnerProduct => ("<#>", "-"),
            Self::Cosine => ("<=>", "1 - "),
            Self::L1 => ("<+>", "-"),
            Self::Hamming => ("<~>", "-"),
            Self::Jaccard => ("<%>", "1 - "),
        }
    }
}

impl Display for PgVectorDistanceFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(self.sql().0)
    }
}

/// Bind placeholder token. Query rendering numbers the placeholders that
/// [`SqlCondition`] recorded, never other `$` characters in the text.
const PLACEHOLDER: &str = "$";

/// Postgres `WHERE` fragment with its bind values.
///
/// Values, `like`/`similar_to` patterns, and `between` bounds are bound as
/// parameters. Keys are spliced into the SQL verbatim so that expressions such
/// as `document->>'kind'` work, which means a key is executable SQL: never
/// build one from untrusted input.
#[derive(Clone, Default, Serialize, Deserialize, Debug)]
pub struct PgSearchFilter(SqlCondition<serde_json::Value>);

impl InfixFilter for PgSearchFilter {
    type Operand = serde_json::Value;

    fn compare(key: impl AsRef<str>, op: &'static str, value: Self::Operand) -> Self {
        Self(SqlCondition::binary(key, op, PLACEHOLDER, value))
    }

    fn join(self, op: &'static str, rhs: Self) -> Self {
        Self(self.0.combine(op, rhs.0))
    }
}

impl PgSearchFilter {
    pub fn not(self) -> Self {
        Self(self.0.not())
    }

    pub fn gte(key: impl Into<String>, value: <Self as SearchFilter>::Value) -> Self {
        Self::compare(key.into(), ">=", value)
    }

    pub fn lte(key: impl Into<String>, value: <Self as SearchFilter>::Value) -> Self {
        Self::compare(key.into(), "<=", value)
    }

    pub fn is_null(key: &str) -> Self {
        Self(SqlCondition::raw(format!("{key} is null")))
    }

    pub fn is_not_null(key: &str) -> Self {
        Self(SqlCondition::raw(format!("{key} is not null")))
    }

    /// SQL `BETWEEN` with both bounds bound as parameters. A non-finite float
    /// bound binds as `NULL`, so the condition matches no rows.
    pub fn between<T: Into<Value>>(key: impl AsRef<str>, range: RangeInclusive<T>) -> Self {
        let (lo, hi) = range.into_inner();
        Self(SqlCondition::between(
            key,
            PLACEHOLDER,
            lo.into(),
            hi.into(),
        ))
    }

    pub fn member(key: &str, values: Vec<<Self as SearchFilter>::Value>) -> Self {
        Self(SqlCondition::list(key, "IN", PLACEHOLDER, values))
    }

    // String matching ops

    /// Case-sensitive SQL `LIKE` match against a bound pattern, with `%` and `_`
    /// as wildcards. Pass the bare pattern, such as `%apple%`, without quotes.
    pub fn like(key: impl AsRef<str>, pattern: impl Into<String>) -> Self {
        Self::compare(key, "like", Value::String(pattern.into()))
    }

    /// SQL `SIMILAR TO` match against a bound pattern. Pass the bare pattern
    /// without quotes.
    pub fn similar_to(key: impl AsRef<str>, pattern: impl Into<String>) -> Self {
        Self::compare(key, "similar to", Value::String(pattern.into()))
    }
}

fn bind_value<S>(
    builder: QueryAs<'_, Postgres, S, PgArguments>,
    value: Value,
) -> QueryAs<'_, Postgres, S, PgArguments> {
    match value {
        Value::Null => builder.bind(Option::<String>::None),
        Value::Bool(b) => builder.bind(b),
        // Every i64 and u64 also converts to f64. The binding priority is
        // numeric (including integers), then text for out-of-range literals.
        Value::Number(num) => match num.as_f64() {
            Some(n) => builder.bind(n),
            None => builder.bind(num.to_string()),
        },
        Value::String(s) => builder.bind(s),
        Value::Array(xs) => {
            if let Some(xs) = xs
                .iter()
                .map(|v| v.as_str().map(str::to_string))
                .collect::<Option<Vec<_>>>()
            {
                builder.bind(xs)
            } else if let Some(xs) = xs.iter().map(Value::as_f64).collect::<Option<Vec<_>>>() {
                builder.bind(xs)
            } else if let Some(xs) = xs.iter().map(Value::as_bool).collect::<Option<Vec<_>>>() {
                builder.bind(xs)
            } else {
                builder.bind(Value::Array(xs))
            }
        }
        object => builder.bind(object),
    }
}

#[derive(Debug, Deserialize, sqlx::FromRow)]
pub struct SearchResult {
    id: Uuid,
    document: Value,
    distance: f64,
}

#[derive(Debug, Deserialize, sqlx::FromRow)]
pub struct SearchResultOnlyId {
    id: Uuid,
    distance: f64,
}

impl SearchResult {
    pub fn into_result<T: DeserializeOwned>(
        self,
    ) -> Result<VectorSearchResult<T>, VectorStoreError> {
        VectorSearchResult::project_json(self.distance, self.id.to_string(), || Ok(self.document))
    }
}

impl PostgresVectorStore {
    pub fn new(
        model: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
        pg_pool: PgPool,
        documents_table: Option<String>,
        distance_function: PgVectorDistanceFunction,
    ) -> Self {
        Self {
            model: model.into(),
            pg_pool,
            documents_table: documents_table.unwrap_or_else(|| String::from("documents")),
            distance_function,
        }
    }

    pub fn with_defaults(
        model: impl Into<rig_core::DynModel<rig_core::operation::Embedding>>,
        pg_pool: PgPool,
    ) -> Self {
        Self::new(model, pg_pool, None, PgVectorDistanceFunction::Cosine)
    }

    /// Embeds the query and runs the search, returning one row per result.
    /// Errors when the requested sample count exceeds `i64::MAX`.
    async fn run_search<R>(
        &self,
        req: VectorSearchRequest<PgSearchFilter>,
        with_document: bool,
    ) -> Result<Vec<R>, VectorStoreError>
    where
        R: for<'r> sqlx::FromRow<'r, sqlx::postgres::PgRow> + Send + Unpin,
    {
        let limit =
            i64::try_from(req.samples()).map_err(|_| VectorStoreError::SamplesOutOfRange {
                requested: req.samples(),
                max: i64::MAX as u64,
            })?;
        let embedded_query = pgvector::Vector::from(req.embed_f32(&self.model).await?);

        let (search_query, params) = render_search_query(
            &self.distance_function,
            &self.documents_table,
            with_document,
            req,
        );
        let builder = sqlx::query_as(sqlx::AssertSqlSafe(search_query))
            .bind(embedded_query)
            .bind(limit);

        let builder = params.into_iter().fold(builder, bind_value);

        builder
            .fetch_all(&self.pg_pool)
            .await
            .map_err(VectorStoreError::datastore)
    }
}

/// Renders the search SQL and the values bound after `$1` (query vector) and
/// `$2` (limit).
///
/// The threshold filters on a similarity expression inside the inner `SELECT`,
/// since the `distance` alias is only visible to the outer query. Returned
/// scores remain raw distances ordered ascending regardless of threshold.
fn render_search_query(
    distance_function: &PgVectorDistanceFunction,
    documents_table: &str,
    with_document: bool,
    req: VectorSearchRequest<PgSearchFilter>,
) -> (String, Vec<serde_json::Value>) {
    let document = if with_document { ", document" } else { "" };

    let (operator, score_prefix) = distance_function.sql();
    let mut params = Vec::new();
    let mut where_clause = String::new();
    if let Some(threshold) = req.threshold() {
        where_clause = format!("WHERE ({score_prefix}(embedding {operator} $1) >= $3)");
        params.push(Value::from(threshold));
    }
    if let Some(filter) = req.into_filter() {
        let first = 3 + params.len();
        where_clause.push_str(if where_clause.is_empty() {
            "WHERE ("
        } else {
            " AND ("
        });
        where_clause.push_str(&filter.0.render_placeholders(|i| format!("${}", first + i)));
        where_clause.push(')');
        params.extend(filter.0.into_parts().1);
    }

    let query = format!(
        "
            SELECT id{document}, distance FROM ( \
              SELECT DISTINCT ON (id) id{document}, embedding {operator} $1 as distance \
              FROM {documents_table} \
              {where_clause} \
              ORDER BY id, distance \
            ) as d \
            ORDER BY distance \
            LIMIT $2"
    );

    (query, params)
}

impl InsertDocuments for PostgresVectorStore {
    async fn insert_documents<Doc: Serialize + Embed + WasmCompatSend>(
        &self,
        documents: Vec<(Doc, Vec<Embedding>)>,
    ) -> Result<(), VectorStoreError> {
        let insert = format!(
            "INSERT INTO {} (id, document, embedded_text, embedding) VALUES ($1, $2, $3, $4)",
            self.documents_table
        );
        for (document, embeddings) in documents {
            let id = Uuid::new_v4();
            let json_document = serde_json::to_value(&document)?;

            for embedding in embeddings {
                sqlx::query(sqlx::AssertSqlSafe(insert.clone()))
                    .bind(id)
                    .bind(&json_document)
                    .bind(&embedding.document)
                    .bind(&embedding.vec)
                    .execute(&self.pg_pool)
                    .await
                    .map_err(VectorStoreError::datastore)?;
            }
        }

        Ok(())
    }
}

impl ProjectedIndex for PostgresVectorStore {
    type Filter = PgSearchFilter;

    /// Returns up to `samples` documents scored by distance, ordered by
    /// ascending distance. A row whose document fails to deserialize fails the
    /// search with [`VectorStoreError::JsonError`].
    async fn search<P: SearchProjection>(
        &self,
        req: VectorSearchRequest<Self::Filter>,
    ) -> Result<Vec<P>, VectorStoreError> {
        Ok(match P::COLUMNS {
            Columns::Ids(ids) => {
                let rows: Vec<SearchResultOnlyId> = self.run_search(req, false).await?;
                ids(rows
                    .into_iter()
                    .map(|row| VectorSearchIdResult::new(row.distance, row.id.to_string()))
                    .collect())
            }
            Columns::Documents(documents) => {
                let rows: Vec<SearchResult> = self.run_search(req, true).await?;
                documents(
                    rows.into_iter()
                        .map(SearchResult::into_result)
                        .collect::<Result<_, _>>()?,
                )
            }
        })
    }
}

#[cfg(test)]
mod tests;
