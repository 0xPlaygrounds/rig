/// f32 slice -> the little-endian blob `build_search_query` now takes.
fn query_blob(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|x| x.to_le_bytes()).collect()
}
use super::*;
use rig_core::vector_store::{VectorSearchIdResult, VectorSearchResult, VectorStoreIndex};
use rusqlite::ffi::{sqlite3, sqlite3_api_routines, sqlite3_auto_extension};
use sqlite_vec::sqlite3_vec_init;
use std::cmp::Ordering;
use std::os::raw::c_char;
use std::sync::Once;
use tokio_rusqlite::Connection;

const SCORE_EPSILON: f64 = 1e-5;

fn test_metadata_columns() -> Vec<SqliteMetadataColumn> {
    vec![SqliteMetadataColumn {
        name: "category",
        metadata_type: SqliteMetadataType::Text,
        collated: false,
    }]
}

fn typed_metadata_columns() -> Vec<SqliteMetadataColumn> {
    vec![
        SqliteMetadataColumn {
            name: "priority",
            metadata_type: SqliteMetadataType::Integer,
            collated: false,
        },
        SqliteMetadataColumn {
            name: "rating",
            metadata_type: SqliteMetadataType::Float,
            collated: false,
        },
        SqliteMetadataColumn {
            name: "published",
            metadata_type: SqliteMetadataType::Boolean,
            collated: false,
        },
    ]
}

#[test]
fn json_column_text_decodes_to_json_object() -> anyhow::Result<()> {
    let column = DecodedColumn::from_column(Column::new("metadata", "JSON"));
    let value = column.decode(
        0,
        ValueRef::Text(br#"{"knowledge_doc_id":361,"knowledge_id":1,"user_id":1}"#),
    )?;

    let expected = serde_json::json!({
        "knowledge_doc_id": 361,
        "knowledge_id": 1,
        "user_id": 1
    });
    anyhow::ensure!(
        value == expected,
        "JSON column text should decode to a JSON object, got {value:?}"
    );

    Ok(())
}

#[test]
fn text_column_json_looking_text_stays_string() -> anyhow::Result<()> {
    let column = DecodedColumn::from_column(Column::new("metadata", "TEXT"));
    let value = column.decode(
        0,
        ValueRef::Text(br#"{"knowledge_doc_id":361,"knowledge_id":1,"user_id":1}"#),
    )?;

    let expected = serde_json::json!(r#"{"knowledge_doc_id":361,"knowledge_id":1,"user_id":1}"#);
    anyhow::ensure!(
        value == expected,
        "TEXT column should preserve JSON-looking text as a string, got {value:?}"
    );

    Ok(())
}

#[test]
fn json_column_invalid_text_returns_conversion_error() -> anyhow::Result<()> {
    let column = DecodedColumn::from_column(Column::new("metadata", "JSON"));
    let err = match column.decode(0, ValueRef::Text(b"not json")) {
        Ok(value) => anyhow::bail!("invalid JSON column text should fail, got {value:?}"),
        Err(err) => err,
    };

    anyhow::ensure!(
        matches!(
            err,
            rusqlite::Error::FromSqlConversionFailure(0, Type::Text, _)
        ),
        "invalid JSON column text should return a conversion error, got {err}"
    );

    Ok(())
}

#[test]
fn json_binding_round_trips_json_column() -> anyhow::Result<()> {
    let value = serde_json::json!({
        "knowledge_doc_id": 361,
        "knowledge_id": 1,
        "user_id": 1
    });
    let binding =
        Column::new("metadata", "JSON").bind(|value: &serde_json::Value| value.to_string());
    anyhow::ensure!(binding.column.col_type == "JSON");
    let encode = binding
        .value
        .ok_or_else(|| anyhow::anyhow!("missing JSON encoder"))?;
    let text = match encode(&value) {
        Value::Text(text) => text,
        value => {
            anyhow::bail!("serde_json::Value should serialize as JSON text, got {value:?}")
        }
    };

    let column = DecodedColumn::from_column(binding.column);
    let round_trip = column.decode(0, ValueRef::Text(text.as_bytes()))?;
    anyhow::ensure!(
        round_trip == value,
        "serde_json::Value should round-trip through a JSON column, got {round_trip:?}"
    );

    Ok(())
}

fn filter_error<T: std::fmt::Debug>(
    result: Result<T, FilterError>,
    context: &str,
) -> anyhow::Result<FilterError> {
    match result {
        Ok(value) => anyhow::bail!("{context} should have failed, got {value:?}"),
        Err(err) => Ok(err),
    }
}

fn ensure_vector_store_filter_error<T: std::fmt::Debug>(
    result: Result<T, VectorStoreError>,
    context: &str,
) -> anyhow::Result<()> {
    match result {
        Err(VectorStoreError::FilterError(_)) => Ok(()),
        Err(err) => anyhow::bail!("{context} returned unexpected error: {err}"),
        Ok(value) => anyhow::bail!("{context} should have failed, got {value:?}"),
    }
}

#[test]
fn threshold_filter_uses_computed_similarity_expression() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_threshold(0.95);

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &[],
        5,
    )?;

    anyhow::ensure!(
        where_clause.contains("e.embedding MATCH ?"),
        "missing vector match constraint: {where_clause}"
    );
    anyhow::ensure!(
        where_clause.contains("k = ?"),
        "missing vector k constraint: {where_clause}"
    );
    anyhow::ensure!(
        where_clause.contains("(1 - vec_distance_cosine(?1, e.embedding)) >= ?"),
        "threshold should use computed similarity expression: {where_clause}"
    );
    anyhow::ensure!(params.len() == 3, "unexpected params: {params:?}");
    anyhow::ensure!(
        params.get(2) == Some(&Value::Real(0.95)),
        "unexpected threshold param: {params:?}"
    );

    Ok(())
}

#[test]
fn l2_threshold_filter_uses_l2_score_expression() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_threshold(-1.5);

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::L2,
        &[],
        5,
    )?;

    anyhow::ensure!(
        where_clause.contains("(-vec_distance_l2(?1, e.embedding)) >= ?"),
        "threshold should use L2 score expression: {where_clause}"
    );
    anyhow::ensure!(params.len() == 3, "unexpected params: {params:?}");
    anyhow::ensure!(
        params.get(2) == Some(&Value::Real(-1.5)),
        "unexpected threshold param: {params:?}"
    );

    Ok(())
}

#[test]
fn no_threshold_does_not_add_similarity_predicate() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5);

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &[],
        5,
    )?;

    anyhow::ensure!(
        where_clause == "WHERE e.embedding MATCH ? AND k = ?",
        "unexpected where clause: {where_clause}"
    );
    anyhow::ensure!(params.len() == 2, "unexpected params: {params:?}");

    Ok(())
}

#[test]
fn score_source_switches_with_the_candidate_limit() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5);
    for metric in [
        SqliteDistanceMetric::Cosine,
        SqliteDistanceMetric::L1,
        SqliteDistanceMetric::L2,
    ] {
        let query = |limit| {
            let filters = render_search_filters(&req, metric, &[])?;
            Ok::<_, FilterError>(build_search_query(Vec::new(), filters, limit))
        };
        anyhow::ensure!(
            query(SQLITE_VEC_MAX_K)?.row_score_expression == metric.knn_score_expression()
        );
        anyhow::ensure!(
            query(SQLITE_VEC_MAX_K + 1)?.row_score_expression == metric.score_expression()
        );
    }
    Ok(())
}

#[test]
fn candidate_limit_at_k_cap_still_uses_knn_path() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5);

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &[],
        SQLITE_VEC_MAX_K,
    )?;

    anyhow::ensure!(
        where_clause == "WHERE e.embedding MATCH ? AND k = ?",
        "candidate limit at the cap should keep the KNN path: {where_clause}"
    );
    // MATCH occupies ?1 and KNN scoring uses e.distance.
    anyhow::ensure!(params.first() == Some(&Value::Blob(query_blob(&[1.0, 0.0]))));
    anyhow::ensure!(params.len() == 2, "unexpected params: {params:?}");
    anyhow::ensure!(
        params.get(1) == Some(&Value::Integer(SQLITE_VEC_MAX_K as i64)),
        "k param should be the candidate limit: {params:?}"
    );

    Ok(())
}

#[test]
fn candidate_limit_above_k_cap_falls_back_to_brute_force_scan() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5);

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &[],
        SQLITE_VEC_MAX_K + 1,
    )?;

    // Above the sqlite-vec k cap the MATCH/k KNN constraints are dropped so
    // the outer ORDER BY ... LIMIT ranks every row exactly. With no other
    // predicate the vector WHERE clause must be empty, not a bare `WHERE`.
    anyhow::ensure!(
        !where_clause.contains("MATCH") && !where_clause.contains("k = ?"),
        "brute-force scan should drop the KNN constraints: {where_clause}"
    );
    anyhow::ensure!(
        where_clause.is_empty(),
        "brute-force scan without filters should emit no WHERE clause: {where_clause:?}"
    );
    // Only ?1 (the query vector) remains.
    anyhow::ensure!(params.len() == 1, "unexpected params: {params:?}");
    anyhow::ensure!(
        matches!(params.first(), Some(Value::Blob(_))),
        "remaining param should be the query vector: {params:?}"
    );

    Ok(())
}

#[test]
fn brute_force_scan_keeps_filter_params_aligned() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_threshold(0.95);

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &[],
        SQLITE_VEC_MAX_K + 1,
    )?;

    // Dropping MATCH/k renumbers the threshold's anonymous `?` to index 2,
    // so it must bind the second params element (the query vec stays ?1).
    anyhow::ensure!(
        where_clause == "WHERE ((1 - vec_distance_cosine(?1, e.embedding)) >= ?)",
        "brute-force scan should keep native filters: {where_clause}"
    );
    anyhow::ensure!(params.len() == 2, "unexpected params: {params:?}");
    anyhow::ensure!(
        matches!(params.first(), Some(Value::Blob(_))),
        "first param should be the query vector: {params:?}"
    );
    anyhow::ensure!(
        params.get(1) == Some(&Value::Real(0.95)),
        "threshold param should follow the query vector: {params:?}"
    );

    Ok(())
}

#[test]
fn default_filter_composes_under_or_as_a_tautology() -> anyhow::Result<()> {
    let filter = SqliteSearchFilter::default().or(SqliteSearchFilter::eq(
        "category",
        serde_json::json!("docs"),
    ));

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(filter);

    let filters =
        render_search_filters(&req, SqliteDistanceMetric::Cosine, &test_metadata_columns())?;
    let query = build_search_query(query_blob(&[1.0, 0.0]), filters, 5);
    anyhow::ensure!(
        query.document_filter_clause == "AND ((1 = 1) OR (d.category = ?))",
        "default() under OR should render as a tautology: {}",
        query.document_filter_clause
    );

    Ok(())
}

#[test]
fn or_filter_uses_document_filter_to_preserve_boolean_semantics() -> anyhow::Result<()> {
    let filter = SqliteSearchFilter::eq("category", serde_json::json!("docs")).or(
        SqliteSearchFilter::eq("title", serde_json::json!("archive")),
    );

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(filter);

    let filters =
        render_search_filters(&req, SqliteDistanceMetric::Cosine, &test_metadata_columns())?;
    anyhow::ensure!(
        filters.has_post_filters(),
        "OR filters should be applied after vector candidate search"
    );
    let query = build_search_query(query_blob(&[1.0, 0.0]), filters, 5);

    anyhow::ensure!(
        query.vector_where_clause == "WHERE e.embedding MATCH ? AND k = ?",
        "OR filters should not be partially pushed into sqlite-vec: {}",
        query.vector_where_clause
    );
    anyhow::ensure!(
        query.document_filter_clause == "AND ((d.category = ?) OR (d.title = ?))",
        "unexpected document filter clause: {}",
        query.document_filter_clause
    );
    anyhow::ensure!(
        query.params.get(2) == Some(&Value::Text("docs".to_string()))
            && query.params.get(3) == Some(&Value::Text("archive".to_string())),
        "unexpected OR filter params: {:?}",
        query.params
    );

    Ok(())
}

#[test]
fn indexed_filter_uses_vec0_metadata_constraint() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(
        SqliteSearchFilter::eq("category", serde_json::json!("docs")),
    );

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &test_metadata_columns(),
        5,
    )?;

    anyhow::ensure!(
        where_clause == "WHERE e.embedding MATCH ? AND k = ? AND (e.category = ?)",
        "unexpected where clause: {where_clause}"
    );
    anyhow::ensure!(params.len() == 3, "unexpected params: {params:?}");
    anyhow::ensure!(
        params.get(2) == Some(&Value::Text("docs".to_string())),
        "unexpected filter param: {params:?}"
    );

    Ok(())
}

#[test]
fn negated_eq_filter_uses_vec0_metadata_inequality() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5)
        .with_filter(SqliteSearchFilter::eq("category", serde_json::json!("docs")).not());

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &test_metadata_columns(),
        5,
    )?;

    anyhow::ensure!(
        where_clause == "WHERE e.embedding MATCH ? AND k = ? AND (e.category != ?)",
        "unexpected where clause: {where_clause}"
    );
    anyhow::ensure!(params.len() == 3, "unexpected params: {params:?}");
    anyhow::ensure!(
        params.get(2) == Some(&Value::Text("docs".to_string())),
        "unexpected filter param: {params:?}"
    );

    Ok(())
}

#[test]
fn negated_range_comparison_uses_vec0_metadata_boundary() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5)
        .with_filter(SqliteSearchFilter::gt("priority", serde_json::json!(10)).not());

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &typed_metadata_columns(),
        5,
    )?;

    anyhow::ensure!(
        where_clause == "WHERE e.embedding MATCH ? AND k = ? AND (e.priority <= ?)",
        "unexpected where clause: {where_clause}"
    );
    anyhow::ensure!(params.len() == 3, "unexpected params: {params:?}");
    anyhow::ensure!(
        params.get(2) == Some(&Value::Integer(10)),
        "unexpected filter param: {params:?}"
    );

    Ok(())
}

#[test]
fn negated_boolean_eq_filter_uses_vec0_metadata_inequality() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5)
        .with_filter(SqliteSearchFilter::eq("published", serde_json::json!(true)).not());

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &typed_metadata_columns(),
        5,
    )?;

    anyhow::ensure!(
        where_clause == "WHERE e.embedding MATCH ? AND k = ? AND (e.published != ?)",
        "unexpected where clause: {where_clause}"
    );
    anyhow::ensure!(
        params.get(2) == Some(&Value::Integer(1)),
        "unexpected boolean filter param: {params:?}"
    );

    Ok(())
}

#[test]
fn negated_between_filter_uses_document_filter() -> anyhow::Result<()> {
    let filter = SqliteSearchFilter::between("priority".to_string(), 1_i64..=10_i64).not();
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(filter);

    let filters = render_search_filters(
        &req,
        SqliteDistanceMetric::Cosine,
        &typed_metadata_columns(),
    )?;
    anyhow::ensure!(
        filters.has_post_filters(),
        "negated range filters should be applied after vector candidate search"
    );
    let query = build_search_query(query_blob(&[1.0, 0.0]), filters, 5);

    anyhow::ensure!(
        query.vector_where_clause == "WHERE e.embedding MATCH ? AND k = ?",
        "negated range filters should not be partially pushed into sqlite-vec: {}",
        query.vector_where_clause
    );
    anyhow::ensure!(
        query.document_filter_clause == "AND (NOT (d.priority between ? and ?))",
        "unexpected document filter clause: {}",
        query.document_filter_clause
    );
    anyhow::ensure!(
        query.params.get(2) == Some(&Value::Integer(1))
            && query.params.get(3) == Some(&Value::Integer(10)),
        "unexpected negated between params: {:?}",
        query.params
    );

    Ok(())
}

#[test]
fn boolean_range_filter_is_rejected() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(
        SqliteSearchFilter::gt("published", serde_json::json!(false)),
    );

    let err = filter_error(
        build_where_clause(
            &req,
            query_blob(&[1.0, 0.0]),
            SqliteDistanceMetric::Cosine,
            &typed_metadata_columns(),
            5,
        ),
        "boolean range filters",
    )?;

    anyhow::ensure!(
        err.to_string().contains("BOOLEAN"),
        "unexpected error for boolean range filter: {err}"
    );

    Ok(())
}

#[test]
fn indexed_between_filter_uses_vec0_metadata_constraints() -> anyhow::Result<()> {
    let filter = SqliteSearchFilter::between("priority".to_string(), 1_i64..=10_i64);
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(filter);

    let (where_clause, params) = build_where_clause(
        &req,
        query_blob(&[1.0, 0.0]),
        SqliteDistanceMetric::Cosine,
        &typed_metadata_columns(),
        5,
    )?;

    anyhow::ensure!(
        where_clause
            == "WHERE e.embedding MATCH ? AND k = ? AND (e.priority >= ? AND e.priority <= ?)",
        "unexpected where clause: {where_clause}"
    );
    anyhow::ensure!(params.len() == 4, "unexpected params: {params:?}");
    anyhow::ensure!(
        params.get(2) == Some(&Value::Integer(1)) && params.get(3) == Some(&Value::Integer(10)),
        "between bounds should be bound as parameters: {params:?}"
    );

    Ok(())
}

#[test]
fn mismatched_metadata_filter_value_types_are_rejected() -> anyhow::Result<()> {
    let cases = [
        (
            SqliteSearchFilter::eq("published", serde_json::json!("true")),
            "boolean filter value",
        ),
        (
            SqliteSearchFilter::gt("priority", serde_json::json!(1.5)),
            "integer filter value",
        ),
        (
            SqliteSearchFilter::eq("category", serde_json::json!({ "name": "docs" })),
            "string filter value",
        ),
        (
            SqliteSearchFilter::between("priority".to_string(), "1".to_string()..="10".to_string()),
            "integer filter value",
        ),
    ];

    for (filter, expected) in cases {
        let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(filter);

        let err = filter_error(
            build_where_clause(
                &req,
                query_blob(&[1.0, 0.0]),
                SqliteDistanceMetric::Cosine,
                &typed_metadata_columns()
                    .into_iter()
                    .chain(test_metadata_columns())
                    .collect::<Vec<_>>(),
                5,
            ),
            "mismatched metadata filter value",
        )?;

        anyhow::ensure!(
            err.to_string().contains(expected),
            "unexpected error for mismatched metadata filter value: {err}"
        );
    }

    Ok(())
}

#[test]
fn pattern_and_null_filters_use_document_filter() -> anyhow::Result<()> {
    let filter = SqliteSearchFilter::like("title".to_string(), "%O'Reilly%")
        .and(SqliteSearchFilter::glob("category".to_string(), "doc*"))
        .and(SqliteSearchFilter::is_null(
            "metadata->>'$.missing'".to_string(),
        ));
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(filter);

    let filters =
        render_search_filters(&req, SqliteDistanceMetric::Cosine, &test_metadata_columns())?;
    anyhow::ensure!(
        filters.has_post_filters(),
        "pattern and null filters should be applied after vector candidate search"
    );
    let query = build_search_query(query_blob(&[1.0, 0.0]), filters, 5);

    anyhow::ensure!(
        query.vector_where_clause == "WHERE e.embedding MATCH ? AND k = ?",
        "pattern filters should not be pushed into sqlite-vec: {}",
        query.vector_where_clause
    );
    anyhow::ensure!(
        query.document_filter_clause
            == "AND (d.title like ?) AND (d.category glob ?) AND (d.metadata->>'$.missing' is null)",
        "unexpected document filter clause: {}",
        query.document_filter_clause
    );
    anyhow::ensure!(
        query.params.get(2) == Some(&Value::Text("%O'Reilly%".to_string()))
            && query.params.get(3) == Some(&Value::Text("doc*".to_string())),
        "unexpected pattern filter params: {:?}",
        query.params
    );

    Ok(())
}

#[test]
fn nonindexed_filters_use_document_filter() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5)
        .with_filter(SqliteSearchFilter::eq("title", serde_json::json!("docs")));

    let filters =
        render_search_filters(&req, SqliteDistanceMetric::Cosine, &test_metadata_columns())?;
    anyhow::ensure!(
        filters.has_post_filters(),
        "non-indexed filters should be applied after vector candidate search"
    );
    let query = build_search_query(query_blob(&[1.0, 0.0]), filters, 5);

    anyhow::ensure!(
        query.vector_where_clause == "WHERE e.embedding MATCH ? AND k = ?",
        "unexpected vector where clause: {}",
        query.vector_where_clause
    );
    anyhow::ensure!(
        query.document_filter_clause == "AND (d.title = ?)",
        "unexpected document filter clause: {}",
        query.document_filter_clause
    );
    anyhow::ensure!(
        query.params.get(2) == Some(&Value::Text("docs".to_string())),
        "unexpected document filter param: {:?}",
        query.params
    );

    Ok(())
}

#[test]
fn json_metadata_expression_uses_document_filter() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(
        SqliteSearchFilter::eq("metadata->>'$.xxx'", serde_json::json!("vvv")),
    );

    let filters =
        render_search_filters(&req, SqliteDistanceMetric::Cosine, &test_metadata_columns())?;
    anyhow::ensure!(
        filters.has_post_filters(),
        "JSON metadata expressions should be applied after vector candidate search"
    );
    let query = build_search_query(query_blob(&[1.0, 0.0]), filters, 5);

    anyhow::ensure!(
        query.vector_where_clause == "WHERE e.embedding MATCH ? AND k = ?",
        "unexpected vector where clause: {}",
        query.vector_where_clause
    );
    anyhow::ensure!(
        query.document_filter_clause == "AND (d.metadata->>'$.xxx' = ?)",
        "unexpected document filter clause: {}",
        query.document_filter_clause
    );
    anyhow::ensure!(
        query.params.get(2) == Some(&Value::Text("vvv".to_string())),
        "unexpected JSON metadata filter param: {:?}",
        query.params
    );

    Ok(())
}

#[test]
fn json_metadata_arrow_expression_binds_rhs_as_json_text() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(
        SqliteSearchFilter::eq("metadata->'$.xxx'", serde_json::json!("vvv")),
    );

    let filters =
        render_search_filters(&req, SqliteDistanceMetric::Cosine, &test_metadata_columns())?;
    let query = build_search_query(query_blob(&[1.0, 0.0]), filters, 5);

    anyhow::ensure!(
        query.document_filter_clause == "AND (d.metadata->'$.xxx' = ?)",
        "unexpected document filter clause: {}",
        query.document_filter_clause
    );
    anyhow::ensure!(
        query.params.get(2) == Some(&Value::Text("\"vvv\"".to_string())),
        "SQLite `->` should compare against JSON text: {:?}",
        query.params
    );

    Ok(())
}

#[test]
fn chained_json_metadata_expression_uses_final_operator_for_param_mode() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(
        SqliteSearchFilter::eq("metadata->'$.nested'->>'$.xxx'", serde_json::json!("vvv")),
    );

    let filters =
        render_search_filters(&req, SqliteDistanceMetric::Cosine, &test_metadata_columns())?;
    let query = build_search_query(query_blob(&[1.0, 0.0]), filters, 5);

    anyhow::ensure!(
        query.document_filter_clause == "AND (d.metadata->'$.nested'->>'$.xxx' = ?)",
        "unexpected document filter clause: {}",
        query.document_filter_clause
    );
    anyhow::ensure!(
        query.params.get(2) == Some(&Value::Text("vvv".to_string())),
        "final `->>` should compare against SQL scalar text: {:?}",
        query.params
    );

    Ok(())
}

#[test]
fn unsupported_document_filter_expressions_are_rejected() -> anyhow::Result<()> {
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 5).with_filter(
        SqliteSearchFilter::eq("metadata) OR 1 = 1 --", serde_json::json!("vvv")),
    );

    let err = filter_error(
        render_search_filters(&req, SqliteDistanceMetric::Cosine, &test_metadata_columns()),
        "unsupported document filter expressions",
    )?;

    anyhow::ensure!(
        err.to_string()
            .contains("supported SQLite document filter expression"),
        "unexpected error for unsupported document filter expression: {err}"
    );

    Ok(())
}

#[tokio::test]
async fn live_search_orders_by_similarity_and_applies_threshold() -> anyhow::Result<()> {
    let index = live_index(
        "live_search_orders_by_similarity_and_applies_threshold",
        vec![
            row("exact", "docs", "exact match", vec![1.0, 0.0]),
            row("close", "docs", "close match", vec![0.8, 0.6]),
            row("opposite", "docs", "opposite match", vec![-1.0, 0.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 3).with_threshold(0.75);

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    let exact_score = results.first().map(|result| result.score);
    let close_score = results.get(1).map(|result| result.score);

    anyhow::ensure!(
        ids.as_slice() == ["exact", "close"],
        "unexpected ids: {ids:?}"
    );
    anyhow::ensure!(
        exact_score
            .zip(close_score)
            .is_some_and(|(exact, close)| exact > close),
        "expected exact score to be greater than close score: {results:?}"
    );
    anyhow::ensure!(
        results.iter().all(|result| result.score > 0.75),
        "threshold should remove low-scoring rows: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();

    anyhow::ensure!(
        result_ids.as_slice() == ["exact", "close"],
        "unexpected top_n_ids ids: {id_results:?}"
    );
    anyhow::ensure!(
        id_results.iter().all(|result| result.score > 0.75),
        "top_n_ids threshold should remove low-scoring rows: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn projection_keeps_ids_when_document_decoding_fails() -> anyhow::Result<()> {
    let index = live_index(
        "projection_keeps_ids_when_document_decoding_fails",
        vec![row("guide", "docs", "manual", vec![1.0, 0.0])],
        SqliteDistanceMetric::Cosine,
    )
    .await?;
    let request = VectorSearchRequest::new("needle", 1);
    let documents: Vec<VectorSearchResult<u32>> = index.search(request.clone()).await?;
    anyhow::ensure!(
        documents.is_empty(),
        "a document object cannot decode as u32"
    );
    let ids: Vec<VectorSearchIdResult> = index.search(request.clone()).await?;
    anyhow::ensure!(matches!(ids.as_slice(), [hit] if hit.id == "guide"));

    // A missing payload column exposes a full SELECT even if decoding is skipped.
    index
        .store
        .conn
        .call(|conn| {
            Ok(conn.execute_batch(&format!(
                "ALTER TABLE {} RENAME COLUMN title TO unavailable",
                TestDocument::name()
            ))?)
        })
        .await?;
    anyhow::ensure!(index.top_n::<TestDocument>(request.clone()).await.is_err());
    anyhow::ensure!(index.top_n_ids(request).await? == ids);
    Ok(())
}

/// An upsert landing between candidate sizing and the KNN query must not
/// starve an unchanged document. The tokio-rusqlite worker runs calls in
/// order, so a blocked call lets the test queue the search before the write.
#[tokio::test]
async fn live_concurrent_upsert_keeps_unchanged_documents() -> anyhow::Result<()> {
    register_sqlite_vec_extension();
    let conn = Connection::open_in_memory().await?;
    let store: SqliteVectorStore<TestDocument> = SqliteVectorStore::new(conn.clone(), 2).await?;
    store
        .add_rows(vec![
            row("A", "docs", "other", vec![1.0, 0.0]),
            row("B", "docs", "target", vec![-1.0, 0.0]),
        ])
        .await?;
    let index = store.clone().index(TestEmbeddingModel::model());
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1)
        .with_filter(SqliteSearchFilter::eq("title", serde_json::json!("target")));

    let (release, blocked) = std::sync::mpsc::channel::<()>();
    let mut barrier = Box::pin(conn.call(move |_| {
        blocked
            .recv_timeout(std::time::Duration::from_secs(10))
            .map_err(|error| tokio_rusqlite::Error::Other(Box::new(error)))
    }));
    anyhow::ensure!(futures::poll!(barrier.as_mut()).is_pending());
    let mut search = Box::pin(index.top_n_ids(req));
    anyhow::ensure!(futures::poll!(search.as_mut()).is_pending());
    let (document, mut embeddings) = row("A", "docs", "other", vec![1.0, 0.0]);
    embeddings.push(Embedding {
        document: "another close chunk".to_owned(),
        vec: vec![0.9, 0.1],
    });
    let mut write = Box::pin(store.add_rows(vec![(document, embeddings)]));
    anyhow::ensure!(futures::poll!(write.as_mut()).is_pending());
    release.send(())?;

    let (released, found, written) = futures::join!(barrier, search, write);
    released?;
    written?;
    let ids = found?
        .into_iter()
        .map(|result| result.id)
        .collect::<Vec<_>>();
    anyhow::ensure!(ids == ["B"], "upserting A hid unchanged B: {ids:?}");
    Ok(())
}

#[tokio::test]
async fn live_reinsert_same_document_id_removes_stale_vec0_candidates() -> anyhow::Result<()> {
    register_sqlite_vec_extension();

    let conn = Connection::open(
        "file:live_reinsert_same_document_id_removes_stale_vec0_candidates?mode=memory",
    )
    .await?;
    let model = TestEmbeddingModel::model();
    let vector_store: SqliteVectorStore<TestDocument> =
        SqliteVectorStore::new(conn, model.capabilities().ndims).await?;

    vector_store
        .add_rows(vec![row(
            "replace",
            "docs",
            "original near vector",
            vec![1.0, 0.0],
        )])
        .await?;
    vector_store
        .add_rows(vec![
            row("replace", "docs", "replacement far vector", vec![-1.0, 0.0]),
            row("fresh", "docs", "fresh near vector", vec![0.9, 0.1]),
        ])
        .await?;

    let index = vector_store.index(model);
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1);

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["fresh"],
        "stale replaced vectors should not consume sqlite-vec candidates: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["fresh"],
        "top_n_ids should not return or be starved by stale replaced vectors: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_reinsert_preserves_unrelated_multivector_embeddings() -> anyhow::Result<()> {
    register_sqlite_vec_extension();

    let conn = Connection::open(
        "file:live_reinsert_preserves_unrelated_multivector_embeddings?mode=memory",
    )
    .await?;
    let model = TestEmbeddingModel::model();
    let vector_store: SqliteVectorStore<TestDocument> =
        SqliteVectorStore::new(conn, model.capabilities().ndims).await?;

    let multi_document = TestDocument {
        id: "multi".to_string(),
        category: "docs".to_string(),
        title: "multi-vector document".to_string(),
    };
    vector_store
        .add_rows(vec![
            (
                multi_document.clone(),
                vec![
                    Embedding {
                        document: "far chunk".to_string(),
                        vec: vec![-1.0, 0.0],
                    },
                    Embedding {
                        document: "exact chunk".to_string(),
                        vec: vec![1.0, 0.0],
                    },
                ],
            ),
            row(
                "replace",
                "docs",
                "initial replacement vector",
                vec![0.8, 0.2],
            ),
        ])
        .await?;
    vector_store
        .add_rows(vec![row(
            "replace",
            "docs",
            "replacement far vector",
            vec![-1.0, 0.0],
        )])
        .await?;

    let index = vector_store.index(model);
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_threshold(0.9);

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["multi"],
        "reinsert should not delete another document's best embedding: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["multi"],
        "top_n_ids should preserve unrelated multivector embeddings after reinsert: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_multiple_embeddings_per_document_use_best_embedding() -> anyhow::Result<()> {
    let multi_document = TestDocument {
        id: "multi".to_string(),
        category: "docs".to_string(),
        title: "multi-vector document".to_string(),
    };
    let index = live_index(
        "live_multiple_embeddings_per_document_use_best_embedding",
        vec![
            (
                multi_document.clone(),
                vec![
                    Embedding {
                        document: "far chunk".to_string(),
                        vec: vec![-1.0, 0.0],
                    },
                    Embedding {
                        document: "exact chunk".to_string(),
                        vec: vec![1.0, 0.0],
                    },
                ],
            ),
            row("single", "docs", "single close chunk", vec![0.8, 0.6]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 2);
    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["multi", "single"],
        "top_n should return each document once using its best embedding: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["multi", "single"],
        "top_n_ids should return each document once using its best embedding: {id_results:?}"
    );

    let docs = SqliteSearchFilter::eq("category", serde_json::json!("docs"));
    let filtered = top_ids(&index, Some(docs)).await?;
    anyhow::ensure!(
        filtered.as_slice() == ["multi"],
        "the second embedding must carry its document's indexed metadata: {filtered:?}"
    );

    let threshold_req =
        VectorSearchRequest::<SqliteSearchFilter>::new("needle", 2).with_threshold(1.0);
    let threshold_results = index.top_n::<TestDocument>(threshold_req.clone()).await?;
    let threshold_ids = threshold_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        threshold_ids.as_slice() == ["multi"],
        "threshold should include scores equal to the minimum and filter lower scores: {threshold_results:?}"
    );

    let threshold_id_results = index.top_n_ids(threshold_req).await?;
    let threshold_result_ids = threshold_id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        threshold_result_ids.as_slice() == ["multi"],
        "top_n_ids threshold should include scores equal to the minimum: {threshold_id_results:?}"
    );

    Ok(())
}

/// Regression test for issue #1904: a document owning many embeddings pushes
/// the internal candidate count past sqlite-vec's hard KNN `k = 4096` cap.
/// The search must fall back to a brute-force scan and still return the
/// exact, correctly ordered results instead of erroring with
/// "k value in knn query too large".
#[tokio::test]
async fn live_multivector_search_beyond_knn_k_cap_succeeds() -> anyhow::Result<()> {
    // Enough embeddings on one document that
    // `samples + (embedding_count - document_count)` exceeds 4096, forcing
    // the brute-force path. Before the fix this value bound the KNN `k`
    // directly and sqlite-vec rejected the query.
    let filler_chunks = (0..4100)
        .map(|i| Embedding {
            document: format!("filler chunk {i}"),
            vec: vec![0.0, 1.0],
        })
        .collect::<Vec<_>>();
    let filler_document = TestDocument {
        id: "filler".to_string(),
        category: "docs".to_string(),
        title: "many-embedding document".to_string(),
    };

    let index = live_index(
        "live_multivector_search_beyond_knn_k_cap_succeeds",
        vec![
            (filler_document, filler_chunks),
            row("best", "docs", "best", vec![1.0, 0.0]),
            row("mid", "docs", "mid", vec![0.5, 0.5]),
            row("worst", "docs", "worst", vec![-1.0, 0.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 3);

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["best", "mid", "filler"],
        "brute-force scan should return the exact top-n past the knn k cap: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["best", "mid", "filler"],
        "top_n_ids should also brute-force past the knn k cap: {id_results:?}"
    );

    Ok(())
}

/// Regression test for issue #1904 (post-filter path): with more stored
/// embeddings than the sqlite-vec KNN cap, a filter on a non-indexed column
/// forces an exhaustive candidate scan. The brute-force fallback must both
/// avoid the `k` cap error and still find a match that ranks far below the
/// top 4096 by vector similarity.
#[tokio::test]
async fn live_post_filter_search_beyond_knn_k_cap_succeeds() -> anyhow::Result<()> {
    let mut rows = (0..4096)
        .map(|i| row(format!("noise-{i}"), "docs", "noise title", vec![1.0, 0.0]))
        .collect::<Vec<_>>();
    // The wanted document is the worst possible vector match, so it only
    // survives if candidate retrieval is exhaustive rather than capped at
    // the top 4096 by similarity.
    rows.push(row("wanted", "docs", "wanted title", vec![-1.0, 0.0]));

    let index = live_index(
        "live_post_filter_search_beyond_knn_k_cap_succeeds",
        rows,
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(
        SqliteSearchFilter::eq("title", serde_json::json!("wanted title")),
    );

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["wanted"],
        "exhaustive non-indexed filter past the knn k cap should still find the match: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["wanted"],
        "top_n_ids should also apply the exhaustive filter past the knn k cap: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_equal_score_results_are_ordered_by_document_id() -> anyhow::Result<()> {
    let index = live_index(
        "live_equal_score_results_are_ordered_by_document_id",
        vec![
            row("b", "docs", "second id exact match", vec![1.0, 0.0]),
            row("a", "docs", "first id exact match", vec![1.0, 0.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 2);

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["a", "b"],
        "equal-score top_n results should use document id as a stable tie-breaker: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["a", "b"],
        "equal-score top_n_ids results should use document id as a stable tie-breaker: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_common_sqlite_text_types_round_trip_in_top_n() -> anyhow::Result<()> {
    let index = live_index(
        "live_common_sqlite_text_types_round_trip_in_top_n",
        vec![common_type_row(
            "common",
            "varchar name",
            "clob notes",
            7,
            vec![1.0, 0.0],
        )],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1);
    let results = index.top_n::<CommonTypeDocument>(req).await?;

    let Some(VectorSearchResult {
        id, document: doc, ..
    }) = results.first()
    else {
        anyhow::bail!("expected common type document result");
    };
    anyhow::ensure!(id == "common", "unexpected id: {id}");
    anyhow::ensure!(
        doc.name == "varchar name",
        "VARCHAR value should round-trip: {doc:?}"
    );
    anyhow::ensure!(
        doc.notes == "clob notes",
        "CLOB value should round-trip: {doc:?}"
    );
    anyhow::ensure!(doc.rank == 7, "NUMERIC value should round-trip: {doc:?}");

    Ok(())
}

#[tokio::test]
async fn live_json_column_structured_metadata_round_trips_in_top_n() -> anyhow::Result<()> {
    let metadata = StructuredMetadata {
        user_id: 1,
        knowledge_id: 1,
        knowledge_doc_id: 361,
    };
    let index = live_index(
        "live_json_column_structured_metadata_round_trips_in_top_n",
        vec![structured_json_metadata_row(
            "structured",
            metadata.clone(),
            "metadata document",
            vec![1.0, 0.0],
        )],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1);
    let results = index
        .top_n::<StructuredJsonMetadataDocument>(req.clone())
        .await?;

    let Some(VectorSearchResult {
        id, document: doc, ..
    }) = results.first()
    else {
        anyhow::bail!("expected structured JSON metadata document result");
    };
    anyhow::ensure!(id == "structured", "unexpected id: {id}");
    anyhow::ensure!(
        doc.metadata == metadata,
        "JSON column should deserialize into structured metadata: {doc:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    anyhow::ensure!(
        id_results
            .first()
            .is_some_and(|result| result.id == "structured"),
        "top_n_ids should still return the structured metadata document id: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_text_affinity_metadata_filters_during_candidate_search() -> anyhow::Result<()> {
    let index = live_index(
        "live_text_affinity_metadata_filters_during_candidate_search",
        vec![
            common_type_row("nearest", "misc", "nearest excluded", 1, vec![1.0, 0.0]),
            common_type_row("docs", "docs", "docs match", 2, vec![0.0, 1.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1)
        .with_filter(SqliteSearchFilter::eq("name", serde_json::json!("docs")));

    let results = index.top_n::<CommonTypeDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();

    anyhow::ensure!(
        ids.as_slice() == ["docs"],
        "VARCHAR metadata filters should constrain sqlite-vec candidate search: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();

    anyhow::ensure!(
        result_ids.as_slice() == ["docs"],
        "top_n_ids should use VARCHAR metadata filters during candidate search: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_l2_metric_is_consistent() -> anyhow::Result<()> {
    let index = live_index(
        "live_l2_metric_is_consistent",
        vec![
            row("exact", "docs", "exact match", vec![1.0, 0.0]),
            row("l2-close", "docs", "l2 close match", vec![1.0, 1.0]),
            row(
                "same-direction-far",
                "docs",
                "same direction far away",
                vec![10.0, 0.0],
            ),
        ],
        SqliteDistanceMetric::L2,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 2).with_threshold(-2.0);

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    let exact_score = results
        .iter()
        .find(|result| result.id == "exact")
        .map(|result| result.score);
    let close_score = results
        .iter()
        .find(|result| result.id == "l2-close")
        .map(|result| result.score);

    anyhow::ensure!(
        ids.as_slice() == ["exact", "l2-close"],
        "L2 search should return the nearest L2 candidates: {results:?}"
    );
    anyhow::ensure!(
        exact_score
            .zip(close_score)
            .is_some_and(|(exact, close)| exact > close && close > -2.0),
        "expected L2 scores to be ordered and thresholded: {results:?}"
    );
    anyhow::ensure!(
        results.iter().all(|result| result.score > -2.0),
        "threshold should be applied to L2 scores: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();

    anyhow::ensure!(
        result_ids.as_slice() == ["exact", "l2-close"],
        "top_n_ids should use the same L2 metric: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_indexed_filter_is_applied_during_candidate_search() -> anyhow::Result<()> {
    let index = live_index(
        "live_indexed_filter_is_applied_during_candidate_search",
        vec![
            row(
                "nearest",
                "misc",
                "nearest excluded category",
                vec![1.0, 0.0],
            ),
            row("docs", "docs", "docs match", vec![0.0, 1.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(
        SqliteSearchFilter::eq("category", serde_json::json!("docs")),
    );

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();

    anyhow::ensure!(
        ids.as_slice() == ["docs"],
        "indexed filters should constrain sqlite-vec candidate search: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();

    anyhow::ensure!(
        result_ids.as_slice() == ["docs"],
        "top_n_ids should use indexed filters during candidate search: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_nonindexed_filter_is_applied_after_candidate_search() -> anyhow::Result<()> {
    let index = live_index(
        "live_nonindexed_filter_is_applied_after_candidate_search",
        vec![
            row("nearest", "docs", "nearest excluded title", vec![1.0, 0.0]),
            row("wanted", "docs", "wanted title", vec![0.0, 1.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(
        SqliteSearchFilter::eq("title", serde_json::json!("wanted title")),
    );

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["wanted"],
        "non-indexed filters should not be starved by the initial candidate limit: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["wanted"],
        "top_n_ids should apply non-indexed filters after candidate search: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_json_metadata_filter_is_applied_after_candidate_search() -> anyhow::Result<()> {
    let index = live_index(
        "live_json_metadata_filter_is_applied_after_candidate_search",
        vec![
            json_metadata_row("nearest", "docs", "skip", "nearest skipped", vec![1.0, 0.0]),
            json_metadata_row("matched", "docs", "vvv", "metadata match", vec![0.0, 1.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(
        SqliteSearchFilter::eq("metadata->>'$.xxx'", serde_json::json!("vvv")),
    );

    let results = index.top_n::<JsonMetadataDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["matched"],
        "JSON metadata filters should not be starved by the initial candidate limit: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["matched"],
        "top_n_ids should apply JSON metadata filters after candidate search: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_json_arrow_filter_compares_against_json_text() -> anyhow::Result<()> {
    let index = live_index(
        "live_json_arrow_filter_compares_against_json_text",
        vec![
            json_metadata_row("nearest", "docs", "skip", "nearest skipped", vec![1.0, 0.0]),
            json_metadata_row("matched", "docs", "vvv", "metadata match", vec![0.0, 1.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(
        SqliteSearchFilter::eq("metadata->'$.xxx'", serde_json::json!("vvv")),
    );

    let results = index.top_n::<JsonMetadataDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["matched"],
        "SQLite `->` JSON filters should compare against JSON text: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["matched"],
        "top_n_ids should apply SQLite `->` JSON filters: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_mixed_indexed_and_json_metadata_filters_are_applied() -> anyhow::Result<()> {
    let index = live_index(
        "live_mixed_indexed_and_json_metadata_filters_are_applied",
        vec![
            json_metadata_row(
                "nearest-docs",
                "docs",
                "skip",
                "nearest docs skipped by JSON metadata",
                vec![1.0, 0.0],
            ),
            json_metadata_row(
                "nearest-json",
                "misc",
                "vvv",
                "nearest JSON match skipped by category",
                vec![0.9, 0.1],
            ),
            json_metadata_row(
                "matched",
                "docs",
                "vvv",
                "matching category and JSON metadata",
                vec![0.0, 1.0],
            ),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let filter = SqliteSearchFilter::eq("category", serde_json::json!("docs")).and(
        SqliteSearchFilter::eq("metadata->>'$.xxx'", serde_json::json!("vvv")),
    );
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(filter);

    let results = index.top_n::<JsonMetadataDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["matched"],
        "indexed and JSON metadata filters should both be applied: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["matched"],
        "top_n_ids should apply both indexed and JSON metadata filters: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_negated_eq_filter_is_applied_during_candidate_search() -> anyhow::Result<()> {
    let index = live_index(
        "live_negated_eq_filter_is_applied_during_candidate_search",
        vec![
            row(
                "nearest",
                "misc",
                "nearest excluded category",
                vec![1.0, 0.0],
            ),
            row("docs", "docs", "docs match", vec![0.0, 1.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1)
        .with_filter(SqliteSearchFilter::eq("category", serde_json::json!("misc")).not());

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();

    anyhow::ensure!(
        ids.as_slice() == ["docs"],
        "negated filters should constrain sqlite-vec candidate search: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();

    anyhow::ensure!(
        result_ids.as_slice() == ["docs"],
        "top_n_ids should use negated filters during candidate search: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_top_n_reads_id_by_column_name_not_schema_position() -> anyhow::Result<()> {
    register_sqlite_vec_extension();

    let conn =
        Connection::open("file:live_top_n_reads_id_by_column_name_not_schema_position?mode=memory")
            .await?;
    let model = TestEmbeddingModel::model();
    let vector_store: SqliteVectorStore<ReorderedIdDocument> =
        SqliteVectorStore::new(conn, model.capabilities().ndims).await?;

    vector_store
        .add_rows(vec![
            reordered_id_row("winner", "winner title", "docs", vec![1.0, 0.0]),
            reordered_id_row("other", "other title", "docs", vec![0.0, 1.0]),
        ])
        .await?;

    let index = vector_store.index(model);
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1);

    let results = index.top_n::<ReorderedIdDocument>(req.clone()).await?;
    let Some(VectorSearchResult {
        id, document: doc, ..
    }) = results.first()
    else {
        anyhow::bail!("expected reordered-id result");
    };
    anyhow::ensure!(
        id == "winner",
        "top_n should return the id column, not the first schema column: {results:?}"
    );
    anyhow::ensure!(
        doc.id == "winner" && doc.title == "winner title",
        "document columns should still deserialize in schema order: {doc:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    anyhow::ensure!(
        id_results.first().map(|result| result.id.as_str()) == Some("winner"),
        "top_n_ids should agree with top_n id handling: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_internal_score_and_rank_column_names_do_not_shadow_search_columns()
-> anyhow::Result<()> {
    register_sqlite_vec_extension();

    let conn = Connection::open(
        "file:live_internal_score_and_rank_column_names_do_not_shadow_search_columns?mode=memory",
    )
    .await?;
    let model = TestEmbeddingModel::model();
    let vector_store: SqliteVectorStore<InternalAliasDocument> =
        SqliteVectorStore::new(conn, model.capabilities().ndims).await?;

    vector_store
        .add_rows(vec![
            internal_alias_row(
                "winner",
                "payload score",
                "payload rank",
                "winner title",
                vec![1.0, 0.0],
            ),
            internal_alias_row(
                "other",
                "other score",
                "other rank",
                "other title",
                vec![0.0, 1.0],
            ),
        ])
        .await?;

    let index = vector_store.index(model);
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_threshold(0.9);

    let results = index.top_n::<InternalAliasDocument>(req.clone()).await?;
    let Some(VectorSearchResult {
        score,
        id,
        document: doc,
    }) = results.first()
    else {
        anyhow::bail!("expected internal-alias document result");
    };

    anyhow::ensure!(id == "winner", "unexpected id: {results:?}");
    anyhow::ensure!(
        (*score - 1.0).abs() <= SCORE_EPSILON,
        "top_n should return computed score, not the document __rig_score column: {results:?}"
    );
    anyhow::ensure!(
        doc.rig_score == "payload score" && doc.rig_rank == "payload rank",
        "document columns with internal-looking names should still deserialize: {doc:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    anyhow::ensure!(
        id_results.first().map(|result| (
            (result.score - 1.0).abs() <= SCORE_EPSILON,
            result.id.as_str()
        )) == Some((true, "winner")),
        "top_n_ids should agree with top_n despite internal-looking document columns: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_typed_columns_round_trip_and_filter_during_candidate_search() -> anyhow::Result<()> {
    let index = live_index(
        "live_typed_columns_round_trip_and_filter_during_candidate_search",
        vec![
            typed_row(
                1,
                "misc",
                100,
                0.99,
                true,
                "nearest excluded by typed metadata",
                vec![1.0, 0.0],
            ),
            typed_row(2, "docs", 5, 0.95, true, "typed docs match", vec![0.0, 1.0]),
            typed_row(
                3,
                "docs",
                5,
                0.97,
                false,
                "unpublished docs match",
                vec![0.0, 0.9],
            ),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let filter = SqliteSearchFilter::lt("priority", serde_json::json!(10))
        .and(SqliteSearchFilter::gt("rating", serde_json::json!(0.9)))
        .and(SqliteSearchFilter::eq("published", serde_json::json!(true)));
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(filter);

    let results = index.top_n::<TypedTestDocument>(req.clone()).await?;
    anyhow::ensure!(
        results.len() == 1,
        "expected one typed document result: {results:?}"
    );

    let Some(VectorSearchResult {
        id, document: doc, ..
    }) = results.first()
    else {
        anyhow::bail!("expected one typed document result");
    };
    anyhow::ensure!(id == "2", "expected integer id to be returned as string");
    anyhow::ensure!(doc.id == 2, "typed integer id should round-trip: {doc:?}");
    anyhow::ensure!(
        doc.priority == 5,
        "typed integer field should round-trip: {doc:?}"
    );
    anyhow::ensure!(
        (doc.rating - 0.95).abs() < f64::EPSILON,
        "typed float field should round-trip: {doc:?}"
    );
    anyhow::ensure!(
        doc.published,
        "typed boolean field should round-trip: {doc:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["2"],
        "top_n_ids should use the same typed metadata filters: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_boolean_range_filter_is_rejected() -> anyhow::Result<()> {
    let index = live_index(
        "live_boolean_range_filter_is_rejected",
        vec![
            typed_row(
                1,
                "misc",
                1,
                0.5,
                false,
                "nearest unpublished doc",
                vec![1.0, 0.0],
            ),
            typed_row(2, "docs", 2, 0.7, true, "published doc", vec![0.0, 1.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 2).with_filter(
        SqliteSearchFilter::gt("published", serde_json::json!(false)),
    );

    ensure_vector_store_filter_error(
        index.top_n::<TypedTestDocument>(req.clone()).await,
        "top_n boolean range filter",
    )?;
    ensure_vector_store_filter_error(index.top_n_ids(req).await, "top_n_ids boolean range filter")?;

    Ok(())
}

#[tokio::test]
async fn live_mismatched_metadata_filter_value_type_is_rejected() -> anyhow::Result<()> {
    let index = live_index(
        "live_mismatched_metadata_filter_value_type_is_rejected",
        vec![typed_row(
            1,
            "docs",
            1,
            0.95,
            true,
            "published doc",
            vec![1.0, 0.0],
        )],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(
        SqliteSearchFilter::eq("published", serde_json::json!("true")),
    );

    ensure_vector_store_filter_error(
        index.top_n::<TypedTestDocument>(req.clone()).await,
        "top_n mismatched metadata filter value type",
    )?;
    ensure_vector_store_filter_error(
        index.top_n_ids(req).await,
        "top_n_ids mismatched metadata filter value type",
    )?;

    Ok(())
}

#[tokio::test]
async fn live_matches_exact_oracle_for_metrics_filters_and_thresholds() -> anyhow::Result<()> {
    let query = vec![1.0, 0.0];
    let rows = oracle_test_rows();
    let filter = SqliteSearchFilter::eq("category", serde_json::json!("docs"))
        .and(SqliteSearchFilter::lt("priority", serde_json::json!(10)))
        .and(SqliteSearchFilter::gt("rating", serde_json::json!(0.8)))
        .and(SqliteSearchFilter::eq("published", serde_json::json!(true)));

    for distance_metric in [
        SqliteDistanceMetric::Cosine,
        SqliteDistanceMetric::L2,
        SqliteDistanceMetric::L1,
    ] {
        let threshold = oracle_threshold(distance_metric);
        let samples = u64::try_from(rows.len())?;
        let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", samples)
            .with_threshold(threshold)
            .with_filter(filter.clone());
        let expected = exact_oracle_results(
            &rows,
            &query,
            distance_metric,
            threshold,
            rows.len(),
            |row| row.category == "docs" && row.priority < 10 && row.rating > 0.8 && row.published,
        )?;
        let test_name =
            format!("live_matches_exact_oracle_for_{distance_metric:?}").to_ascii_lowercase();
        let index = live_index(&test_name, sqlite_oracle_rows(&rows), distance_metric).await?;

        let results = index.top_n::<TypedTestDocument>(req.clone()).await?;
        let scored_ids = results
            .iter()
            .map(|result| {
                let (id, doc) = (&result.id, &result.document);
                anyhow::ensure!(
                    id == &doc.id.to_string(),
                    "top_n returned mismatched id and document: id={id}, doc={doc:?}"
                );
                Ok(VectorSearchIdResult {
                    score: result.score,
                    id: id.clone(),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        assert_scored_ids_match(&scored_ids, &expected, distance_metric, "top_n")?;

        let id_results = index.top_n_ids(req).await?;
        assert_scored_ids_match(&id_results, &expected, distance_metric, "top_n_ids")?;
    }

    Ok(())
}

#[tokio::test]
async fn live_or_filter_preserves_mixed_document_semantics() -> anyhow::Result<()> {
    let index = live_index(
        "live_or_filter_preserves_mixed_document_semantics",
        vec![
            row(
                "nearest",
                "misc",
                "nearest excluded category",
                vec![1.0, 0.0],
            ),
            row("special", "misc", "special title", vec![0.9, 0.1]),
            row("docs", "docs", "far docs match", vec![0.0, 1.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let filter = SqliteSearchFilter::eq("category", serde_json::json!("docs")).or(
        SqliteSearchFilter::eq("title", serde_json::json!("special title")),
    );

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(filter);

    let results = index.top_n::<TestDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["special"],
        "OR filters should be applied as a whole document predicate: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["special"],
        "top_n_ids should preserve OR document semantics: {id_results:?}"
    );

    Ok(())
}

#[tokio::test]
async fn live_pattern_and_null_filters_are_applied_after_candidate_search() -> anyhow::Result<()> {
    let index = live_index(
        "live_pattern_and_null_filters_are_applied_after_candidate_search",
        vec![
            json_metadata_row("nearest", "docs", "skip", "skip this", vec![1.0, 0.0]),
            json_metadata_row("matched", "docs", "vvv", "metadata match", vec![0.0, 1.0]),
        ],
        SqliteDistanceMetric::Cosine,
    )
    .await?;

    let filter = SqliteSearchFilter::is_null("metadata->>'$.missing'".to_string())
        .and(SqliteSearchFilter::like("title".to_string(), "metadata%"))
        .and(SqliteSearchFilter::glob("category".to_string(), "doc*"));

    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(filter);

    let results = index.top_n::<JsonMetadataDocument>(req.clone()).await?;
    let ids = results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        ids.as_slice() == ["matched"],
        "pattern and null filters should not be starved by the initial candidate limit: {results:?}"
    );

    let id_results = index.top_n_ids(req).await?;
    let result_ids = id_results
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        result_ids.as_slice() == ["matched"],
        "top_n_ids should apply pattern and null filters after candidate search: {id_results:?}"
    );

    Ok(())
}

fn register_sqlite_vec_extension() {
    static REGISTER_SQLITE_VEC: Once = Once::new();

    REGISTER_SQLITE_VEC.call_once(|| unsafe {
        sqlite3_auto_extension(Some(std::mem::transmute::<
            *const (),
            unsafe extern "C" fn(
                *mut sqlite3,
                *mut *mut c_char,
                *const sqlite3_api_routines,
            ) -> i32,
        >(sqlite3_vec_init as *const ())));
    });
}

async fn live_index<D: SqliteVectorStoreTable + 'static>(
    name: &str,
    rows: Vec<(D, Vec<Embedding>)>,
    distance_metric: SqliteDistanceMetric,
) -> anyhow::Result<SqliteVectorIndex<D>> {
    register_sqlite_vec_extension();

    let conn = Connection::open(format!("file:{name}?mode=memory")).await?;
    let model = TestEmbeddingModel::model();
    let vector_store =
        SqliteVectorStore::with_distance_metric(conn, model.capabilities().ndims, distance_metric)
            .await?;

    vector_store.add_rows(rows).await?;

    Ok(vector_store.index(model))
}

/// A row of `document` with one embedding of `text`.
fn embedded<D>(text: String, document: D, vec: Vec<f64>) -> (D, Vec<Embedding>) {
    (
        document,
        vec![Embedding {
            document: text,
            vec,
        }],
    )
}

fn row(
    id: impl Into<String>,
    category: impl Into<String>,
    title: impl Into<String>,
    vec: Vec<f64>,
) -> (TestDocument, Vec<Embedding>) {
    let document = TestDocument {
        id: id.into(),
        category: category.into(),
        title: title.into(),
    };

    embedded(document.title.clone(), document, vec)
}

fn common_type_row(
    id: impl Into<String>,
    name: impl Into<String>,
    notes: impl Into<String>,
    rank: i64,
    vec: Vec<f64>,
) -> (CommonTypeDocument, Vec<Embedding>) {
    let document = CommonTypeDocument {
        id: id.into(),
        name: name.into(),
        notes: notes.into(),
        rank,
    };

    embedded(document.name.clone(), document, vec)
}

fn json_metadata_row(
    id: impl Into<String>,
    category: impl Into<String>,
    xxx: impl AsRef<str>,
    title: impl Into<String>,
    vec: Vec<f64>,
) -> (JsonMetadataDocument, Vec<Embedding>) {
    let document = JsonMetadataDocument {
        id: id.into(),
        category: category.into(),
        metadata: serde_json::json!({ "xxx": xxx.as_ref() }).to_string(),
        title: title.into(),
    };

    embedded(document.title.clone(), document, vec)
}

fn structured_json_metadata_row(
    id: impl Into<String>,
    metadata: StructuredMetadata,
    title: impl Into<String>,
    vec: Vec<f64>,
) -> (StructuredJsonMetadataDocument, Vec<Embedding>) {
    let document = StructuredJsonMetadataDocument {
        id: id.into(),
        metadata,
        title: title.into(),
    };

    embedded(document.title.clone(), document, vec)
}

fn reordered_id_row(
    id: impl Into<String>,
    title: impl Into<String>,
    category: impl Into<String>,
    vec: Vec<f64>,
) -> (ReorderedIdDocument, Vec<Embedding>) {
    let document = ReorderedIdDocument {
        title: title.into(),
        id: id.into(),
        category: category.into(),
    };

    embedded(document.title.clone(), document, vec)
}

fn internal_alias_row(
    id: impl Into<String>,
    rig_score: impl Into<String>,
    rig_rank: impl Into<String>,
    title: impl Into<String>,
    vec: Vec<f64>,
) -> (InternalAliasDocument, Vec<Embedding>) {
    let document = InternalAliasDocument {
        id: id.into(),
        rig_score: rig_score.into(),
        rig_rank: rig_rank.into(),
        title: title.into(),
    };

    embedded(document.title.clone(), document, vec)
}

fn typed_row(
    id: i64,
    category: impl Into<String>,
    priority: i64,
    rating: f64,
    published: bool,
    title: impl Into<String>,
    vec: Vec<f64>,
) -> (TypedTestDocument, Vec<Embedding>) {
    let document = TypedTestDocument {
        id,
        category: category.into(),
        priority,
        rating,
        published,
        title: title.into(),
    };

    embedded(document.title.clone(), document, vec)
}

#[derive(Clone, Debug)]
struct OracleRow {
    document: TypedTestDocument,
    embedding: Vec<f64>,
}

#[derive(Debug)]
struct ExpectedScoredId {
    id: String,
    score: f64,
}

fn oracle_test_rows() -> Vec<OracleRow> {
    vec![
        oracle_row(1, "docs", 1, 0.95, true, "exact match", vec![1.0, 0.0]),
        oracle_row(2, "docs", 2, 0.90, true, "close match", vec![0.8, 0.6]),
        oracle_row(3, "docs", 3, 0.81, true, "borderline match", vec![0.5, 0.5]),
        oracle_row(
            4,
            "docs",
            4,
            0.70,
            true,
            "filtered by rating",
            vec![0.95, 0.05],
        ),
        oracle_row(
            5,
            "docs",
            15,
            0.99,
            true,
            "filtered by priority",
            vec![1.0, 0.0],
        ),
        oracle_row(
            6,
            "docs",
            5,
            0.99,
            false,
            "filtered by published",
            vec![1.0, 0.0],
        ),
        oracle_row(
            7,
            "misc",
            1,
            0.99,
            true,
            "filtered by category",
            vec![1.0, 0.0],
        ),
        oracle_row(8, "docs", 5, 0.95, true, "far match", vec![0.0, 1.0]),
    ]
}

fn oracle_row(
    id: i64,
    category: impl Into<String>,
    priority: i64,
    rating: f64,
    published: bool,
    title: impl Into<String>,
    embedding: Vec<f64>,
) -> OracleRow {
    OracleRow {
        document: TypedTestDocument {
            id,
            category: category.into(),
            priority,
            rating,
            published,
            title: title.into(),
        },
        embedding,
    }
}

fn sqlite_oracle_rows(rows: &[OracleRow]) -> Vec<(TypedTestDocument, Vec<Embedding>)> {
    rows.iter()
        .map(|row| {
            (
                row.document.clone(),
                vec![Embedding {
                    document: row.document.title.clone(),
                    vec: row.embedding.clone(),
                }],
            )
        })
        .collect()
}

fn oracle_threshold(distance_metric: SqliteDistanceMetric) -> f64 {
    match distance_metric {
        SqliteDistanceMetric::Cosine => 0.75,
        SqliteDistanceMetric::L2 => -0.8,
        SqliteDistanceMetric::L1 => -0.9,
    }
}

fn exact_oracle_results(
    rows: &[OracleRow],
    query: &[f64],
    distance_metric: SqliteDistanceMetric,
    threshold: f64,
    samples: usize,
    filter: impl Fn(&TypedTestDocument) -> bool,
) -> anyhow::Result<Vec<ExpectedScoredId>> {
    let mut expected = Vec::new();
    for row in rows {
        if !filter(&row.document) {
            continue;
        }

        let score = oracle_score(distance_metric, query, &row.embedding)?;
        if score >= threshold {
            expected.push(ExpectedScoredId {
                id: row.document.id.to_string(),
                score,
            });
        }
    }

    sort_expected_scores(&mut expected);
    expected.truncate(samples);
    Ok(expected)
}

fn sort_expected_scores(expected: &mut [ExpectedScoredId]) {
    expected.sort_by(|lhs, rhs| {
        rhs.score
            .partial_cmp(&lhs.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| lhs.id.cmp(&rhs.id))
    });
}

fn oracle_score(
    distance_metric: SqliteDistanceMetric,
    query: &[f64],
    embedding: &[f64],
) -> anyhow::Result<f64> {
    anyhow::ensure!(
        query.len() == embedding.len(),
        "query and embedding dimensions differ: query={}, embedding={}",
        query.len(),
        embedding.len()
    );

    let query = query.iter().map(|value| *value as f32).collect::<Vec<_>>();
    let embedding = embedding
        .iter()
        .map(|value| *value as f32)
        .collect::<Vec<_>>();

    let score = match distance_metric {
        SqliteDistanceMetric::Cosine => {
            let dot = query
                .iter()
                .zip(&embedding)
                .map(|(lhs, rhs)| lhs * rhs)
                .sum::<f32>();
            let query_norm = query.iter().map(|value| value * value).sum::<f32>().sqrt();
            let embedding_norm = embedding
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            anyhow::ensure!(
                query_norm > 0.0 && embedding_norm > 0.0,
                "cosine oracle requires non-zero vectors"
            );
            dot / (query_norm * embedding_norm)
        }
        SqliteDistanceMetric::L2 => -query
            .iter()
            .zip(&embedding)
            .map(|(lhs, rhs)| {
                let delta = lhs - rhs;
                delta * delta
            })
            .sum::<f32>()
            .sqrt(),
        SqliteDistanceMetric::L1 => -query
            .iter()
            .zip(&embedding)
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .sum::<f32>(),
    };

    Ok(f64::from(score))
}

fn assert_scored_ids_match(
    actual: &[VectorSearchIdResult],
    expected: &[ExpectedScoredId],
    distance_metric: SqliteDistanceMetric,
    context: &str,
) -> anyhow::Result<()> {
    let actual_ids = actual
        .iter()
        .map(|result| result.id.as_str())
        .collect::<Vec<_>>();
    let expected_ids = expected
        .iter()
        .map(|expected| expected.id.as_str())
        .collect::<Vec<_>>();
    anyhow::ensure!(
        actual_ids == expected_ids,
        "{context} ids for {distance_metric:?} did not match exact oracle: actual={actual:?}, expected={expected:?}"
    );

    for (
        VectorSearchIdResult {
            score: actual_score,
            id: actual_id,
        },
        expected,
    ) in actual.iter().zip(expected)
    {
        anyhow::ensure!(
            (actual_score - expected.score).abs() <= SCORE_EPSILON,
            "{context} score for {distance_metric:?} id `{actual_id}` did not match exact oracle: actual={actual_score}, expected={}",
            expected.score
        );
    }

    Ok(())
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct TestDocument {
    id: String,
    category: String,
    title: String,
}

impl SqliteVectorStoreTable for TestDocument {
    fn name() -> &'static str {
        "live_test_documents"
    }

    fn schema() -> Vec<Binding<Self>> {
        vec![
            Column::new("id", "TEXT PRIMARY KEY").bind(|row: &Self| row.id.clone()),
            Column::new("category", "TEXT")
                .indexed()
                .bind(|row: &Self| row.category.clone()),
            Column::new("title", "TEXT").bind(|row: &Self| row.title.clone()),
        ]
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ReorderedIdDocument {
    title: String,
    id: String,
    category: String,
}

impl SqliteVectorStoreTable for ReorderedIdDocument {
    fn name() -> &'static str {
        "live_reordered_id_test_documents"
    }

    fn schema() -> Vec<Binding<Self>> {
        vec![
            Column::new("title", "TEXT").bind(|row: &Self| row.title.clone()),
            Column::new("id", "TEXT PRIMARY KEY").bind(|row: &Self| row.id.clone()),
            Column::new("category", "TEXT")
                .indexed()
                .bind(|row: &Self| row.category.clone()),
        ]
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct InternalAliasDocument {
    id: String,
    #[serde(rename = "__rig_score")]
    rig_score: String,
    #[serde(rename = "__rig_rank")]
    rig_rank: String,
    title: String,
}

impl SqliteVectorStoreTable for InternalAliasDocument {
    fn name() -> &'static str {
        "live_internal_alias_test_documents"
    }

    fn schema() -> Vec<Binding<Self>> {
        vec![
            Column::new("id", "TEXT PRIMARY KEY").bind(|row: &Self| row.id.clone()),
            Column::new("__rig_score", "TEXT").bind(|row: &Self| row.rig_score.clone()),
            Column::new("__rig_rank", "TEXT").bind(|row: &Self| row.rig_rank.clone()),
            Column::new("title", "TEXT").bind(|row: &Self| row.title.clone()),
        ]
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CommonTypeDocument {
    id: String,
    name: String,
    notes: String,
    rank: i64,
}

impl SqliteVectorStoreTable for CommonTypeDocument {
    fn name() -> &'static str {
        "live_common_type_test_documents"
    }

    fn schema() -> Vec<Binding<Self>> {
        vec![
            Column::new("id", "TEXT PRIMARY KEY").bind(|row: &Self| row.id.clone()),
            Column::new("name", "VARCHAR(255)")
                .indexed()
                .bind(|row: &Self| row.name.clone()),
            Column::new("notes", "CLOB").bind(|row: &Self| row.notes.clone()),
            Column::new("rank", "NUMERIC").bind(|row: &Self| row.rank),
        ]
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct JsonMetadataDocument {
    id: String,
    category: String,
    metadata: String,
    title: String,
}

impl SqliteVectorStoreTable for JsonMetadataDocument {
    fn name() -> &'static str {
        "live_json_metadata_test_documents"
    }

    fn schema() -> Vec<Binding<Self>> {
        vec![
            Column::new("id", "TEXT PRIMARY KEY").bind(|row: &Self| row.id.clone()),
            Column::new("category", "TEXT")
                .indexed()
                .bind(|row: &Self| row.category.clone()),
            Column::new("metadata", "TEXT").bind(|row: &Self| row.metadata.clone()),
            Column::new("title", "TEXT").bind(|row: &Self| row.title.clone()),
        ]
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct StructuredMetadata {
    user_id: i64,
    knowledge_id: i64,
    knowledge_doc_id: i64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct StructuredJsonMetadataDocument {
    id: String,
    metadata: StructuredMetadata,
    title: String,
}

impl SqliteVectorStoreTable for StructuredJsonMetadataDocument {
    fn name() -> &'static str {
        "live_structured_json_metadata_test_documents"
    }

    fn schema() -> Vec<Binding<Self>> {
        vec![
            Column::new("id", "TEXT PRIMARY KEY").bind(|row: &Self| row.id.clone()),
            Column::new("metadata", "JSON")
                .bind(|row: &Self| serde_json::json!(&row.metadata).to_string()),
            Column::new("title", "TEXT").bind(|row: &Self| row.title.clone()),
        ]
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct TypedTestDocument {
    id: i64,
    category: String,
    priority: i64,
    rating: f64,
    published: bool,
    title: String,
}

impl SqliteVectorStoreTable for TypedTestDocument {
    fn name() -> &'static str {
        "live_typed_test_documents"
    }

    fn schema() -> Vec<Binding<Self>> {
        vec![
            Column::new("id", "INTEGER PRIMARY KEY").bind(|row: &Self| row.id),
            Column::new("category", "TEXT")
                .indexed()
                .bind(|row: &Self| row.category.clone()),
            Column::new("priority", "INTEGER")
                .indexed()
                .bind(|row: &Self| row.priority),
            Column::new("rating", "FLOAT")
                .indexed()
                .bind(|row: &Self| row.rating),
            Column::new("published", "BOOLEAN")
                .indexed()
                .bind(|row: &Self| i64::from(row.published)),
            Column::new("title", "TEXT").bind(|row: &Self| row.title.clone()),
        ]
    }
}

/// A deterministic embedding runtime: every text embeds to `[1.0, 0.0]`.
#[derive(Clone)]
struct TestEmbeddingModel;

impl TestEmbeddingModel {
    fn model() -> rig_core::Model<rig_core::driver::Local<rig_core::operation::Embedding>, Self> {
        rig_core::Model::new(
            rig_core::driver::Local::new("mock")
                .with_capabilities(rig_core::wire::Capabilities::embedding(16, 2)),
            Self,
        )
    }
}

impl rig_core::driver::Transport<rig_core::driver::Local<rig_core::operation::Embedding>>
    for TestEmbeddingModel
{
    fn send(
        &self,
        texts: Vec<String>,
        _exchange: rig_core::driver::Exchange,
    ) -> rig_core::driver::Opening<rig_core::driver::Step<rig_core::operation::Embedding>> {
        let response = rig_core::embeddings::EmbeddingResponse {
            provider: "mock".into(),
            ..rig_core::embeddings::EmbeddingResponse::new(
                texts
                    .into_iter()
                    .map(|text| Embedding {
                        document: text,
                        vec: vec![1.0, 0.0],
                    })
                    .collect(),
            )
        };
        rig_core::driver::Opening::ready(rig_core::driver::Opened::new(futures::stream::iter([
            Ok(rig_core::driver::Step::End(response)),
        ])))
    }
}

/// `TestDocument` rows stored under another schema, picked by `S`.
#[derive(Clone, Debug, Deserialize, Serialize)]
struct SchemaDocument<const S: u8>(TestDocument);

const NOCASE_CATEGORY: u8 = 0;
const UNIQUE_CATEGORY: u8 = 1;
const UNIQUE_CATEGORY_INTEGER_ID: u8 = 2;

impl<const S: u8> SqliteVectorStoreTable for SchemaDocument<S> {
    fn name() -> &'static str {
        "schema_documents"
    }

    fn schema() -> Vec<Binding<Self>> {
        let (id, category) = match S {
            NOCASE_CATEGORY => ("TEXT PRIMARY KEY", "TEXT COLLATE\"NOCASE\""),
            UNIQUE_CATEGORY => ("TEXT PRIMARY KEY", "TEXT UNIQUE"),
            _ => ("INTEGER PRIMARY KEY", "TEXT UNIQUE"),
        };
        vec![
            Column::new("id", id).bind(|row: &Self| row.0.id.clone()),
            Column::new("category", category)
                .indexed()
                .bind(|row: &Self| row.0.category.clone()),
            Column::new("title", "TEXT").bind(|row: &Self| row.0.title.clone()),
        ]
    }
}

fn schema_row<const S: u8>(
    id: &str,
    category: &str,
    vec: Vec<f64>,
) -> (SchemaDocument<S>, Vec<Embedding>) {
    let (document, embeddings) = row(id, category, id, vec);
    (SchemaDocument(document), embeddings)
}

/// Documents, embedding map rows and vectors stored for `table`.
async fn stored_counts(conn: &Connection, table: &'static str) -> anyhow::Result<[i64; 3]> {
    Ok(conn
        .call(move |conn| {
            let count = |name: String| {
                conn.query_row(&format!("SELECT COUNT(*) FROM {name}"), [], |row| {
                    row.get::<_, i64>(0)
                })
            };
            Ok([
                count(table.to_string())?,
                count(format!("{table}_embedding_map"))?,
                count(format!("{table}_embeddings"))?,
            ])
        })
        .await?)
}

async fn top_ids<T>(
    index: &SqliteVectorIndex<T>,
    filter: Option<SqliteSearchFilter>,
) -> anyhow::Result<Vec<String>>
where
    T: SqliteVectorStoreTable + 'static,
{
    let request = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1);
    let req = match filter {
        Some(filter) => request.with_filter(filter),
        None => request,
    };
    Ok(index
        .top_n_ids(req)
        .await?
        .into_iter()
        .map(|result| result.id)
        .collect())
}

#[tokio::test]
async fn live_indexed_filter_keeps_the_columns_collation() -> anyhow::Result<()> {
    register_sqlite_vec_extension();
    let conn = Connection::open("file:live_indexed_filter_keeps_the_columns_collation?mode=memory")
        .await?;
    let store = SqliteVectorStore::<SchemaDocument<NOCASE_CATEGORY>>::new(conn, 2).await?;
    store
        .add_rows(vec![
            schema_row("near", "misc", vec![1.0, 0.0]),
            schema_row("docs", "Docs", vec![0.0, 1.0]),
        ])
        .await?;

    let ids = top_ids(
        &store.index(TestEmbeddingModel::model()),
        Some(SqliteSearchFilter::eq(
            "category",
            serde_json::json!("docs"),
        )),
    )
    .await?;
    anyhow::ensure!(
        ids == ["docs"],
        "a NOCASE column filtered for `docs` must match `Docs`, got {ids:?}"
    );
    Ok(())
}

#[tokio::test]
async fn live_failed_init_leaves_the_connection_usable() -> anyhow::Result<()> {
    register_sqlite_vec_extension();
    let conn = Connection::open_in_memory().await?;
    anyhow::ensure!(
        SqliteVectorStore::<TestDocument>::new(conn.clone(), 0)
            .await
            .is_err(),
        "a zero-width vector table should be rejected"
    );
    if let Err(err) = SqliteVectorStore::<TestDocument>::new(conn, 2).await {
        anyhow::bail!("init after a failed init must work, got: {err:?}");
    }
    Ok(())
}

#[tokio::test]
async fn live_unique_replacement_removes_every_displaced_documents_vectors() -> anyhow::Result<()> {
    check_unique_replacement::<UNIQUE_CATEGORY>().await?;
    check_unique_replacement::<UNIQUE_CATEGORY_INTEGER_ID>().await
}

async fn check_unique_replacement<const S: u8>() -> anyhow::Result<()> {
    register_sqlite_vec_extension();
    let conn = Connection::open_in_memory().await?;
    let store = SqliteVectorStore::<SchemaDocument<S>>::new(conn.clone(), 2).await?;
    store
        .add_rows(vec![
            schema_row("1", "a", vec![1.0, 0.0]),
            schema_row("2", "b", vec![0.8, 0.2]),
        ])
        .await?;
    // "3" takes category "a", so REPLACE deletes "1". With integer ids, "1"
    // then comes back on its old rowid.
    store
        .add_rows(vec![schema_row("3", "a", vec![0.0, 1.0])])
        .await?;
    store
        .add_rows(vec![schema_row("1", "c", vec![-1.0, 0.0])])
        .await?;

    let counts = stored_counts(&conn, "schema_documents").await?;
    anyhow::ensure!(
        counts == [3, 3, 3],
        "schema {S}: displaced vectors left behind (documents, map, vectors): {counts:?}"
    );
    let ids = top_ids(&store.index(TestEmbeddingModel::model()), None).await?;
    anyhow::ensure!(ids == ["2"], "schema {S}: wrong top-1: {ids:?}");
    Ok(())
}

#[tokio::test]
async fn live_replacement_follows_the_unique_keys_collation() -> anyhow::Result<()> {
    register_sqlite_vec_extension();

    // A NOCASE unique index added after open: `ABC` replaces `abc`.
    let conn = Connection::open_in_memory().await?;
    let store = SqliteVectorStore::<TestDocument>::new(conn.clone(), 2).await?;
    store
        .add_rows(vec![row("abc", "docs", "old", vec![1.0, 0.0])])
        .await?;
    conn.call(|conn| {
        Ok(conn.execute_batch(
            "CREATE UNIQUE INDEX nocase_id ON live_test_documents(id COLLATE NOCASE)",
        )?)
    })
    .await?;
    store
        .add_rows(vec![row("ABC", "docs", "new", vec![0.0, 1.0])])
        .await?;
    let counts = stored_counts(&conn, "live_test_documents").await?;
    anyhow::ensure!(
        counts == [1, 1, 1],
        "NOCASE unique index: displaced vectors left behind: {counts:?}"
    );

    // A NOCASE id column under a BINARY primary key: both documents stay.
    let conn = Connection::open_in_memory().await?;
    conn.call(|conn| {
        Ok(conn.execute_batch(
            "CREATE TABLE live_test_documents (
                id TEXT COLLATE NOCASE, category TEXT, title TEXT,
                PRIMARY KEY (id COLLATE BINARY))",
        )?)
    })
    .await?;
    let store = SqliteVectorStore::<TestDocument>::new(conn.clone(), 2).await?;
    store
        .add_rows(vec![row("abc", "docs", "lower", vec![1.0, 0.0])])
        .await?;
    store
        .add_rows(vec![row("ABC", "docs", "upper", vec![0.0, 1.0])])
        .await?;
    let counts = stored_counts(&conn, "live_test_documents").await?;
    anyhow::ensure!(
        counts == [2, 2, 2],
        "BINARY primary key: a surviving document lost its vectors: {counts:?}"
    );
    Ok(())
}

#[tokio::test]
async fn generated_and_default_columns_are_read_but_not_inserted() -> anyhow::Result<()> {
    #[derive(Clone)]
    struct Article(String);

    impl SqliteVectorStoreTable for Article {
        fn name() -> &'static str {
            "articles"
        }

        fn schema() -> Vec<Binding<Self>> {
            vec![
                Column::new("kind", "TEXT DEFAULT 'note'").unbound(),
                Column::new("ID", "TEXT PRIMARY KEY").bind(|row: &Self| row.0.clone()),
                Column::new("label", "TEXT GENERATED ALWAYS AS (kind || ':' || ID)").unbound(),
                Column::new("category", "TEXT")
                    .indexed()
                    .bind(|_: &Self| String::from("docs")),
            ]
        }
    }

    let index = live_index(
        "generated_columns",
        vec![embedded("text".into(), Article("a".into()), vec![1.0, 0.0])],
        SqliteDistanceMetric::Cosine,
    )
    .await?;
    let req = VectorSearchRequest::<SqliteSearchFilter>::new("needle", 1).with_filter(
        SqliteSearchFilter::eq("category", serde_json::json!("docs")),
    );
    let results = index.top_n::<serde_json::Value>(req).await?;
    let Some(result) = results.first() else {
        anyhow::bail!("missing article")
    };
    anyhow::ensure!(result.id == "a");
    anyhow::ensure!(
        result.document
            == serde_json::json!({"ID":"a", "kind":"note", "label":"note:a", "category":"docs"})
    );
    Ok(())
}

#[tokio::test]
async fn database_supplied_ids_keep_only_surviving_vectors() -> anyhow::Result<()> {
    #[derive(Clone)]
    struct GeneratedId<const AUTO: bool>;

    impl<const AUTO: bool> SqliteVectorStoreTable for GeneratedId<AUTO> {
        fn name() -> &'static str {
            "generated_ids"
        }

        fn schema() -> Vec<Binding<Self>> {
            let ty = if AUTO {
                "INTEGER PRIMARY KEY"
            } else {
                "TEXT PRIMARY KEY DEFAULT 'same'"
            };
            vec![Column::new("id", ty).unbound()]
        }
    }

    register_sqlite_vec_extension();
    async fn insert_twice<const AUTO: bool>() -> anyhow::Result<[i64; 3]> {
        let conn = Connection::open_in_memory().await?;
        let store = SqliteVectorStore::new(conn.clone(), 2).await?;
        store
            .add_rows(vec![
                embedded("first".into(), GeneratedId::<AUTO>, vec![1.0, 0.0]),
                embedded("second".into(), GeneratedId::<AUTO>, vec![0.0, 1.0]),
            ])
            .await?;
        stored_counts(&conn, GeneratedId::<AUTO>::name()).await
    }
    anyhow::ensure!(insert_twice::<true>().await? == [2, 2, 2]);
    anyhow::ensure!(insert_twice::<false>().await? == [1, 1, 1]);
    Ok(())
}

#[tokio::test]
async fn an_unbound_index_is_refused_at_open() -> anyhow::Result<()> {
    #[derive(Clone)]
    struct UnboundIndex;
    impl SqliteVectorStoreTable for UnboundIndex {
        fn name() -> &'static str {
            "unbound_index"
        }
        fn schema() -> Vec<Binding<Self>> {
            vec![Column::new("id", "INTEGER PRIMARY KEY").indexed().unbound()]
        }
    }
    let conn = Connection::open_in_memory().await?;
    let Err(error) = SqliteVectorStore::<UnboundIndex>::new(conn, 2).await else {
        anyhow::bail!("an unbound indexed column opened");
    };
    anyhow::ensure!(
        error
            .to_string()
            .contains("indexed column `id` must be bound"),
        "{error}"
    );
    Ok(())
}

#[tokio::test]
async fn a_schema_without_an_id_is_refused_at_open() -> anyhow::Result<()> {
    #[derive(Clone)]
    struct NoId(String);

    impl SqliteVectorStoreTable for NoId {
        fn name() -> &'static str {
            "no_id"
        }

        fn schema() -> Vec<Binding<Self>> {
            vec![Column::new("title", "TEXT").bind(|row: &Self| row.0.clone())]
        }
    }

    let conn = Connection::open_in_memory().await?;
    let Err(error) = SqliteVectorStore::<NoId>::new(conn, 2).await else {
        anyhow::bail!("a table without an id opened");
    };
    anyhow::ensure!(
        error
            .to_string()
            .contains("`no_id` is missing an `id` column"),
        "{error}"
    );
    Ok(())
}

/// Reopening a table at another embedding width fails at open.
#[tokio::test]
async fn reopening_a_table_at_another_width_fails_at_open() -> anyhow::Result<()> {
    register_sqlite_vec_extension();
    let conn = Connection::open_in_memory().await?;
    SqliteVectorStore::<TestDocument>::new(conn.clone(), 3).await?;
    SqliteVectorStore::<TestDocument>::new(conn.clone(), 3).await?;
    let Err(error) = SqliteVectorStore::<TestDocument>::new(conn, 4).await else {
        anyhow::bail!("a width-3 table opened at width 4");
    };
    let error = error.to_string();
    let widths = "declares embedding width 3, but embedding width 4 was requested";
    anyhow::ensure!(error.contains(widths), "{error}");
    let unreadable = SqliteInternalError::DimensionMismatch {
        table_name: "t".to_owned(),
        requested: 4,
        configured: None,
    };
    let unreadable = unreadable.to_string();
    let expected = "declares an unreadable embedding width, but embedding width 4";
    anyhow::ensure!(unreadable.contains(expected), "{unreadable}");
    Ok(())
}

/// The width is read from the `embedding` column wherever it stands, quoted
/// or not, in any spelling of 32-bit floats, and from no other column or type.
#[test]
fn the_embedding_width_is_read_from_any_valid_vec0_declaration() {
    let read = |columns: &str| {
        let schema = format!("CREATE VIRTUAL TABLE \"my_vec0_t\" USING vec0({columns})");
        sqlite_embedding_width_from_schema(&schema)
    };
    for columns in [
        "embedding float[3] distance_metric=cosine, +title text",
        "category text partition key, embedding float[3]",
        "id integer primary key,\n  Embedding FLOAT [ 3 ]",
        "\"embedding\" float[3]",
        "`embedding` float[3]",
        "[Embedding] float[3], other_embedding float[8]",
        "other_embedding float[8], embedding float32[3]",
        "\"a,embedding float[8]\" text, embedding f32[3]",
    ] {
        assert_eq!(read(columns), Some(3), "{columns}");
    }
    for columns in [
        "other_embedding float[8]",
        "embedding float16[3]",
        "embedding int8[3]",
        "embedding bit[3]",
        "embedding float[x]",
        "embedding float",
        "embedding",
        "",
    ] {
        assert_eq!(read(columns), None, "{columns}");
    }
    assert_eq!(
        sqlite_embedding_width_from_schema("CREATE TABLE t (a)"),
        None
    );
}

/// The module may be named bare or quoted, in any case, with comments around
/// it, and a name that only looks like the module clause is passed over.
#[test]
fn the_embedding_width_is_read_after_any_spelling_of_the_vec0_module() {
    for using in [
        "t USING \"vec0\"(",
        "t USING `vec0`(",
        "t USING [vec0](",
        "t USING 'vec0'(",
        "t using \"VEC0\" (",
        "t USING/* module */vec0/* columns */(",
        "t /* a */ USING /* b */ \"vec0\" /* c */ (",
        "t -- a\nUSING -- b\n[vec0] -- c\n(",
        "t /* USING vec0(embedding float[8]) */ USING vec0(",
        "t -- USING vec0(embedding float[8])\nUSING vec0(",
        "\"t USING vec0(embedding float[8])\" USING vec0(",
        "\"using\" USING vec0(",
        "using USING vec0(",
    ] {
        let schema = format!("CREATE VIRTUAL TABLE {using}embedding float[3])");
        assert_eq!(
            sqlite_embedding_width_from_schema(&schema),
            Some(3),
            "{schema}"
        );
    }
    for using in [
        "t USING vec1(",
        "t USING \"vec0x\"(",
        "t USING vec0",
        "t USING vec0 /* (",
        "vec0(",
    ] {
        let schema = format!("CREATE VIRTUAL TABLE {using}embedding float[3])");
        assert_eq!(
            sqlite_embedding_width_from_schema(&schema),
            None,
            "{schema}"
        );
    }
}

/// A table whose module was declared quoted reopens at its own width only.
#[tokio::test]
async fn a_table_declared_with_a_quoted_module_reopens_at_its_width() -> anyhow::Result<()> {
    register_sqlite_vec_extension();
    let conn = Connection::open_in_memory().await?;
    conn.call(|conn| {
        Ok(conn.execute_batch(
            "CREATE VIRTUAL TABLE live_test_documents_embeddings USING \"vec0\"(\
                embedding float[3] distance_metric=cosine, category TEXT)",
        )?)
    })
    .await?;

    let store = SqliteVectorStore::<TestDocument>::new(conn.clone(), 3).await?;
    store
        .add_rows(vec![row("a", "docs", "fits", vec![1.0, 0.0, 0.0])])
        .await?;
    anyhow::ensure!(
        store
            .add_rows(vec![row("b", "docs", "wide", vec![1.0, 0.0, 0.0, 0.0])])
            .await
            .is_err(),
        "a width-3 table stored a width-4 embedding"
    );

    let Err(error) = SqliteVectorStore::<TestDocument>::new(conn, 4).await else {
        anyhow::bail!("a width-3 table opened at width 4");
    };
    let error = error.to_string();
    let widths = "declares embedding width 3, but embedding width 4 was requested";
    anyhow::ensure!(error.contains(widths), "{error}");
    Ok(())
}

/// A key is a column or a JSON operator chain after its optional alias.
#[test]
fn document_keys_are_qualified_after_their_optional_alias() -> anyhow::Result<()> {
    for key in ["tag", "d.tag", "d", "d.m->>'a'", "m->-1->'b c'"] {
        let bare = key.strip_prefix("d.").unwrap_or(key);
        let qualified = sqlite_qualify_document_key(key)?;
        anyhow::ensure!(qualified.expression == format!("d.{bare}"), "{qualified:?}");
    }
    let refused = ["d.d.x", "", "d.", "1a", "é", "aé", "m->", "m->-", "m->1x"];
    for key in refused {
        anyhow::ensure!(sqlite_qualify_document_key(key).is_err(), "{key}");
    }
    Ok(())
}

/// A filter takes the first word of a column's declaration; a row is read by
/// the whole of it. JSON is never read as a boolean.
#[test]
fn a_column_is_filtered_by_its_first_word_and_read_by_its_whole_type() {
    let boolean = Some(SqliteMetadataType::Boolean);
    let one = |declared| {
        let column = DecodedColumn::from_column(Column::new("c", declared));
        column.decode(0, ValueRef::Integer(1)).ok()
    };
    let (yes, number) = (Some(serde_json::json!(true)), Some(serde_json::json!(1)));
    for (declared, filtered, read) in [
        ("BOOLEAN", boolean, &yes),
        ("BOOLEAN /* INT */", boolean, &number),
        ("MY_BOOL", boolean, &yes),
        ("BLOB BOOL", None, &number),
        ("JSON BOOL", boolean, &number),
        ("DECIMAL", None, &number),
        ("VARCHAR(8)", Some(SqliteMetadataType::Text), &number),
    ] {
        let as_filter = SqliteMetadataType::from_column_type(declared);
        assert_eq!(as_filter, filtered, "{declared}");
        assert_eq!(&one(declared), read, "{declared}");
    }
}
