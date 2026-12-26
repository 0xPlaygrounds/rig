use super::{check_status, decode_rows};
use rig_core::vector_store::{VectorSearchIdResult, VectorSearchResult, VectorStoreError};

#[test]
fn application_errors_in_http_200_bodies_are_errors() {
    let empty_rows = r#"{"code": 1100, "message": "collection not found", "data": []}"#;
    let search = decode_rows::<VectorSearchIdResult>(empty_rows);
    assert!(
        matches!(&search, Err(VectorStoreError::ExternalAPIError(_, message))
            if message.contains("1100") && message.contains("collection not found")),
        "{search:?}"
    );

    let insert = check_status(r#"{"code": 65535, "message": "quota exceeded"}"#);
    assert!(
        matches!(&insert, Err(VectorStoreError::ExternalAPIError(_, message))
            if message.contains("quota exceeded")),
        "{insert:?}"
    );
}

#[test]
fn both_success_codes_decode_their_data() {
    for code in [0, 200] {
        let rows = decode_rows::<VectorSearchIdResult>(&format!(
            r#"{{"code": {code}, "data": [{{"id": 7, "distance": 0.5}}]}}"#
        ));
        let ids = rows.map(|rows| rows.into_iter().map(|row| row.id).collect::<Vec<_>>());
        assert!(
            matches!(ids.as_deref(), Ok([id]) if id == "7"),
            "{code}: {ids:?}"
        );

        let insert = check_status(&format!(
            r#"{{"code": {code}, "data": {{"insertCount": 1}}}}"#
        ));
        assert!(insert.is_ok(), "{code}: {insert:?}");
    }
}

#[test]
fn wide_integer_documents_decode_exactly() {
    let rows = decode_rows::<VectorSearchResult<u128>>(
        r#"{"code": 0, "data": [{"id": 1, "distance": 0.5, "document": 18446744073709551616}]}"#,
    );
    let documents = rows.map(|rows| rows.into_iter().map(|row| row.document).collect::<Vec<_>>());
    assert!(
        matches!(documents.as_deref(), Ok([18_446_744_073_709_551_616])),
        "{documents:?}"
    );
}

#[test]
fn absent_and_null_documents_follow_projection() {
    let absent = r#"{"code": 0, "data": [{"id": 1, "distance": 0.5}]}"#;
    assert!(decode_rows::<VectorSearchIdResult>(absent).is_ok());
    assert!(matches!(
        decode_rows::<VectorSearchResult<serde_json::Value>>(absent),
        Err(VectorStoreError::JsonError(_))
    ));

    let null_doc = r#"{"code": 0, "data": [{"id": 1, "distance": 0.5, "document": null}]}"#;
    let null_value = decode_rows::<VectorSearchResult<serde_json::Value>>(null_doc);
    assert!(
        matches!(null_value.as_deref(), Ok([row]) if row.document == serde_json::Value::Null),
        "{null_value:?}"
    );
    let null_option = decode_rows::<VectorSearchResult<Option<String>>>(null_doc);
    assert!(
        matches!(null_option.as_deref(), Ok([row]) if row.document.is_none()),
        "{null_option:?}"
    );
    assert!(matches!(
        decode_rows::<VectorSearchResult<String>>(null_doc),
        Err(VectorStoreError::JsonError(_))
    ));

    let present_object =
        r#"{"code": 0, "data": [{"id": 1, "distance": 0.5, "document": {"title": "a"}}]}"#;
    assert!(decode_rows::<VectorSearchIdResult>(present_object).is_ok());
}

#[test]
fn null_and_absent_messages_format_as_the_code_alone() {
    let success = check_status(r#"{"code": 0, "message": null}"#);
    assert!(success.is_ok(), "{success:?}");

    for body in [
        r#"{"code": 1100, "message": null}"#,
        r#"{"code": 1100}"#,
        r#"{"code": 1100, "message": ""}"#,
    ] {
        let failure = check_status(body);
        assert!(
            matches!(&failure, Err(VectorStoreError::ExternalAPIError(_, message))
                if message == "Milvus code 1100"),
            "{body}: {failure:?}"
        );
    }
}

#[test]
fn missing_data_succeeds_on_insert_and_fails_on_search() {
    for body in [r#"{"code": 0}"#, r#"{"code": 0, "data": null}"#] {
        let insert = check_status(body);
        assert!(insert.is_ok(), "{body}: {insert:?}");

        let search = decode_rows::<VectorSearchIdResult>(body);
        assert!(
            matches!(&search, Err(VectorStoreError::JsonError(_))),
            "{body}: {search:?}"
        );
    }
}

#[test]
fn dynamic_predicates_use_milvus_equality_and_grouping() {
    use rig_core::vector_store::request::{DynamicSearchFilter, Filter, SearchFilter};
    use serde_json::json;
    let condition = Filter::eq("title", json!("a\"b"))
        .or(Filter::gt("price", json!(2)).and(Filter::lt("price", json!(5))));
    let rendered = super::Filter::from_dynamic_filter(condition).map(super::Filter::into_inner);
    assert!(
        matches!(
            rendered.as_deref(),
            Ok(r#"(title == "a\"b") OR ((price > 2) AND (price < 5))"#)
        ),
        "{rendered:?}"
    );
}
