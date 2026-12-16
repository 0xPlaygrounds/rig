use super::{SearchResultData, SearchResultDataOnlyId, check_status, decode_rows};
use rig_core::vector_store::VectorStoreError;

#[test]
fn application_errors_in_http_200_bodies_are_errors() {
    let empty_rows = r#"{"code": 1100, "message": "collection not found", "data": []}"#;
    let search = decode_rows::<SearchResultDataOnlyId>(empty_rows);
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
        let rows = decode_rows::<SearchResultDataOnlyId>(&format!(
            r#"{{"code": {code}, "data": [{{"id": 7, "distance": 0.5}}]}}"#
        ));
        let ids = rows.map(|rows| rows.iter().map(|row| row.id).collect::<Vec<_>>());
        assert!(matches!(ids.as_deref(), Ok([7])), "{code}: {ids:?}");

        let insert = check_status(&format!(
            r#"{{"code": {code}, "data": {{"insertCount": 1}}}}"#
        ));
        assert!(insert.is_ok(), "{code}: {insert:?}");
    }
}

#[test]
fn wide_integer_documents_decode_exactly() {
    let rows = decode_rows::<SearchResultData<u128>>(
        r#"{"code": 0, "data": [{"id": 1, "distance": 0.5, "document": 18446744073709551616}]}"#,
    );
    let documents = rows.map(|rows| rows.iter().map(|row| row.document).collect::<Vec<_>>());
    assert!(
        matches!(documents.as_deref(), Ok([18_446_744_073_709_551_616])),
        "{documents:?}"
    );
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

        let search = decode_rows::<SearchResultDataOnlyId>(body);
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
