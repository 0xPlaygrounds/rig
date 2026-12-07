use super::{SearchResultDataOnlyId, decode};
use rig_core::vector_store::VectorStoreError;
use serde::de::IgnoredAny;

#[test]
fn application_errors_in_http_200_bodies_are_errors() {
    let empty_rows = r#"{"code": 1100, "message": "collection not found", "data": []}"#;
    let search = decode::<Vec<SearchResultDataOnlyId>>(empty_rows);
    assert!(
        matches!(&search, Err(VectorStoreError::ExternalAPIError(_, message))
            if message.contains("1100") && message.contains("collection not found")),
        "{search:?}"
    );

    let insert = decode::<IgnoredAny>(r#"{"code": 65535, "message": "quota exceeded"}"#);
    assert!(
        matches!(&insert, Err(VectorStoreError::ExternalAPIError(_, message))
            if message.contains("quota exceeded")),
        "{insert:?}"
    );
}

#[test]
fn successful_bodies_decode_their_data() {
    let rows = decode::<Vec<SearchResultDataOnlyId>>(
        r#"{"code": 0, "data": [{"id": 7, "distance": 0.5}]}"#,
    );
    let ids = rows.map(|rows| rows.iter().map(|row| row.id).collect::<Vec<_>>());
    assert!(matches!(ids.as_deref(), Ok([7])), "{ids:?}");

    let insert = decode::<IgnoredAny>(r#"{"code": 0, "data": {"insertCount": 1}}"#);
    assert!(insert.is_ok(), "{insert:?}");
}
