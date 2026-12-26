use super::{VectorizeClient, VectorizeError, parse_api};

#[test]
fn parse_api_unwraps_successful_envelope() {
    let body = r#"{"success": true, "result": 42, "errors": [], "messages": []}"#;
    assert!(matches!(parse_api::<u32>(body, "query"), Ok(42)));
}

#[test]
fn parse_api_surfaces_envelope_errors() {
    let body = r#"{
            "success": false,
            "result": null,
            "errors": [{"code": 7, "message": "index not found"}],
            "messages": []
        }"#;
    assert!(matches!(
        parse_api::<u32>(body, "query"),
        Err(VectorizeError::ApiError { code: 7, message }) if message == "index not found"
    ));
}

#[test]
fn parse_api_errors_on_missing_result() {
    let body = r#"{"success": true, "result": null, "errors": [], "messages": []}"#;
    assert!(matches!(
        parse_api::<u32>(body, "upsert"),
        Err(VectorizeError::ApiError { code: 0, message }) if message == "No result in successful upsert response"
    ));
}

#[test]
fn list_request_keeps_a_cursor_as_one_parameter() {
    let client = VectorizeClient::new("account", "index", "token");
    let cursor = "a&b=c+d";

    let pairs = |count, cursor| {
        client
            .list_request(count, cursor)
            .build()
            .ok()
            .map(|request| request.url().query_pairs().into_owned().collect::<Vec<_>>())
    };
    let count_pair = ("count".to_string(), "5".to_string());
    let cursor_pair = ("cursor".to_string(), cursor.to_string());
    assert_eq!(
        pairs(Some(5), Some(cursor)),
        Some(vec![count_pair.clone(), cursor_pair.clone()])
    );
    assert_eq!(pairs(Some(5), None), Some(vec![count_pair]));
    assert_eq!(pairs(None, Some(cursor)), Some(vec![cursor_pair]));
    let bare = client.list_request(None, None).build();
    assert!(bare.is_ok_and(|request| request.url().query().is_none()));
}
