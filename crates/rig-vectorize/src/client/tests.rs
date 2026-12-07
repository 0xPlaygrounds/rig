use super::{VectorizeClient, VectorizeError, parse_api};

#[test]
fn parse_api_unwraps_successful_envelope() {
    let body = r#"{"success": true, "result": 42, "errors": [], "messages": []}"#;
    let n: u32 = parse_api(body, "query").expect("successful envelope");
    assert_eq!(n, 42);
}

#[test]
fn parse_api_surfaces_envelope_errors() {
    let body = r#"{
            "success": false,
            "result": null,
            "errors": [{"code": 7, "message": "index not found"}],
            "messages": []
        }"#;
    match parse_api::<u32>(body, "query") {
        Err(VectorizeError::ApiError { code: 7, message }) => {
            assert_eq!(message, "index not found");
        }
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[test]
fn parse_api_errors_on_missing_result() {
    let body = r#"{"success": true, "result": null, "errors": [], "messages": []}"#;
    match parse_api::<u32>(body, "upsert") {
        Err(VectorizeError::ApiError { code: 0, message }) => {
            assert_eq!(message, "No result in successful upsert response");
        }
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[test]
fn list_request_keeps_a_cursor_as_one_parameter() {
    let client = VectorizeClient::new("account", "index", "token");
    let cursor = "a&b=c+d";

    let request = client
        .list_request(Some(5), Some(cursor))
        .build()
        .expect("list request");
    let pairs: Vec<(String, String)> = request.url().query_pairs().into_owned().collect();
    assert_eq!(
        pairs,
        [
            ("count".to_string(), "5".to_string()),
            ("cursor".to_string(), cursor.to_string())
        ]
    );

    let count_only = client
        .list_request(Some(5), None)
        .build()
        .expect("count-only list");
    assert_eq!(count_only.url().query(), Some("count=5"));

    let cursor_only = client
        .list_request(None, Some(cursor))
        .build()
        .expect("cursor-only list");
    let pairs: Vec<(String, String)> = cursor_only.url().query_pairs().into_owned().collect();
    assert_eq!(pairs, [("cursor".to_string(), cursor.to_string())]);

    let bare = client.list_request(None, None).build().expect("bare list");
    assert_eq!(bare.url().query(), None);
}
