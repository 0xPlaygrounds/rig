use crate::driver::Model;
use crate::model::ModelList;
use crate::providers::anthropic::AnthropicConfig;
use crate::test_utils::{MockHttpResponse, SequencedHttpClient};

#[tokio::test]
async fn list_follows_pages_keeps_order_and_duplicates_and_clears_cursor() {
    let http = SequencedHttpClient::new(vec![
        MockHttpResponse::success(
            r#"{"data":[{"id":"m1","display_name":"M1"},{"id":"m2","display_name":"M2"}],"has_more":true,"last_id":"m2"}"#,
        ),
        MockHttpResponse::success(
            r#"{"data":[{"id":"m2","display_name":"M2"},{"id":"m3","display_name":"M3"}],"has_more":false,"last_id":"m3"}"#,
        ),
    ]);

    let listed = Model::new(AnthropicConfig::new("test-key").models(), http.clone())
        .list()
        .await
        .expect("paged listing succeeds");

    let uris: Vec<_> = http
        .requests()
        .into_iter()
        .map(|request| request.uri)
        .collect();
    assert_eq!(uris.len(), 2);
    assert!(uris.first().is_some_and(|uri| uri.ends_with("/v1/models")));
    assert!(
        uris.get(1)
            .is_some_and(|uri| uri.ends_with("/v1/models?after_id=m2"))
    );

    let ids: Vec<_> = listed.iter().map(|model| model.id.as_str()).collect();
    assert_eq!(ids, vec!["m1", "m2", "m2", "m3"]);
    assert_eq!(listed.next, None);

    let json = serde_json::to_string(&listed).expect("aggregate serializes");
    assert!(!json.contains("\"next\""));
    let restored: ModelList = serde_json::from_str(&json).expect("aggregate deserializes");
    assert_eq!(restored.next, None);
    assert_eq!(restored.len(), 4);
}
