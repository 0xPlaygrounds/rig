use http::StatusCode;

use super::*;
use crate::driver::Model;
use crate::providers::gemini::GeminiConfig;
use crate::test_utils::{MockHttpResponse, SequencedHttpClient};

fn bound_caches(http: SequencedHttpClient) -> Model<CachedContents, SequencedHttpClient> {
    Model::new(CachedContents::new(GeminiConfig::new("test-key")), http)
}

fn caches(
    pages: impl IntoIterator<Item = MockHttpResponse>,
) -> (
    Model<CachedContents, SequencedHttpClient>,
    SequencedHttpClient,
) {
    let http = SequencedHttpClient::new(pages);
    (bound_caches(http.clone()), http)
}

fn cached_page(names: &[&str], next_page_token: Option<&str>) -> MockHttpResponse {
    let cached_contents: Vec<_> = names
        .iter()
        .map(|name| json!({ "name": format!("cachedContents/{name}") }))
        .collect();
    MockHttpResponse::success(
        json!({ "cachedContents": cached_contents, "nextPageToken": next_page_token }).to_string(),
    )
}

#[tokio::test]
async fn a_mis_targeting_handle_never_reaches_the_socket() {
    for smuggled in ["abc?stale", "abc#frag", "abc/def", ""] {
        let (caches, http) = caches([]);
        let outcomes = [
            ("get", caches.get(smuggled).await.err()),
            ("delete", caches.delete(smuggled).await.err()),
            (
                "update_expiry",
                caches
                    .update_expiry(smuggled, CacheExpiry::ttl(Duration::from_secs(60)))
                    .await
                    .err(),
            ),
        ];
        for (label, error) in outcomes {
            let error = error.unwrap_or_else(|| panic!("{label} should refuse {smuggled:?}"));
            assert!(
                matches!(error, ProviderError::Request(_)),
                "{label} on {smuggled:?}: {error:?}"
            );
        }
        assert!(
            http.requests().is_empty(),
            "handle {smuggled:?} escaped: {:?}",
            http.requests()
        );
    }
}

#[test]
fn ttl_serializes_in_geminis_duration_form() {
    assert_eq!(
        serde_json::to_value(CacheExpiry::ttl(Duration::from_secs(600))).ok(),
        Some(json!({ "ttl": "600.000000000s" }))
    );
}

#[tokio::test]
async fn pagination_percent_encodes_the_cursor() {
    let (caches, http) = caches([
        cached_page(&["a"], Some("weird token&x=1")),
        cached_page(&["b"], None),
    ]);
    Model::new(
        caches.wire.clone().with_page_size(1),
        caches.transport.clone(),
    )
    .list()
    .await
    .expect("listing should succeed");
    let uris: Vec<_> = http.requests().into_iter().map(|r| r.uri).collect();
    assert!(
        uris.get(1)
            .is_some_and(|u| u.ends_with("pageSize=1&pageToken=weird+token%26x%3D1")),
        "the cursor must be percent-encoded: {uris:?}"
    );
}

#[tokio::test]
async fn the_bound_cache_sends_each_recorded_path() {
    const HANDLE: &str = r#"{"name":"cachedContents/leaky","model":"models/gemini-2.5-flash"}"#;
    let (caches, http) = caches([
        MockHttpResponse::success(HANDLE),
        MockHttpResponse::success(HANDLE),
        MockHttpResponse::success(HANDLE),
        MockHttpResponse::success("{}"),
    ]);
    caches
        .create(NewCachedContent::new("gemini-2.5-flash").content("corpus"))
        .await
        .expect("create");
    caches.get("leaky").await.expect("get");
    caches
        .update_expiry("leaky", CacheExpiry::ttl(Duration::from_secs(600)))
        .await
        .expect("patch");
    caches.delete("cachedContents/leaky").await.expect("delete");

    let uris: Vec<_> = http.requests().into_iter().map(|r| r.uri).collect();
    assert_eq!(
        uris,
        [
            "https://generativelanguage.googleapis.com/v1beta/cachedContents",
            "https://generativelanguage.googleapis.com/v1beta/cachedContents/leaky",
            "https://generativelanguage.googleapis.com/v1beta/cachedContents/leaky?updateMask=ttl",
            "https://generativelanguage.googleapis.com/v1beta/cachedContents/leaky",
        ]
    );
}

#[test]
fn a_serialized_wire_carries_no_key_material_and_round_trips() {
    let wire =
        CachedContents::new(GeminiConfig::new("AIzaSyNOTAREALKEY-0123456789")).with_page_size(7);
    let json = serde_json::to_string(&wire).expect("the wire serializes");
    assert!(
        !json.contains("AIzaSyNOTAREALKEY"),
        "leaked the key: {json}"
    );
    assert!(!format!("{wire:?}").contains("AIzaSyNOTAREALKEY"));
    let restored: CachedContents = serde_json::from_str(&json).expect("the wire deserializes");
    assert_eq!(restored.page_size, 7);
    assert_eq!(restored.provider.base_url, wire.provider.base_url);
}

#[tokio::test]
async fn an_empty_body_acknowledges_a_delete_but_answers_no_get() {
    let (caches, _) = caches([MockHttpResponse::success(""), MockHttpResponse::success("")]);
    caches
        .delete("cachedContents/leaky")
        .await
        .expect("empty 200 acknowledges delete");
    let error = caches
        .get("cachedContents/leaky")
        .await
        .expect_err("empty 200 carries no resource");
    assert!(matches!(error, ProviderError::Response(_)), "{error:?}");
}

#[tokio::test]
async fn a_reply_of_the_other_shape_names_the_shape_it_carried() {
    let (caches, _) = caches([
        cached_page(&["a"], None),
        MockHttpResponse::success(r#"{"name":"cachedContents/leaky"}"#),
    ]);
    let on_get = caches
        .get("leaky")
        .await
        .expect_err("listing page is not one cached content");
    assert!(
        matches!(&on_get, ProviderError::Response(m) if m.contains("listing page")),
        "{on_get:?}"
    );
    let on_list = caches
        .list()
        .await
        .expect_err("one cached content is not a listing page");
    assert!(
        matches!(&on_list, ProviderError::Response(m) if m.contains("not a listing page")),
        "{on_list:?}"
    );
}

#[test]
fn every_cache_write_sends_its_json_content_type() {
    let wire = CachedContents::new(GeminiConfig::new("test-key"));
    let content_type = |request| {
        wire.encode(request, Mode::Unary)
            .expect("the request encodes")
            .request
            .headers()
            .get(http::header::CONTENT_TYPE)
            .map(|v| v.as_bytes().to_vec())
    };
    let json_ct = Some(b"application/json".to_vec());
    let name = || "cachedContents/abc".to_owned();
    assert_eq!(
        content_type(CachedContentRequest::Create(
            NewCachedContent::new("gemini-2.5-flash").content("corpus")
        )),
        json_ct
    );
    for expiry in [
        CacheExpiry::ttl(Duration::from_secs(600)),
        CacheExpiry::ExpireTime("2030-01-01T00:00:00Z".to_owned()),
    ] {
        assert_eq!(
            content_type(CachedContentRequest::UpdateExpiry {
                name: name(),
                expiry
            }),
            json_ct
        );
    }
    assert_eq!(content_type(CachedContentRequest::Get(name())), None);
    assert_eq!(content_type(CachedContentRequest::Delete(name())), None);
}

#[test]
fn model_qualification_is_total_and_idempotent() {
    for (input, expected) in [
        ("gemini-2.5-flash", "models/gemini-2.5-flash"),
        ("models/gemini-2.5-flash", "models/gemini-2.5-flash"),
        ("", "models/"),
        ("models/", "models/"),
        ("tunedModels/x", "models/tunedModels/x"),
    ] {
        assert_eq!(
            NewCachedContent::new(input).model,
            expected,
            "input {input:?}"
        );
    }
}

#[test]
fn emptiness_is_rejected_but_either_payload_alone_suffices() {
    assert!(
        NewCachedContent::new("gemini-2.5-flash")
            .validate()
            .is_err()
    );
    assert!(
        NewCachedContent::new("gemini-2.5-flash")
            .content("corpus")
            .validate()
            .is_ok()
    );
    assert!(
        NewCachedContent::new("gemini-2.5-flash")
            .system_instruction("be brief")
            .validate()
            .is_ok()
    );
    assert!(
        NewCachedContent::new("gemini-2.5-flash")
            .display_name("x")
            .expiry(CacheExpiry::ttl(Duration::from_secs(60)))
            .validate()
            .is_err()
    );
}

#[tokio::test]
async fn a_non_success_response_is_triaged_rather_than_deserialized() {
    const GONE: &str =
        r#"{"error":{"code":404,"message":"CachedContent not found (or permission denied)."}}"#;
    let error = caches([MockHttpResponse::ErrorResponse(
        StatusCode::NOT_FOUND,
        GONE.into(),
    )])
    .0
    .get("cachedContents/abc123")
    .await
    .expect_err("a missing handle should not resolve");
    let ProviderError::CacheExpired { name, response } = &error else {
        panic!("expected CacheExpired: {error:?}");
    };
    assert_eq!(name, "cachedContents/abc123");
    assert!(
        response.body.contains("permission denied"),
        "{}",
        response.body
    );
    assert_eq!(response.status, Some(StatusCode::NOT_FOUND));
}

#[tokio::test]
async fn a_403_on_create_is_an_api_error_not_an_expiry() {
    let error = caches([MockHttpResponse::error(
        StatusCode::FORBIDDEN,
        r#"{"error":{"code":403,"message":"Generative Language API has not been used in project 1234 before or it is disabled."}}"#,
    )])
    .0
    .create(NewCachedContent::new("gemini-2.5-flash").content("corpus"))
    .await
    .expect_err("a refused create should not succeed");
    let ProviderError::ProviderResponse(response) = &error else {
        panic!("a create that never made a handle cannot be CacheExpired: {error:?}");
    };
    assert_eq!(response.status, Some(StatusCode::FORBIDDEN));
    assert!(
        response.body.contains("has not been used in project"),
        "{}",
        response.body
    );
}

#[tokio::test]
async fn a_server_error_reports_the_status_rather_than_an_expiry() {
    let error = caches([MockHttpResponse::error(
        StatusCode::INTERNAL_SERVER_ERROR,
        r#"{"error":{"code":500,"message":"Internal error encountered."}}"#,
    )])
    .0
    .get("cachedContents/abc123")
    .await
    .expect_err("a 500 should not resolve");
    let ProviderError::ProviderResponse(response) = &error else {
        panic!("a 500 is not an expiry: {error:?}");
    };
    assert_eq!(response.status, Some(StatusCode::INTERNAL_SERVER_ERROR));
    assert!(
        response.body.contains("Internal error"),
        "{}",
        response.body
    );
}
