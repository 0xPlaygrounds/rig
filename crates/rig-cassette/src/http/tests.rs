use super::*;
use crate::traffic::tests::Checked as _;
#[cfg(feature = "bedrock")]
use aws_smithy_eventstream::frame::{read_message_from, write_message_to};
#[cfg(feature = "bedrock")]
use aws_smithy_types::event_stream::Message as EventStreamMessage;

/// Scrubbing must redact, never invent. An empty wire value carries
/// nothing sensitive, and minting a placeholder for it makes a recording
/// claim the provider sent a token where it sent `""` — which silently
/// changes replay semantics for code that reads the field (found via
/// Anthropic's `content_block_start.signature`, empty on the wire).
#[test]
fn scrubbing_an_empty_value_invents_nothing() {
    let mut scrubber = Scrubber::default();
    assert_eq!(scrubber.placeholder("", "signature_"), "");
    // A real value still redacts, and stays stable across occurrences.
    let first = scrubber.placeholder("sig-abc", "signature_");
    assert!(!first.is_empty());
    assert_eq!(scrubber.placeholder("sig-abc", "signature_"), first);
    // The empty value did not consume a counter slot.
    assert!(
        first.ends_with('1'),
        "the first real value should take placeholder 1, got {first}"
    );
}

/// The marker exists so a bulk re-record sweep abandons the tests whose
/// fixture was hand-built, instead of overwriting it. Replay, where those
/// fixtures are the point, must be unaffected.
#[test]
fn the_recording_marker_stops_only_a_recording_run() {
    assert!(skips_recording(CassetteMode::Record, "hand-derived"));
    assert!(!skips_recording(CassetteMode::Replay, "hand-derived"));
    // The ambient mode of the test process is replay, so a marked test runs.
    assert!(!skip_when_recording("hand-derived"));
}

fn query_pair(name: &str, value: &str) -> NameValue {
    NameValue {
        name: name.to_string(),
        value: value.to_string(),
    }
}

fn cassette_request(path: &str) -> CassetteRequest {
    CassetteRequest {
        path: path.to_string(),
        method: "POST".to_string(),
        query_param: Vec::new(),
        header: Vec::new(),
        body: None,
        body_encoding: BodyEncoding::Utf8,
        withheld: None,
    }
}

fn cassette_response() -> CassetteResponse {
    CassetteResponse {
        status: 200,
        header: Vec::new(),
        body: None,
        body_encoding: BodyEncoding::Utf8,
        withheld: None,
        link: None,
    }
}

fn replay(when: CassetteRequest) -> ReplayInteraction {
    ReplayInteraction::parse(CassetteInteraction {
        when,
        then: cassette_response(),
    })
    .expect("test interaction should parse")
}

fn incoming_request(path: &str, body: impl Into<Bytes>) -> IncomingRequest {
    IncomingRequest {
        method: Method::POST,
        uri: path.parse().expect("test URI should parse"),
        headers: axum::http::HeaderMap::new(),
        body: body.into(),
        context: std::sync::OnceLock::new(),
        normalized: Default::default(),
    }
}

fn query_matches_query(query: Option<&str>, expected: &[NameValue]) -> bool {
    let uri = query.map_or_else(|| "/items".to_owned(), |query| format!("/items?{query}"));
    super::query_matches(
        CassettePolicy::default(),
        &incoming_request(&uri, Bytes::new()),
        expected,
    )
}

#[test]
fn query_matches_exact_pairs_in_any_order() {
    let expected = [query_pair("a", "1"), query_pair("b", "2")];

    assert!(query_matches_query(Some("b=2&a=1"), &expected));
}

#[test]
fn query_matches_scrubs_sensitive_values_and_keeps_pair_multiplicity() {
    let expected = [
        query_pair("access_token", REDACTED),
        query_pair("alt", "json"),
    ];
    assert!(query_matches_query(
        Some("access_token=abc123&alt=json"),
        &expected
    ));
    assert!(query_matches_query(
        Some("access%5Ftoken=xyz789&alt=json"),
        &expected
    ));
    assert!(!query_matches_query(
        Some("access_token=abc123&alt=sse"),
        &expected
    ));
    assert!(!query_matches_query(
        Some("access_token=abc123&access_token=xyz789&alt=json"),
        &expected
    ));
    let cursor = [query_pair("page_token", "p2"), query_pair("alt", "json")];
    assert!(query_matches_query(Some("page_token=p2&alt=json"), &cursor));
    assert!(!query_matches_query(
        Some("page_token=p1&alt=json"),
        &cursor
    ));
    assert!(!query_matches_query(
        Some("page_token=p2&page_token=p2&alt=json"),
        &cursor
    ));
}

#[test]
fn query_matches_counts_duplicate_pairs() {
    let expected = [query_pair("a", "1"), query_pair("a", "1")];

    assert!(query_matches_query(Some("a=1&a=1"), &expected));
    assert!(!query_matches_query(Some("a=1"), &expected));
    assert!(!query_matches_query(Some("a=1&a=2"), &expected));
}

#[test]
fn query_matches_rejects_extra_actual_params() {
    let expected = [query_pair("a", "1")];

    assert!(!query_matches_query(Some("a=1&b=2"), &expected));
}

#[test]
fn query_matches_rejects_missing_actual_params() {
    let expected = [query_pair("a", "1"), query_pair("b", "2")];

    assert!(!query_matches_query(Some("a=1"), &expected));
}

#[test]
fn query_matches_empty_expected_only_matches_empty_actual_query() {
    assert!(query_matches_query(None, &[]));
    assert!(query_matches_query(Some(""), &[]));
    assert!(!query_matches_query(Some("a=1"), &[]));
}

fn body_matches_for_request(
    uri: &str,
    actual_headers: &axum::http::HeaderMap,
    expected_headers: &[NameValue],
    actual: &[u8],
    expected: Option<&str>,
    expected_encoding: BodyEncoding,
) -> bool {
    let mut request = incoming_request("/", Bytes::copy_from_slice(actual));
    request.headers = actual_headers.clone();
    request.context = Scrubber::for_request(uri, actual_headers).into();
    let expected = replay(CassetteRequest {
        header: expected_headers.to_vec(),
        body: expected.map(str::to_owned),
        body_encoding: expected_encoding,
        ..cassette_request("/")
    });
    recorded_body_matches(&request, &expected)
}

#[test]
fn body_matching_scrubs_object_credentials_and_numeric_echoes() {
    let expected =
        r#"{"client_secret":{"value":"[REDACTED]"},"echo":"[REDACTED]","password":"[REDACTED]"}"#;
    assert!(body_matches_for_request(
        "",
        &axum::http::HeaderMap::new(),
        &[],
        br#"{"client_secret":{"value":"abc123"},"echo":43211234,"password":43211234}"#,
        Some(expected),
        BodyEncoding::Utf8,
    ));
}

#[test]
fn bodyless_cassette_request_only_matches_empty_actual_body() {
    let headers = axum::http::HeaderMap::new();

    assert!(body_matches_for_request(
        "",
        &headers,
        &[],
        &[],
        None,
        BodyEncoding::Utf8
    ));
    assert!(!body_matches_for_request(
        "",
        &headers,
        &[],
        br#"{"unexpected":true}"#,
        None,
        BodyEncoding::Utf8
    ));
}

#[test]
fn replay_compares_json_as_data_without_reordering_arrays() {
    let request = incoming_request("/", r#"{"nested":{"a":1,"b":[1,2]}}"#);
    let matches = |body: &str| {
        let recorded = replay(CassetteRequest {
            body: Some(body.to_owned()),
            ..cassette_request("/")
        });
        recorded_body_matches(&request, &recorded)
    };
    assert!(matches(r#"{"nested":{"b":[1,2],"a":1}}"#));
    assert!(!matches(r#"{"nested":{"b":[2,1],"a":1}}"#));
    assert!(!matches(r#"{"nested":{"b":[1,2],"a":0,"a":1}}"#));
}

#[test]
fn replay_matching_is_ordered_by_default() {
    let policy = CassettePolicy::default();
    let request = incoming_request("/v1/second", Bytes::new());
    let interactions = vec![
        replay(cassette_request("/v1/first")),
        replay(cassette_request("/v1/second")),
    ];

    assert_eq!(
        matching_interaction_index(policy, &interactions, &request, None, |_| 0),
        None
    );
}

#[test]
fn replay_matching_can_be_explicitly_unordered() {
    let policy = CassettePolicy {
        replay_matching: ReplayMatching::Unordered,
        ..CassettePolicy::default()
    };
    let request = incoming_request("/v1/second", Bytes::new());
    let interactions = vec![
        replay(cassette_request("/v1/first")),
        replay(cassette_request("/v1/second")),
    ];

    assert_eq!(
        matching_interaction_index(policy, &interactions, &request, None, |_| 0),
        Some(1)
    );
}

#[test]
fn unordered_shape_matching_serves_the_closest_interaction() {
    let policy = CassettePolicy {
        replay_matching: ReplayMatching::Unordered,
        body_matching: BodyMatching::Shape,
        ..CassettePolicy::default()
    };
    let recorded = |input: &str| CassetteRequest {
        body: Some(json!({ "input": input }).to_string()),
        ..cassette_request("/v1/answer")
    };
    let interactions = vec![replay(recorded("first")), replay(recorded("second"))];
    let keys: Vec<Value> = interactions
        .iter()
        .map(|interaction| shape::shape_key(&recorded_body_view(interaction)))
        .collect();
    let request = incoming_request("/v1/answer", json!({ "input": "second" }).to_string());
    let sent = shape::shape_key(&incoming_body_view(&request).expect("body view"));
    let shapes = Some(ShapeKeys {
        recorded: &keys,
        sent: &sent,
    });
    let distance = |index: usize| {
        let recorded = recorded_body_view(&interactions[index]);
        snapshot::diff(&recorded, &incoming_body_view(&request).expect("body view")).len()
    };

    assert_eq!(
        matching_interaction_index(policy, &interactions, &request, shapes, distance),
        Some(1),
        "the interaction the request equals wins"
    );
    assert_eq!(
        matching_interaction_index(policy, &interactions, &request, shapes, |_| 3),
        Some(0),
        "on a tie the first of the same shape serves"
    );
}

#[test]
fn replay_matching_requires_bearer_provider_auth_without_recording_its_value() {
    for provider in ["openai", "doubleword"] {
        let policy =
            CassettePolicy::for_scenario(provider, CassetteSpec::new("agent/completion_smoke"));
        let interaction = replay(cassette_request("/v1/responses"));
        let interactions = vec![interaction];
        let request_without_auth = incoming_request("/v1/responses", Bytes::new());
        let mut request_with_auth = incoming_request("/v1/responses", Bytes::new());
        request_with_auth.headers.insert(
            axum::http::header::AUTHORIZATION,
            HeaderValue::from_static("Bearer [REDACTED]"),
        );

        assert_eq!(
            matching_interaction_index(policy, &interactions, &request_without_auth, None, |_| 0),
            None,
            "{provider} replay should require bearer authentication"
        );
        assert_eq!(
            missing_required_headers(policy, &request_without_auth.headers),
            vec!["authorization"]
        );
        assert_eq!(
            matching_interaction_index(policy, &interactions, &request_with_auth, None, |_| 0),
            Some(0)
        );
    }
}

#[test]
fn gemini_interactions_policy_requires_api_key_header() {
    let policy =
        CassettePolicy::for_scenario("gemini", CassetteSpec::new("interactions_api/tool_result"));
    let mut request = incoming_request("/v1beta/models", Bytes::new());

    assert_eq!(
        missing_required_headers(policy, &request.headers),
        vec!["x-goog-api-key"]
    );

    request
        .headers
        .insert("x-goog-api-key", HeaderValue::from_static("[REDACTED]"));

    assert!(missing_required_headers(policy, &request.headers).is_empty());
}

/// A streamed reply through a direct session's client is kept whole, so a
/// streaming request recorded without the proxy replays.
#[tokio::test]
async fn direct_recording_keeps_a_streamed_reply() {
    use futures::StreamExt;

    let interactions = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ledger_dir = assert_fs::TempDir::new().expect("ledger directory");
    let recorder = DirectRecorder {
        interactions: interactions.clone(),
        ledger: Arc::new(ledger::LedgerTarget {
            path: ledger_dir.path().join("ledger.jsonl"),
            provider: "openai".to_owned(),
            scenario: "streaming/direct".to_owned(),
            origin: "https://api.example.com".to_owned(),
        }),
        refusals: Arc::default(),
        scrubber: Arc::default(),
        in_flight: Arc::default(),
        started: Arc::default(),
        marks: Arc::default(),
    };
    let sse = "data: {\"text\":\"hi\"}\n\ndata: [DONE]\n\n";
    let provider = rig_core::test_utils::MockStreamingClient {
        sse_bytes: Bytes::from_static(sse.as_bytes()),
    };
    let http = traffic::recorded(
        DynHttpClient::new(provider),
        traffic::Sink::Cassette(recorder),
    );
    let request = rig_core::http_client::Request::post("https://api.example.com/v1/chat")
        .header("authorization", "Bearer plain-key-0f9e8d7c")
        .body(Bytes::from_static(br#"{"stream":true}"#))
        .expect("a request");

    let response = http.streamed(request).await.expect("a reply");
    let _: Vec<_> = response.into_body().collect().await;

    let interactions: Vec<_> = interactions
        .lock()
        .unwrap()
        .iter()
        .map(|(_, interaction)| interaction.clone())
        .collect();
    let interaction = interactions.first().expect("the exchange is recorded");
    assert_eq!(interaction.when.path, "/v1/chat");
    assert_eq!(interaction.then.body.as_deref(), Some(sse));
}

#[tokio::test]
async fn direct_recorder_omits_sigv4_headers() {
    let interactions = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ledger_dir = assert_fs::TempDir::new().expect("ledger directory");
    let recorder = DirectRecorder {
        interactions: interactions.clone(),
        ledger: Arc::new(ledger::LedgerTarget {
            path: ledger_dir.path().join("ledger.jsonl"),
            provider: "bedrock".to_owned(),
            scenario: "agent/completion_smoke".to_owned(),
            origin: "https://bedrock-runtime.us-east-1.amazonaws.com".to_owned(),
        }),
        refusals: Arc::default(),
        scrubber: Arc::default(),
        in_flight: Arc::default(),
        started: Arc::default(),
        marks: Arc::default(),
    };

    recorder.record_http_interaction(
        DirectHttpRequest {
            method: "POST",
            uri: "https://bedrock-runtime.us-east-1.amazonaws.com/model/example/invoke",
            headers: [
                ("authorization", "AWS4-HMAC-SHA256 Credential=AKIAEXAMPLE"),
                ("x-amz-date", "20260709T000000Z"),
                ("x-amz-security-token", "session-token"),
                ("content-type", "application/json"),
            ],
            body: br#"{"ok":true}"#,
        },
        DirectHttpResponse {
            status: 200,
            headers: [
                ("content-type", "application/json"),
                ("x-amzn-requestid", "request-id"),
            ],
            body: br#"{"ok":true}"#,
        },
    );

    let interactions: Vec<_> = interactions
        .lock()
        .unwrap()
        .iter()
        .map(|(_, interaction)| interaction.clone())
        .collect();
    let interaction = interactions
        .first()
        .expect("interaction should be recorded");
    assert_eq!(interaction.when.header.len(), 1);
    assert_eq!(interaction.when.header[0].name, "content-type");

    // The response keeps `x-amzn-requestid` verbatim (the SDK reads the AWS
    // request id off that header and nowhere else) and still drops
    // everything outside the allowlist.
    let response_headers = interaction
        .then
        .header
        .iter()
        .map(|header| (header.name.as_str(), header.value.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(
        response_headers,
        vec![
            ("content-type", "application/json"),
            ("x-amzn-requestid", "request-id"),
        ]
    );
}

#[test]
fn replay_miss_diagnostics_scrub_actual_request_details() {
    let policy = CassettePolicy::default();
    let request = incoming_request(
        "/v1/miss?key=AIzaSyExampleSecretToken123456&api_key=raw-api-key",
        r#"{"url":"https://example.test/file?api_key=body-secret&access_token=body-token","id":"resp_12345678"}"#,
    );
    let interactions = vec![replay(cassette_request("/v1/other"))];

    let message = replay_miss_message(policy, &request, &interactions, None, None);

    assert!(!message.contains("AIzaSyExampleSecretToken123456"));
    assert!(!message.contains("raw-api-key"));
    assert!(!message.contains("body-secret"));
    assert!(!message.contains("body-token"));
    assert!(message.contains(REDACTED));
    // A response id is not a secret; the diagnostic names it as sent.
    assert!(message.contains("resp_12345678"));
}

#[test]
fn replay_miss_diagnostics_report_missing_required_headers_without_values() {
    let policy =
        CassettePolicy::for_scenario("anthropic", CassetteSpec::new("agent/completion_smoke"));
    let request = incoming_request("/v1/messages", Bytes::new());
    let interactions = vec![replay(cassette_request("/v1/messages"))];

    let message = replay_miss_message(policy, &request, &interactions, None, None);

    assert!(message.contains("x-api-key"));
    assert!(message.contains("missing_required_headers"));
    assert!(!message.contains("Bearer"));
    assert!(!message.contains("secret"));
}

#[test]
fn replay_finish_fails_when_replay_misses_were_recorded() {
    let misses = vec![
        r#"{"actual_path":"/v1/miss","message":"Request did not match any route or mock"}"#
            .to_string(),
    ];

    let result = std::panic::catch_unwind(|| {
        assert_replay_finished(Path::new("fixture.yaml"), &[], &misses);
    });

    assert!(result.is_err());
    let message = replay_mismatch(Path::new("fixture.yaml"), &[], &misses)
        .expect("recorded replay miss should produce a failure message")
        .to_string();
    assert!(message.contains("unexpected replay request"));
    assert!(message.contains("/v1/miss"));
}

#[tokio::test]
async fn replay_request_records_unexpected_misses() {
    let state = Arc::new(Mutex::new(ReplayState {
        cassette_path: PathBuf::from("fixture.yaml"),
        interactions: vec![replay(cassette_request("/v1/expected"))],
        misses: Vec::new(),
        policy: CassettePolicy::default(),
        snapshots: None,
        shapes: None,
        contextual_shapes: None,
    }));

    let response = replay_request(
        State(state.clone()),
        Method::POST,
        "/v1/unexpected".parse().expect("test URI should parse"),
        axum::http::HeaderMap::new(),
        Bytes::new(),
    )
    .await;

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let state = state.lock().await;
    assert_eq!(state.misses.len(), 1);
    assert!(state.misses[0].contains("/v1/unexpected"));
}

#[test]
fn sse_body_chunks_reconstruct_original_body() {
    let body = "data: {\"text\":\"hello\"}\n\ndata: {\"text\":\"snowman ☃\"}\n\n";
    let chunks: Vec<_> = sse_body_chunks(body.into()).collect();
    let reconstructed = chunks
        .iter()
        .map(|chunk| std::str::from_utf8(chunk).expect("chunk should be UTF-8"))
        .collect::<String>();

    assert_eq!(reconstructed, body);
}

#[test]
fn sse_response_body_uses_multiple_fragmented_chunks() {
    let chunks: Vec<_> = sse_body_chunks("data: one\n\ndata: two\n\n".into()).collect();

    assert!(
        chunks.len() > 2,
        "SSE replay should fragment events, got {chunks:?}"
    );
}

#[test]
fn sse_response_body_can_split_inside_event() {
    let body = "data: one\n\ndata: two\n\n";
    let chunks: Vec<_> = sse_body_chunks(body.into()).collect();
    let first_event_end = body
        .find("\n\n")
        .map(|index| index + "\n\n".len())
        .expect("fixture should contain an event separator");

    let mut boundary = 0;
    let has_inside_event_boundary = chunks.iter().any(|chunk| {
        boundary += chunk.len();
        boundary > 0 && boundary < first_event_end
    });

    assert!(
        has_inside_event_boundary,
        "SSE replay should split inside an event, got {chunks:?}"
    );
}

/// Loading refuses every interaction the server could not serve, so serving
/// a loaded one has nothing left to fail on.
#[test]
fn parsing_refuses_an_interaction_the_server_could_not_serve() {
    let header = |name: &str, value: &str| {
        let mut then = cassette_response();
        then.header.push(query_pair(name, value));
        then
    };
    let base64 = |mut then: CassetteResponse| {
        then.body = Some("not base64!".to_owned());
        then.body_encoding = BodyEncoding::Base64;
        then
    };
    let mut request = cassette_request("/v1");
    request.body = Some("not base64!".to_owned());
    request.body_encoding = BodyEncoding::Base64;
    let cases = [
        (
            cassette_request("/v1"),
            header("bad header", "ok"),
            "header name",
        ),
        (
            cassette_request("/v1"),
            header("x-ok", "bad\nvalue"),
            "value for",
        ),
        (
            cassette_request("/v1"),
            CassetteResponse {
                status: 1000,
                ..cassette_response()
            },
            "response status",
        ),
        (
            cassette_request("/v1"),
            base64(cassette_response()),
            "response body",
        ),
        (request, cassette_response(), "request body"),
    ];
    for (when, then, reason) in cases {
        match ReplayInteraction::parse(CassetteInteraction { when, then }) {
            Err(error) => assert!(error.to_string().contains(reason), "{error}"),
            Ok(_) => panic!("an interaction with a bad {reason} parsed"),
        }
    }
}

async fn served_body(then: CassetteResponse) -> Bytes {
    let interaction = ReplayInteraction::parse(CassetteInteraction {
        when: cassette_request("/v1"),
        then,
    })
    .expect("interaction should parse");
    axum::body::to_bytes(
        interaction
            .reply
            .expect("unplayed reply")
            .response()
            .into_body(),
        usize::MAX,
    )
    .await
    .expect("cassette body should collect")
}

#[tokio::test]
async fn cassette_response_preserves_non_sse_body() {
    let response = CassetteResponse {
        status: 200,
        header: vec![NameValue {
            name: "content-type".to_string(),
            value: "application/json".to_string(),
        }],
        body: Some(r#"{"ok":true}"#.to_string()),
        body_encoding: BodyEncoding::Utf8,
        withheld: None,
        link: None,
    };

    assert_eq!(
        served_body(response).await,
        Bytes::from_static(br#"{"ok":true}"#)
    );
}

#[tokio::test]
async fn cassette_response_decodes_base64_body() {
    let response = CassetteResponse {
        status: 200,
        header: vec![NameValue {
            name: "content-type".to_string(),
            value: "application/vnd.amazon.eventstream".to_string(),
        }],
        body: Some(BASE64_STANDARD.encode([0, 159, 146, 150])),
        body_encoding: BodyEncoding::Base64,
        withheld: None,
        link: None,
    };

    assert_eq!(
        served_body(response).await,
        Bytes::from_static(&[0, 159, 146, 150])
    );
}

#[test]
fn recorded_body_base64_encodes_non_utf8_bytes() {
    let (body, encoding) = recorded_body(&[0, 159, 146, 150]);

    assert_eq!(encoding, BodyEncoding::Base64);
    assert_eq!(body.as_deref(), Some("AJ+Slg=="));
}

#[test]
#[cfg(feature = "bedrock")]
fn scrubber_reframes_binary_event_stream_payloads() {
    let generated_id = "tooluse_123456789";
    let message = EventStreamMessage::new(format!(
        r#"{{"contentBlockStart":{{"start":{{"toolUse":{{"toolUseId":"{generated_id}"}}}}}}}}"#
    ));
    let mut event_stream = Vec::new();
    write_message_to(&message, &mut event_stream).expect("event stream should encode");
    let cassette = format!(
        "when:\n  path: /model/test/converse-stream\n  method: POST\nthen:\n  status: 200\n  body: {}\n  body_encoding: base64\n",
        BASE64_STANDARD.encode(event_stream)
    );

    let scrubbed = scrub_cassette_contents(&cassette);
    assert!(
        cassette_safety_failures(Path::new("fixture.yaml"), &scrubbed).is_empty(),
        "scrubbed event stream should pass cassette safety"
    );

    let interaction = parse_cassette_interactions(Path::new("fixture.yaml"), &scrubbed)
        .into_iter()
        .next()
        .expect("cassette interaction");
    let encoded = interaction.then.body.expect("response body");
    let mut reframed = Bytes::from(
        BASE64_STANDARD
            .decode(encoded)
            .expect("base64 body should decode"),
    );
    let message = read_message_from(&mut reframed).expect("event stream should remain valid");
    let payload = std::str::from_utf8(message.payload()).expect("JSON payload should be UTF-8");
    assert!(
        payload.contains(generated_id),
        "the id is recorded verbatim"
    );
}

/// Scrubbing a recording with nothing to hide changes nothing, also where
/// its base64 does not decode.
#[test]
fn a_base64_body_with_nothing_to_scrub_is_unchanged() {
    for body in ["AJ+Slg==", "", "not base64!"] {
        let mut then = cassette_response();
        then.body = Some(body.to_owned());
        then.body_encoding = BodyEncoding::Base64;
        let mut interaction = CassetteInteraction {
            when: cassette_request("/v1"),
            then,
        };
        let changed =
            Scrubber::default().scrub_interactions(std::slice::from_mut(&mut interaction));
        assert!(!changed, "{body}");
        assert_eq!(interaction.then.body.as_deref(), Some(body));
        assert_eq!(interaction.then.body_encoding, BodyEncoding::Base64);
    }
}

#[test]
fn body_matching_compares_base64_bytes() {
    let headers = axum::http::HeaderMap::new();
    let expected = BASE64_STANDARD.encode([0, 159, 146, 150]);

    assert!(body_matches_for_request(
        "",
        &headers,
        &[],
        &[0, 159, 146, 150],
        Some(&expected),
        BodyEncoding::Base64
    ));
}

#[test]
fn safety_detects_aws_keys_in_base64_bodies_without_echoing_value() {
    let leaked = "AKIA1234567890ABCDEF";
    let cassette = format!(
        "when:\n  path: /model/test/converse-stream\n  method: POST\nthen:\n  status: 200\n  body: {}\n  body_encoding: base64\n",
        BASE64_STANDARD.encode(format!(r#"{{"leaked":"{leaked}"}}"#))
    );

    let failures = cassette_safety_failures(Path::new("fixture.yaml"), &cassette);

    assert!(
        failures
            .iter()
            .any(|failure| failure.contains("AWS access key-shaped token(s)"))
    );
    assert!(failures.iter().all(|failure| !failure.contains(leaked)));
}

/// The safety check names each key-shaped token a cassette that skipped
/// the scrubber holds, by kind, and never echoes it.
#[test]
fn safety_detects_unscrubbed_keys_without_echoing_value() {
    for (key, kind) in [
        (
            "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890",
            "OpenAI API key",
        ),
        (
            "sk-ant-api03-abcdefghijklmnopqrstuvwxyz1234567890",
            "Anthropic API key",
        ),
        ("AIzaSyExampleSecretToken1234567890", "Google API key"),
    ] {
        let cassette = format!(
            "when:\n  path: /v1/messages\n  method: POST\nthen:\n  status: 200\n  body: '{{\"leaked\":\"{key}\"}}'\n"
        );

        let failures = cassette_safety_failures(Path::new("fixture.yaml"), &cassette);

        let shaped = failures
            .iter()
            .filter(|failure| failure.contains("-shaped token(s)"))
            .collect::<Vec<_>>();
        assert_eq!(shaped.len(), 1, "{failures:?}");
        assert!(
            shaped
                .iter()
                .all(|failure| failure.contains(&format!("{kind}-shaped"))),
            "{failures:?}"
        );
        assert!(failures.iter().all(|failure| !failure.contains(key)));
    }
}

/// Key-shaped tokens and multiline private keys are scrubbed from request
/// queries, headers and bodies, and response headers and bodies, in plain
/// text or JSON. The result passes the safety check.
#[test]
fn recording_scrubs_known_secret_shapes() {
    let keys = [
        "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEabc\n-----END RSA PRIVATE KEY-----",
    ];
    let mut scrubber = Scrubber::default();
    for key in keys {
        let mut request = cassette_request("/v1/messages");
        request.query_param.push(query_pair("q", key));
        request.header.push(query_pair("anthropic-beta", key));
        request.body = Some(serde_json::json!({ "input": key }).to_string());
        let mut response = cassette_response();
        response.header.push(query_pair("x-request-id", key));
        response.body = Some(format!("error: {key} is invalid"));
        let mut interaction = CassetteInteraction {
            when: request,
            then: response,
        };

        scrubber.scrub_interactions(std::slice::from_mut(&mut interaction));

        let recorded = serialize_cassette_interactions(&[interaction]);
        assert!(!redact::has_secret(&recorded), "{recorded}");
        assert_eq!(recorded.matches(REDACTED).count(), 5, "{recorded}");
        assert!(
            cassette_safety_failures(Path::new("fixture.yaml"), &recorded).is_empty(),
            "{recorded}"
        );
    }
}

/// Provider ids are recorded verbatim: a file id, a message id and the
/// repeated file id in a later path and query all survive, and scrubbing
/// the result again changes nothing.
#[test]
fn scrubber_records_provider_ids_verbatim() {
    let cassette = r#"when:
  path: /v1/files
  method: POST
then:
  status: 200
  body: '{"id":"file_011Cb1W1wnAxQP1a6AuVcPx5","type":"file","created_at":"2026-05-14T00:18:05Z"}'
---
when:
  path: /v1/messages
  method: POST
  body: '{"source":{"type":"file","file_id":"file_011Cb1W1wnAxQP1a6AuVcPx5"}}'
then:
  status: 200
  body: '{"id":"msg_01D9wgWnWe16jLatSL7ce5Gm","content":[{"type":"text","text":"rig-file-id-page-two-verifier-8c27"}],"data":[{"type":"model","id":"gpt-5.2"},{"type":"model","id":"claude-sonnet-4-6"}]}'
---
when:
  path: /v1/files/file_011Cb1W1wnAxQP1a6AuVcPx5
  method: DELETE
  query_param:
  - name: resource
    value: file_011Cb1W1wnAxQP1a6AuVcPx5
then:
  status: 200
  body: '{"id":"file_011Cb1W1wnAxQP1a6AuVcPx5","type":"file_deleted"}'
"#;

    let scrubbed = scrub_cassette_contents(cassette);

    assert_eq!(scrubbed.matches("file_011Cb1W1wnAxQP1a6AuVcPx5").count(), 5);
    assert!(scrubbed.contains("msg_01D9wgWnWe16jLatSL7ce5Gm"));
    assert!(scrubbed.contains("gpt-5.2"));
    assert!(scrubbed.contains("claude-sonnet-4-6"));
    assert!(!scrubbed.contains("REDACTED_"));
    assert!(scrubbed.contains("rig-file-id-page-two-verifier-8c27"));
    assert_eq!(scrub_cassette_contents(&scrubbed), scrubbed);
}

#[test]
fn scrubber_records_bedrock_tool_use_ids_verbatim() {
    let cassette = r#"when:
  path: /model/amazon.nova-lite-v1%3A0/converse
  method: POST
then:
  status: 200
  body: '{"output":{"message":{"content":[{"toolUse":{"toolUseId":"tooluse_A3wBRw65LYralyPMOxFhuj","name":"subtract","input":{"x":2,"y":5}}}]}}}'
---
when:
  path: /model/amazon.nova-lite-v1%3A0/converse
  method: POST
  body: '{"messages":[{"content":[{"toolResult":{"toolUseId":"tooluse_A3wBRw65LYralyPMOxFhuj","content":[{"text":"-3"}]}}]}]}'
then:
  status: 200
  body: '{"output":{"message":{"content":[{"text":"Done"}]}}}'
"#;

    let scrubbed = scrub_cassette_contents(cassette);

    assert_eq!(
        scrubbed.matches("tooluse_A3wBRw65LYralyPMOxFhuj").count(),
        2
    );
    assert!(!scrubbed.contains("REDACTED_"));
    assert_eq!(scrub_cassette_contents(&scrubbed), scrubbed);
}

/// An SSE recording keeps its ids and fingerprint; only the volatile date
/// header goes.
#[test]
fn scrubber_keeps_sse_json_payloads_and_drops_volatile_headers() {
    let cassette = r#"when:
  path: /v1/chat/completions
  method: POST
then:
  status: 200
  header:
  - name: date
    value: Thu, 14 May 2026 00:00:00 GMT
  - name: content-type
    value: text/event-stream
  body: "data: {\"id\":\"chatcmpl-DfEFWCScgKdeItzBxcAl2DTWsWPwj\",\"created\":1778718594,\"choices\":[{\"delta\":{\"tool_calls\":[{\"id\":\"call_vJUubymOrhXJwTYjJvSnqzAe\",\"type\":\"function\"}]}}],\"system_fingerprint\":\"fp_c27f75025a\"}\n\ndata: [DONE]\n"
"#;

    let scrubbed = scrub_cassette_contents(cassette);

    assert!(scrubbed.contains("chatcmpl-DfEFWCScgKdeItzBxcAl2DTWsWPwj"));
    assert!(scrubbed.contains("call_vJUubymOrhXJwTYjJvSnqzAe"));
    assert!(scrubbed.contains("fp_c27f75025a"));
    assert!(!scrubbed.contains("date"));
    assert!(scrubbed.contains("data: [DONE]"));
    assert!(scrubbed.contains("content-type"));
}

/// Opaque replay fields are recorded verbatim, so a fixture can seed a live
/// call with the provider's own signature or ciphertext.
#[test]
fn scrubber_records_opaque_replay_fields_verbatim() {
    let cassette = r#"when:
  path: /v1/messages
  method: POST
  body: '{"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"t","signature":"ErUBCkYIBRgCIkA7/sig+bytes=="},{"type":"redacted_thinking","data":"EqQBCgY/redacted+bytes=="}]}]}'
then:
  status: 200
  body: '{"output":[{"type":"reasoning","id":"rs_0123456789abcdef","encrypted_content":"gAAAAAB/encrypted+bytes==","summary":[]}],"candidates":[{"content":{"parts":[{"text":"x","thoughtSignature":"CqMBCgY/thought+bytes=="}]}}],"data":[{"b64_json":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="}],"images":["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="],"id":"gen_1","obfuscation":"aB3d","safety_identifier":"u_9f8e7d","prompt_cache_key":"rig-key","system_fingerprint":"fp_c27f75025a","url":"https://vertexaisearch.cloud.google.com/grounding-api-redirect/AbCdEf","name":"cachedContents/n3v1qk0nqz9k","nextPageToken":"cjwKDoIBCwifnJDUBhDo0c8VCipCKHZi"}'
"#;

    let scrubbed = scrub_cassette_contents(cassette);

    for verbatim in [
        "ErUBCkYIBRgCIkA7/sig+bytes==",
        "EqQBCgY/redacted+bytes==",
        "rs_0123456789abcdef",
        "gAAAAAB/encrypted+bytes==",
        "CqMBCgY/thought+bytes==",
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==",
        "aB3d",
        "u_9f8e7d",
        "rig-key",
        "fp_c27f75025a",
        "grounding-api-redirect/AbCdEf",
        "cachedContents/n3v1qk0nqz9k",
        "cjwKDoIBCwifnJDUBhDo0c8VCipCKHZi",
    ] {
        assert!(
            scrubbed.contains(verbatim),
            "{verbatim} was scrubbed: {scrubbed}"
        );
    }
    assert!(!scrubbed.contains("REDACTED_"), "{scrubbed}");
    assert!(
        cassette_safety_failures(Path::new("fixture.yaml"), &scrubbed).is_empty(),
        "verbatim opaque fields pass the safety scan"
    );
}

/// A fixture recorded under the old policy is already in recorded form:
/// scrubbing leaves every placeholder in place, so the committed corpus
/// passes the safety scan unchanged.
#[test]
fn scrubbing_is_the_identity_on_a_legacy_placeholder_fixture() {
    let legacy = r#"when:
  path: /v1/responses
  method: POST
  body: '{"input":[{"type":"reasoning","id":"rs_REDACTED_1","encrypted_content":"encrypted_content_REDACTED_2"},{"type":"function_call","call_id":"call_REDACTED_1","id":"fc_REDACTED_1"}],"prompt_cache_key":"id_REDACTED_1"}'
then:
  status: 200
  header:
  - name: content-type
    value: application/json
  - name: x-request-id
    value: req_REDACTED_1
  body: '{"id":"resp_REDACTED_1","output":[{"type":"reasoning","id":"rs_REDACTED_2","encrypted_content":"encrypted_content_REDACTED_3","summary":[]}],"safety_identifier":"id_REDACTED_2","system_fingerprint":"fp_REDACTED_1","obfuscation":"obfuscation_REDACTED_1","name":"cachedContents/cached-REDACTED_1","data":[{"b64_json":"aGVsbG8="}]}'
"#;

    fn placeholders(text: &str) -> Vec<&str> {
        let mut found: Vec<&str> = text
            .split(|ch: char| !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-')))
            .filter(|token| token.contains("REDACTED_"))
            .collect();
        found.sort_unstable();
        found
    }

    let scrubbed = scrub_cassette_contents(legacy);
    assert_eq!(placeholders(&scrubbed), placeholders(legacy));
    assert!(scrubbed.contains("aGVsbG8="));
    assert!(scrubbed.contains("cachedContents/cached-REDACTED_1"));
    assert_eq!(scrub_cassette_contents(&scrubbed), scrubbed);
    assert!(cassette_safety_failures(Path::new("fixture.yaml"), &scrubbed).is_empty());
}

#[test]
fn scrubber_removes_volatile_headers_and_sensitive_query_params() {
    let cassette = r#"when:
  path: /v1beta/models
  method: GET
  query_param:
  - name: key
    value: AIzaSySecret
then:
  status: 200
  header:
  - name: content-type
    value: application/json
  - name: x-request-id
    value: req_abc123456789
  - name: retry-after
    value: '2'
  - name: Retry-After
    value: 'Sunday, 06-Nov-94 08:49:37 GMT'
  - name: retry-after
    value: opaque-private-credential
  - name: set-cookie
    value: __cf_bm=secret
  body: '{}'
"#;

    let scrubbed = scrub_cassette_contents(cassette);

    assert!(scrubbed.contains("value: '[REDACTED]'"));
    assert!(!scrubbed.contains("AIzaSySecret"));
    // `x-request-id` is allowlisted (provider transport request ids are
    // feature data) and its value is recorded as sent.
    assert!(scrubbed.contains("x-request-id"));
    assert!(scrubbed.contains("req_abc123456789"));
    assert!(scrubbed.contains("name: retry-after\n    value: '2'"));
    assert!(scrubbed.contains("Sun, 06 Nov 1994 08:49:37 GMT"));
    assert!(!scrubbed.contains("opaque-private-credential"));
    assert_eq!(scrubbed, scrub_cassette_contents(&scrubbed));
    assert!(!scrubbed.contains("set-cookie"));
    assert!(scrubbed.contains("content-type"));
}

/// A request's cookie and ChatGPT account id are credentials: redacted
/// by name, and a raw header line of either fails the safety check.
#[test]
fn scrubber_redacts_cookie_and_chatgpt_account_headers() {
    let cassette = r#"when:
  path: /backend-api/codex/responses
  method: POST
  header:
  - name: Cookie
    value: session=very-private-cookie
  - name: ChatGPT-Account-Id
    value: acct_private_123
then:
  status: 200
  body: '{}'
"#;

    let scrubbed = scrub_cassette_contents(cassette);

    assert!(!scrubbed.contains("very-private-cookie"), "{scrubbed}");
    assert!(!scrubbed.contains("acct_private_123"), "{scrubbed}");
    assert_eq!(scrubbed.matches(REDACTED).count(), 2);
    assert!(cassette_safety_failures(Path::new("fixture.yaml"), &scrubbed).is_empty());
    let raw = "cookie: session=x\nChatGPT-Account-Id: acct_1\n";
    assert_eq!(
        artifact_safety_failures(Path::new("dump.txt"), raw).len(),
        2
    );
}

#[test]
fn a_session_descriptions_credentials_are_refused_wherever_a_fixture_holds_them() {
    let refused = |text: &str| !artifact_safety_failures(Path::new("f.yaml"), text).is_empty();
    // A description with none of them, and a model's fingerprint, are not what the rule is for.
    assert!(!refused(
        "v=0 a=mid:0 a=sendrecv \"system_fingerprint\": \"fp_1\" 100%3done"
    ));
    // The rules a fixture had before read the text as it is, so an encoded label is not one.
    assert!(!refused("credential%3D"));
    assert!(!refused("bearer%20example"));
    assert!(refused("credential=") && refused("bearer example"));
    // An address family is a description's only with its network type and the space after it.
    assert!(!refused("o=x 1 2 on ip4 networks, in ip6, IN IP4."));
    for credential in [
        "a=ice-ufrag:Ab1+",
        "a=ice-pwd:0123456789abcdef012345",
        "a=fingerprint:sha-256 0A:1B",
        "A=ICE-PWD:0123456789abcdef012345",
        // This side's addresses and a media key are a description's too.
        "a=candidate:1 1 udp 1 192.0.2.1 9 typ host",
        "c=IN IP4 192.0.2.1",
        "c=IN IP6 2001:db8::1",
        "o=- 1 1 IN IP4 192.0.2.1",
        "o%3D-%201%201%20IN%20IP6%202001%3Adb8%3A%3A1",
        // An address is refused by its family, whatever line holds it.
        "a=rtcp:49170 IN IP4 192.0.2.17",
        "a=source-filter: incl IN IP6 * 2001:db8::1",
        "x=later in ip6 2001:db8::2",
        // The one address line that names no family.
        "a=remote-candidates:1 192.0.2.3 45664",
        // Also behind a JSON escape, of a string inside a string too, and a form's `+`.
        "c\\u003dIN IP4 192.0.2.1",
        "a=rtcp:9 IN\\\\u0020IP6\\\\u0020::1",
        "a\\u003dice-pwd:0123456789abcdef012345",
        "c%3DIN+IP4+192.0.2.1",
        "a=crypto:1 AES_CM_128_HMAC_SHA1_80 inline:abcd",
        // The same as a field of a message, in any spelling of its name.
        "\"ice_ufrag\": \"Ab1+\"",
        "\"icePwd\": \"0123456789abcdef012345\"",
        "\"ice-pwd\": \"0123456789abcdef012345\"",
        // And percent-encoded, as a header or a query holds it.
        "a%3Dfingerprint%3Asha-256%200A",
        "a%3dcandidate%3a1%201%20udp",
        "c%3DIN%20IP4%20192.0.2.1",
    ] {
        let header = format!("header:\n- name: x-request-id\n  value: '{credential}'\n");
        assert!(refused(&header), "{credential} in a header");
        let body = format!("body: 'v=0\\r\\n{credential}\\r\\na=mid:0'");
        assert!(refused(&body), "{credential} in a body");
    }
}

#[test]
fn a_session_description_pattern_is_refused_in_every_spelling_of_any_of_its_characters() {
    /// The escape of the capital of `c` in capital hex, its backslash as `slash`.
    fn escape(c: char, slash: &str) -> Option<String> {
        Some(format!("{slash}u{:04X}", u32::from(c.to_ascii_uppercase())))
    }
    /// The percent form of the capital of `c` in capital hex, its `%` as `percent`.
    fn coded(c: char, percent: &str) -> Option<String> {
        Some(format!(
            "{percent}{:02X}",
            u32::from(c.to_ascii_uppercase())
        ))
    }
    let spellings: &[(&str, fn(char) -> Option<String>)] = &[
        ("an escape", |c| Some(format!("\\u{:04x}", u32::from(c)))),
        ("the capital's", |c| escape(c, "\\")),
        ("a percent", |c| coded(c, "%")),
        ("one in small hex", |c| Some(coded(c, "%")?.to_lowercase())),
        ("a form's plus", |c| (c == ' ').then(|| "+".to_owned())),
        ("an escape that yields the percent", |c| coded(c, "\\u0025")),
        ("an escape of an escape", |c| escape(c, "\\\\")),
        ("an escaped backslash's", |c| escape(c, "\\u005C")),
        ("a percent of a percent", |c| coded(c, "%25")),
        ("all of them", |c| coded(c, "%25\\\\u0032\\u0035")),
        ("a percent of the backslash of", |c| escape(c, "%5C")),
        ("one in small hex of", |c| escape(c, "%5c")),
        ("a percent, its hex escaped, of the backslash of", |c| {
            escape(c, "%5\\u0043")
        }),
        ("an escape of each character of a percent", |c| {
            coded(c, "%")?.chars().map(|c| escape(c, "\\")).collect()
        }),
    ];
    let failures = |text: &str| artifact_safety_failures(Path::new("f.yaml"), text);
    for pattern in SESSION_DESCRIPTION_PATTERNS {
        for (name, spelling) in spellings {
            let all = (pattern.chars()).map(|c| spelling(c).unwrap_or(c.into()));
            let one = pattern.char_indices().filter_map(|(at, c)| {
                let (before, after) = (pattern.get(..at)?, pattern.get(at + 1..)?);
                Some(format!("x {before}{}{after} y", spelling(c)?))
            });
            for text in one.chain([all.collect()]) {
                assert_eq!(failures(&text).len(), 1, "{name} in {pattern:?}: {text}");
            }
        }
    }
    // A pattern is refused whatever stands before it, as written and in each spelling.
    for pattern in SESSION_DESCRIPTION_PATTERNS {
        for before in ["", "%2", "%", "\\u002", "\\u00", "\\u0", "\\u", "\\\\"] {
            let written = format!("x {before}{pattern} y");
            assert_eq!(failures(&written).len(), 1, "{written}");
            for (name, spelling) in spellings {
                let all = (pattern.chars()).map(|c| spelling(c).unwrap_or(c.into()));
                let text = format!("x {before}{} y", all.collect::<String>());
                assert_eq!(failures(&text).len(), 1, "{name} after {before}: {text}");
            }
        }
    }
    // Nor does the order two readers decode in hide one.
    for text in [
        "\\u002a%3dcandidate:",
        "\\U002a\\u003dcandidate:",
        "\\u002a%253dcandidate:",
        "c=%49n+ip4+192.0.2.1",
        "x \\\"%49n ip6\\u0020::1\\\"/",
    ] {
        assert_eq!(failures(text).len(), 1, "{text}");
    }
    // Text encoded deeper than the view reads is refused for that, and plain text is not.
    let deep = format!("c%{}3dx", "25".repeat(40));
    assert!(failures(&deep).iter().any(|why| why.contains("too deep")));
    // Text built to branch is refused before a 65th text is kept.
    let branching = format!("A%{}41{}u0041", "25".repeat(6), "\\".repeat(16));
    let (views, whole) = plain_views(&branching);
    assert!(!whole && views.len() == 64, "{} texts", views.len());
    assert!(
        failures(&branching)
            .iter()
            .any(|why| why.contains("too deep"))
    );
    assert!(failures("x 100%25 a\\\\\\\\n b+c %3D\\u0041 y").is_empty());
}

#[test]
fn the_description_rules_decode_only_the_parts_of_a_text_that_a_decoder_acts_on() {
    let read = |text: &str| {
        READ.set(0);
        let failures = artifact_safety_failures(Path::new("f.yaml"), text);
        (READ.get(), failures.len())
    };
    let plain = "\"Name\": \"A value, of 1+1.\"\n".repeat(4096);
    assert_eq!(read(&plain), (plain.len(), 0));
    // A part is decoded alone, and once however often the text holds it: as it is, folded, decoded.
    let part = "a%3Dcandidate%3A";
    let coded = format!("{plain},{part},{plain}{part}.");
    assert_eq!(read(&coded), (coded.len() + 16 + 16 + 12, 1));
    // A text that is one part is read at most 64 times beside the once.
    let branching = format!("A%{}41{}u0041", "25".repeat(6), "\\".repeat(16));
    let (bytes, _) = read(&branching);
    assert!(bytes <= 65 * branching.len(), "{bytes}");
}

#[test]
fn a_fixture_is_judged_by_the_text_its_reader_yields_as_well_as_the_text_of_its_file() {
    let described = |name: &str, body: &str| {
        let yaml = format!(
            "when:\n  path: /v1\n  method: POST\n  header:\n  - name: {name}\n    value: x\n\
             then:\n  status: 200\n  body: {body}\n"
        );
        let failures = cassette_safety_failures(Path::new("f.yaml"), &yaml);
        (failures.iter().filter(|why| why.contains(" contains "))).count()
    };
    assert_eq!(described("x-request-id", "'c=in ip5'"), 0);
    for escape in ["\\x49", "\\u0049", "\\U00000049"] {
        let body = format!("\"c={escape}N IP4 192.0.2.1\"");
        assert_eq!(described("x-request-id", &body), 1, "{escape} in a body");
        let name = format!("\"x-{escape}ce-ufrag\"");
        assert_eq!(described(&name, "'{}'"), 1, "{escape} in a name");
    }
    // Outside double quotes the same characters are no escape, and the reader yields them as they are.
    assert_eq!(described("x-request-id", "'c=\\x49N IP4 192.0.2.1'"), 0);
    assert_eq!(described("x-request-id", "c=\\x49N IP4 192.0.2.1"), 0);
    assert_eq!(described("x-\\x49ce-ufrag", "'{}'"), 0);
}

#[test]
fn scrubber_removes_sensitive_query_params_embedded_in_body_text() {
    let cassette = r#"when:
  path: /v1beta/models
  method: POST
  body: '{"url":"https://example.test/download?KEY=AIzaSyExampleSecretToken123456&API_KEY=body-secret&apikey=body-secret-2&access_token=body-token"}'
then:
  status: 200
  body: '{}'
"#;

    let scrubbed = scrub_cassette_contents(cassette);

    assert!(!scrubbed.contains("AIzaSyExampleSecretToken123456"));
    assert!(!scrubbed.contains("body-secret"));
    assert!(!scrubbed.contains("body-secret-2"));
    assert!(!scrubbed.contains("body-token"));
    assert_eq!(scrubbed.matches(REDACTED).count(), 4);
}

/// OAuth tokens in a recorded body are placeholdered at record time: a token
/// exchange or a refresh reply can never reach a committed cassette with its
/// material.
#[test]
fn oauth_token_fields_are_placeholdered_at_record_time() {
    let cassette = scrub_cassette_contents(
        r#"when:
  path: /oauth/token
  method: POST
then:
  status: 200
  body: '{"access_token":"ya29.a0AfB_secret-material","id_token":"eyJhbGciOi.secret","refresh_token":"1//0g-secret","token_type":"Bearer"}'
"#,
    );
    for secret in [
        "ya29.a0AfB_secret-material",
        "eyJhbGciOi.secret",
        "1//0g-secret",
    ] {
        assert!(
            !cassette.contains(secret),
            "{secret} survived scrubbing: {cassette}"
        );
    }
    assert!(
        cassette.contains("access_token"),
        "the key is kept, the value is not: {cassette}"
    );
    assert_eq!(
        scrub_cassette_contents(&cassette),
        cassette,
        "scrubbing is idempotent"
    );
}

#[test]
fn matching_uses_authoritative_request_headers_for_both_views() {
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        "x-api-key",
        HeaderValue::from_static("opaque-matching-credential"),
    );
    assert!(body_matches_for_request(
        "",
        &headers,
        &[],
        br#"{"opaque-matching-credential":"right"}"#,
        Some(r#"{"opaque-matching-credential":"right"}"#),
        BodyEncoding::Utf8,
    ));
    assert!(!body_matches_for_request(
        "",
        &headers,
        &[],
        br#"{"opaque-matching-credential":"wrong"}"#,
        Some(r#"{"opaque-matching-credential":"right"}"#),
        BodyEncoding::Utf8,
    ));
}

#[test]
fn header_and_query_derived_redactions_match_but_unrelated_changes_do_not() {
    let mut headers = axum::http::HeaderMap::new();
    headers.insert("authorization", HeaderValue::from_static("Bearer local"));
    let uri = "/submit?api_key=opaque-query-replay-97531";
    let expected = r#"{"fingerprint":"[REDACTED]","query_echo":"[REDACTED]","message":"right"}"#;
    for fingerprint in ["local", "[REDACTED]"] {
        let actual=json!({"fingerprint":fingerprint,"query_echo":"opaque-query-replay-97531","message":"right"}).to_string();
        assert!(body_matches_for_request(
            uri,
            &headers,
            &[],
            actual.as_bytes(),
            Some(expected),
            BodyEncoding::Utf8
        ));
        let wrong=json!({"fingerprint":fingerprint,"query_echo":"opaque-query-replay-97531","message":"wrong"}).to_string();
        assert!(!body_matches_for_request(
            uri,
            &headers,
            &[],
            wrong.as_bytes(),
            Some(expected),
            BodyEncoding::Utf8
        ));
    }
    let legacy =
        r#"{"fingerprint":"local","query_echo":"opaque-query-replay-97531","message":"right"}"#;
    assert!(body_matches_for_request(
        uri,
        &headers,
        &[],
        legacy.as_bytes(),
        Some(legacy),
        BodyEncoding::Utf8
    ));
}

#[tokio::test]
async fn replay_shape_cache_tracks_authoritative_credentials() {
    let view = serde_json::json!({"model": "first-credential"});
    let state = Arc::new(Mutex::new(ReplayState {
        cassette_path: PathBuf::from("fixture.yaml"),
        interactions: Vec::new(),
        misses: Vec::new(),
        policy: CassettePolicy::default(),
        snapshots: None,
        shapes: Some(Arc::from([view.clone()])),
        contextual_shapes: None,
    }));
    let mut cached = None;
    for (credential, length) in [
        ("Bearer first-credential", "1"),
        ("Bearer first-credential", "2"),
        ("Bearer second-credential", "2"),
    ] {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert("authorization", credential.parse().expect("valid header"));
        headers.insert("content-length", length.parse().expect("valid header"));
        let _ = replay_request(
            State(Arc::clone(&state)),
            Method::POST,
            "/v1/test".parse().expect("valid URI"),
            headers,
            Bytes::new(),
        )
        .await;
        let state = state.lock().await;
        let (_, shapes) = state.contextual_shapes.as_ref().expect("cached shapes");
        if credential == "Bearer first-credential" {
            assert_eq!(
                shapes.views.first(),
                Some(&serde_json::json!({"model": "[REDACTED]"}))
            );
            if let Some(previous) = &cached {
                assert!(Arc::ptr_eq(previous, shapes));
            }
            cached = Some(Arc::clone(shapes));
        } else {
            assert_eq!(shapes.views.first(), Some(&view));
            assert!(!Arc::ptr_eq(
                cached.as_ref().expect("previous cache"),
                shapes
            ));
        }
    }
}

#[test]
fn fixture_normalization_withholds_binary_bytes_containing_credentials() {
    let bytes = b"\xff\x00abc\x00";
    let encoded = BASE64_STANDARD.encode(bytes);
    let fixture = format!(
        "when:\n  path: /binary\n  method: POST\n  header:\n  - name: x-api-key\n    value: abc\nthen:\n  status: 200\n  header:\n  - name: content-type\n    value: audio/mpeg\n  body: {encoded}\n  body_encoding: base64\n"
    );
    let scrubbed = scrub_cassette_contents(&fixture);
    let parsed = parse_cassette_interactions(Path::new("fixture.yaml"), &scrubbed);
    let interaction = parsed.first().expect("interaction");
    assert_eq!(interaction.then.body, None);
    assert_eq!(
        interaction
            .then
            .withheld
            .as_ref()
            .map(|summary| summary.bytes),
        Some(bytes.len())
    );
    assert_eq!(
        interaction
            .when
            .header
            .first()
            .map(|header| header.value.as_str()),
        Some("[REDACTED]")
    );
    assert_eq!(scrub_cassette_contents(&scrubbed), scrubbed);
}

/// Each recorded value of a header is matched with a live recordable value
/// of its own, in order, and live header values are read as UTF-8 across
/// header, multipart body, and snapshot matching, as recording reads them.
#[test]
fn recorded_header_values_each_match_their_own_live_utf8_value() {
    let mut request = incoming_request("/", Bytes::new());
    for value in [&b"a"[..], &b"\xff"[..], &b"b"[..]] {
        let value = HeaderValue::from_bytes(value).expect("header");
        request.headers.append("anthropic-beta", value);
    }
    let recorded: Vec<NameValue> =
        crate::scrub::recordable_pairs(request.headers.get_all("anthropic-beta").iter().map(
            |value| {
                (
                    "anthropic-beta",
                    crate::scrub::HeaderText::from(value.as_bytes()),
                )
            },
        ))
        .map(|(name, value)| query_pair(name, value))
        .collect();
    let beta = |value| query_pair("anthropic-beta", value);
    let recorded_pairs: Vec<_> = recorded
        .iter()
        .map(|h| (h.name.as_str(), h.value.as_str()))
        .collect();
    assert_eq!(
        recorded_pairs,
        [("anthropic-beta", "a"), ("anthropic-beta", "b")]
    );
    assert!(headers_match(&request, &recorded));
    assert!(!headers_match(&request, &[beta("a"), beta("a")]));
    assert!(!headers_match(&request, &[beta("a"), beta("b"), beta("b")]));

    let accented = "text/plain; note=caf\u{e9}";
    let value = HeaderValue::from_bytes(accented.as_bytes()).expect("header");
    request.headers.insert("accept", value);
    assert!(headers_match(&request, &[query_pair("accept", accented)]));

    let body =
        b"--abc\r\nContent-Disposition: form-data; name=\"field\"\r\n\r\nhello\r\n--abc--\r\n";
    let content_type = "multipart/form-data; boundary=abc; note=\"caf\u{e9}\"";
    let mut multipart = incoming_request("/", Bytes::from_static(body));
    multipart.headers.insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_bytes(content_type.as_bytes()).expect("content-type"),
    );
    let expected_headers = vec![query_pair("content-type", content_type)];
    assert!(headers_match(&multipart, &expected_headers));
    let expected = replay(CassetteRequest {
        header: expected_headers,
        body: Some(std::str::from_utf8(body).expect("valid text").to_owned()),
        ..cassette_request("/")
    });
    assert!(recorded_body_matches(&multipart, &expected));
    assert_eq!(
        incoming_body_view(&multipart).expect("snapshot view"),
        snapshot::body_view(Some(content_type), body)
    );
}

#[test]
fn replay_and_snapshot_share_strict_case_insensitive_multipart_boundaries() {
    let body =
        b"--abc\r\nContent-Disposition: form-data; name=\"message\"\r\n\r\nhello\r\n--abc--\r\n";
    let mut actual = axum::http::HeaderMap::new();
    actual.insert(
        "content-type",
        HeaderValue::from_static("Multipart/Form-Data; boundary= \"abc\""),
    );
    let expected = vec![NameValue {
        name: "content-type".into(),
        value: "multipart/form-data; boundary=abc".into(),
    }];
    let mut request = incoming_request("/", Bytes::new());
    request.headers = actual.clone();
    assert!(headers_match(&request, &expected));
    assert!(body_matches_for_request(
        "",
        &actual,
        &expected,
        body,
        Some(std::str::from_utf8(body).expect("text")),
        BodyEncoding::Utf8
    ));
    let view = snapshot::body_view(Some("Multipart/Form-Data; boundary= \"abc\""), body);
    assert!(view.get("multipart").is_some());
    assert_eq!(
        view,
        snapshot::body_view(Some("multipart/form-data; boundary=abc"), body)
    );
    for value in [
        "multipart/form-data; boundary=abc; boundary=wrong",
        "multipart/form-data; boundary=\"abc",
    ] {
        actual.insert("content-type", value.parse().expect("header"));
        assert!(!body_matches_for_request(
            "",
            &actual,
            &expected,
            body,
            Some(std::str::from_utf8(body).expect("text")),
            BodyEncoding::Utf8
        ));
        assert!(!body_matches_for_request(
            "",
            &actual,
            &expected,
            body,
            None,
            BodyEncoding::Utf8
        ));
    }
}

#[test]
fn query_matching_normalizes_legacy_echoes_using_incoming_credentials() {
    let secret = "opaque-query-secret-97531";
    let mut request =
        incoming_request(&format!("/items?echo={secret}&page_token=p2"), Bytes::new());
    request
        .headers
        .insert("x-api-key", secret.parse().expect("header"));
    for echo in [secret, REDACTED] {
        let expected = [query_pair("echo", echo), query_pair("page_token", "p2")];
        assert!(super::query_matches(
            CassettePolicy::default(),
            &request,
            &expected
        ));
        let wrong = [query_pair("echo", echo), query_pair("page_token", "p1")];
        assert!(!super::query_matches(
            CassettePolicy::default(),
            &request,
            &wrong
        ));
    }
}

#[test]
fn replay_miss_previews_use_the_incoming_requests_credentials() {
    let secret = "opaque-miss-credential-97531";
    let mut request = incoming_request(
        &format!("/missing?echo={secret}"),
        json!({"echo":secret}).to_string(),
    );
    request
        .headers
        .insert("x-api-key", secret.parse().expect("header"));
    let message = replay_miss_message(CassettePolicy::default(), &request, &[], None, None);
    assert!(!message.contains(secret), "{message}");
    let message: Value = serde_json::from_str(&message).expect("JSON");
    assert_eq!(message.get("actual_query"), Some(&json!("echo=[REDACTED]")));
    assert_eq!(
        message.pointer("/actual_query_params/0/value"),
        Some(&json!(REDACTED))
    );
    let preview: Value = serde_json::from_str(
        message
            .get("actual_body_preview")
            .and_then(Value::as_str)
            .expect("preview"),
    )
    .expect("body JSON");
    assert_eq!(preview.get("echo"), Some(&json!(REDACTED)));
}

#[tokio::test]
async fn withheld_replay_refuses_before_inspection_with_exact_shapes_and_snapshots() {
    for (request, encoding, request_withheld) in [
        (b"{\"x\":".as_slice(), None, true),
        (b"encoded bytes".as_slice(), Some("gzip"), true),
        (b"{}".as_slice(), None, false),
    ] {
        let directory = assert_fs::TempDir::new().expect("directory");
        let path = directory.path().join("withheld.yaml");
        let mut headers = vec![("content-type", "application/json")];
        if let Some(encoding) = encoding {
            headers.push(("content-encoding", encoding));
        }
        let mut first = cassette_request("/first");
        first.body = Some("{}".to_owned());
        let mut withheld = recorded_request("POST", "/submit?page_token=p2", headers, request);
        if request_withheld {
            withheld.body = None;
            withheld.withheld = Some(crate::scrub::OpaqueBody::new(
                request.len(),
                Some("application/json"),
            ));
        }
        let mut reply = cassette_response();
        reply.withheld = Some(crate::scrub::OpaqueBody::new(5, Some("application/json")));
        let interactions = [
            CassetteInteraction {
                when: first,
                then: cassette_response(),
            },
            CassetteInteraction {
                when: withheld,
                then: reply,
            },
        ];
        let fixture = interactions
            .iter()
            .map(|interaction| serde_yaml::to_string(interaction).expect("YAML"))
            .collect::<Vec<_>>()
            .join("---\n");
        fs::write(&path, fixture).expect("fixture");
        for shape in [false, true] {
            for snapshots in [SnapshotMode::Off, SnapshotMode::Check] {
                let spec = CassetteSpec::new("withheld");
                let spec = if shape {
                    spec.shape_matched()
                } else {
                    spec.exact_matched()
                };
                let replay = ProviderCassette::try_start_session(
                    RecordVia::Proxy,
                    "example",
                    spec,
                    "https://example.test",
                    CassetteMode::Replay,
                    path.clone(),
                    directory.path().join("attempts"),
                    snapshots,
                )
                .await
                .expect("replay");
                let client = rig_reqwest::reqwest::Client::builder()
                    .no_proxy()
                    .build()
                    .expect("client");
                let send = |method, path: &str, media: &str| {
                    let mut builder = client
                        .request(method, format!("{}{path}", replay.base_url()))
                        .header("content-type", media)
                        .body(request.to_vec());
                    if let Some(encoding) = encoding {
                        builder = builder.header("content-encoding", encoding);
                    }
                    builder.send()
                };
                let out_of_order = send(Method::POST, "/submit?page_token=p2", "application/json")
                    .await
                    .expect("reply");
                assert_eq!(out_of_order.status().as_u16(), 404);
                assert!(
                    !out_of_order
                        .text()
                        .await
                        .expect("diagnostic")
                        .contains("record it again")
                );
                let first = client
                    .post(format!("{}/first", replay.base_url()))
                    .body("{}")
                    .send()
                    .await
                    .expect("first reply");
                assert_eq!(first.status().as_u16(), 200);
                first.bytes().await.expect("body");
                for (method, path, media) in [
                    (Method::GET, "/submit?page_token=p2", "application/json"),
                    (Method::POST, "/other?page_token=p2", "application/json"),
                    (Method::POST, "/submit?page_token=p1", "application/json"),
                    (Method::POST, "/submit?page_token=p2", "text/plain"),
                ] {
                    let mismatch = send(method, path, media).await.expect("reply");
                    assert_eq!(mismatch.status().as_u16(), 404);
                    assert!(
                        !mismatch
                            .text()
                            .await
                            .expect("diagnostic")
                            .contains("record it again")
                    );
                }
                let refused = send(Method::POST, "/submit?page_token=p2", "application/json")
                    .await
                    .expect("reply");
                assert_eq!(refused.status().as_u16(), 502);
                let diagnostic = refused.text().await.expect("diagnostic");
                assert!(
                    diagnostic.contains("was recorded without its"),
                    "{diagnostic}"
                );
                assert!(diagnostic.contains("record it again"), "{diagnostic}");
                let error = replay
                    .try_finish()
                    .await
                    .expect_err("withheld replay fails");
                assert!(matches!(&error, CassetteError::ReplayMismatch { .. }));
                assert!(error.to_string().contains("record it again"));
            }
        }
    }
}

#[tokio::test]
async fn unordered_replay_serves_a_normal_match_before_a_withheld_one() {
    for shape in [false, true] {
        let directory = assert_fs::TempDir::new().expect("directory");
        let path = directory.path().join("unordered-withheld.yaml");
        let mut good = cassette_request("/submit");
        good.body = Some(r#"{"model":"right"}"#.to_owned());
        let mut withheld = good.clone();
        withheld.body = None;
        withheld.withheld = Some(crate::scrub::OpaqueBody::new(5, Some("application/json")));
        let mut reply = cassette_response();
        reply.body = Some("good".to_owned());
        let interactions = [
            CassetteInteraction {
                when: withheld,
                then: cassette_response(),
            },
            CassetteInteraction {
                when: good,
                then: reply,
            },
        ];
        let fixture = interactions
            .iter()
            .map(|interaction| serde_yaml::to_string(interaction).expect("YAML"))
            .collect::<Vec<_>>()
            .join("---\n");
        fs::write(&path, fixture).expect("fixture");
        let spec = CassetteSpec::new("unordered-withheld").unordered();
        let spec = if shape {
            spec.shape_matched()
        } else {
            spec.exact_matched()
        };
        let replay = ProviderCassette::try_start_session(
            RecordVia::Proxy,
            "example",
            spec,
            "https://example.test",
            CassetteMode::Replay,
            path,
            directory.path().join("attempts"),
            SnapshotMode::Check,
        )
        .await
        .expect("replay");
        let client = rig_reqwest::reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client");
        let good = client
            .post(format!("{}/submit", replay.base_url()))
            .header("content-type", "application/json")
            .body(r#"{"model":"right"}"#)
            .send()
            .await
            .expect("reply");
        assert_eq!(good.status().as_u16(), 200);
        assert_eq!(good.text().await.expect("body"), "good");
        let refused = client
            .post(format!("{}/submit", replay.base_url()))
            .header("content-type", "application/json")
            .body(r#"{"model":"wrong"}"#)
            .send()
            .await
            .expect("reply");
        assert_eq!(refused.status().as_u16(), 502);
        assert!(
            refused
                .text()
                .await
                .expect("diagnostic")
                .contains("record it again")
        );
        assert!(matches!(
            replay.try_finish().await,
            Err(CassetteError::ReplayMismatch { .. })
        ));
    }
}

#[test]
fn paths_and_headers_normalize_legacy_values_and_unordered_miss_candidates() {
    let secret = "opaque-path-credential-97531";
    let mut request = incoming_request(&format!("/files/{secret}"), Bytes::new());
    request.headers.insert(
        "authorization",
        format!("Bearer {secret}").parse().expect("header"),
    );
    request.headers.insert(
        "accept",
        format!("application/json; echo={secret}; mode=right")
            .parse()
            .expect("header"),
    );
    for value in [secret, REDACTED] {
        assert!(paths_match(&request, &format!("/files/{value}")));
        assert!(!paths_match(&request, &format!("/other/{value}")));
        assert!(headers_match(
            &request,
            &[query_pair(
                "accept",
                &format!("application/json; echo={value}; mode=right")
            )]
        ));
        assert!(!headers_match(
            &request,
            &[query_pair(
                "accept",
                &format!("application/json; echo={value}; mode=wrong")
            )]
        ));
    }
    let mut expected = cassette_request("/files/[REDACTED]");
    expected.method = "POST".to_owned();
    let interactions = [replay(expected)];
    let policy =
        CassettePolicy::for_scenario("example", CassetteSpec::new("candidate").unordered());
    assert_eq!(
        miss_candidate_index(policy, &interactions, &request),
        Some(0)
    );
}

#[test]
fn withheld_exchange_does_not_advance_scrubber_counters() {
    let dir = assert_fs::TempDir::new().expect("temp dir");
    let recorder = DirectRecorder {
        interactions: Arc::new(std::sync::Mutex::new(Vec::new())),
        ledger: Arc::new(ledger::LedgerTarget {
            path: dir.path().join(ledger::LEDGER_FILE),
            provider: "example".into(),
            scenario: "withheld".into(),
            origin: "https://api.example.test".into(),
        }),
        refusals: Arc::new(std::sync::Mutex::new(Vec::new())),
        scrubber: Arc::new(std::sync::Mutex::new(Scrubber::default())),
        in_flight: Arc::new(AtomicUsize::new(0)),
        started: Arc::new(AtomicU64::new(0)),
        marks: Arc::new(std::sync::Mutex::new(Vec::new())),
    };
    recorder.keep_exchange(
        1,
        DirectHttpRequest {
            method: "POST",
            uri: "https://api.example.test/v1/token",
            headers: || std::iter::once(("authorization", HeaderText::from(&b"Bearer \xff"[..]))),
            body: b"{}",
        },
        DirectHttpResponse {
            status: 200,
            headers: || {
                std::iter::once(("content-type", HeaderText::from(&b"application/json"[..])))
            },
            body: br#"{"access_token":"tok_secret_a"}"#,
        },
    );
    recorder.keep_exchange(
        2,
        DirectHttpRequest {
            method: "POST",
            uri: "https://api.example.test/v1/token",
            headers: || std::iter::once(("authorization", HeaderText::from(&b"Bearer ok"[..]))),
            body: b"{}",
        },
        DirectHttpResponse {
            status: 200,
            headers: || {
                std::iter::once(("content-type", HeaderText::from(&b"application/json"[..])))
            },
            body: br#"{"access_token":"tok_secret_b"}"#,
        },
    );
    let kept = crate::lock(&recorder.interactions);
    let first = &kept.first().expect("first interaction").1;
    assert!(first.when.withheld.is_some());
    assert!(first.then.withheld.is_some());
    assert!(first.then.body.is_none());
    let body = kept
        .get(1)
        .expect("second interaction")
        .1
        .then
        .body
        .as_deref()
        .expect("second body");
    assert!(
        body.contains("id_REDACTED_1") && !body.contains("id_REDACTED_2"),
        "withheld body must not advance placeholder counter: {body}"
    );
}

#[test]
fn cassette_safety_failures_catches_non_canonical_and_unscrubbed_forms() {
    let canonical = scrub_cassette_contents(
        "when:\n  path: /v1/chat\n  method: POST\n  header:\n  - name: content-type\n    value: application/json\n  body: '{\"ok\":true}'\nthen:\n  status: 200\n  header:\n  - name: content-type\n    value: application/json\n  body: '{\"reply\":\"hi\"}'\n",
    );
    assert!(
        cassette_safety_failures(Path::new("canonical.yaml"), &canonical).is_empty(),
        "canonical scrubbed cassette must pass"
    );

    // Scrubber makes zero changes, but the YAML text is non-canonical.
    let non_canonical = format!("{canonical}\n");
    let failures = cassette_safety_failures(Path::new("non_canonical.yaml"), &non_canonical);
    assert!(
        failures
            .iter()
            .any(|failure| failure.contains("is not in scrubbed cassette form")),
        "non-canonical YAML with zero scrubber edits must still fail: {failures:?}"
    );

    // Scrubber drops a non-allowlisted response header even with no secret tokens.
    let unscrubbed = canonical.replace(
        "  body: '{\"reply\":\"hi\"}'",
        "  - name: x-unlisted-header\n    value: noisy\n  body: '{\"reply\":\"hi\"}'",
    );
    assert_ne!(unscrubbed, canonical);
    let failures = cassette_safety_failures(Path::new("unscrubbed.yaml"), &unscrubbed);
    assert!(
        failures
            .iter()
            .any(|failure| failure.contains("is not in scrubbed cassette form")),
        "unscrubbed header must fail: {failures:?}"
    );
}
