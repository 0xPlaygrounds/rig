//! Explicit-root regression tests using independently owned fixture layouts.

use super::*;

#[test]
fn independent_downstream_graph_excludes_smithy_and_agent_runtimes() {
    let scratch = assert_fs::TempDir::new().expect("temporary downstream package");
    fs::create_dir(scratch.path().join("src")).expect("create source directory");
    fs::write(
        scratch.path().join("src/lib.rs"),
        "pub use rig_cassette::http::CassetteSpec;\n",
    )
    .expect("write downstream source");
    let path = serde_json::to_string(env!("CARGO_MANIFEST_DIR")).expect("manifest path string");
    fs::write(scratch.path().join("Cargo.toml"), format!(
        "[package]\nname = \"cassette-downstream-probe\"\nversion = \"0.0.0\"\nedition = \"2024\"\n[workspace]\n[dependencies]\nrig-cassette = {{ path = {path}, default-features = false, features = [\"http\"] }}\n"
    )).expect("write downstream manifest");
    // Reuse the repository's resolved versions, including any subsequently
    // yanked release already locked by the build. The separate manifest still
    // computes its own no-default-feature graph; it must not resolve a new
    // dependency universe from whichever sparse-index entries CI has cached.
    fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock"),
        scratch.path().join("Cargo.lock"),
    )
    .expect("seed downstream dependency versions");
    let output =
        std::process::Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
            .current_dir(scratch.path())
            .args(["tree", "--offline", "-e", "normal", "--prefix", "none"])
            .output()
            .expect("inspect downstream graph");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let graph = String::from_utf8(output.stdout).expect("dependency graph UTF-8");
    let names: Vec<_> = graph
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    assert!(names.contains(&"rig-cassette"));
    assert!(names.contains(&"rig-core"));
    for forbidden in [
        "rig",
        "rig-agent",
        "aws-smithy-eventstream",
        "aws-smithy-types",
    ] {
        assert!(
            !names.contains(&forbidden),
            "unexpected dependency {forbidden}: {graph}"
        );
    }
}

fn write_fixture(root: &Path, scenario: &str, response: &str) {
    let path = cassette_path(root, "example", scenario);
    fs::create_dir_all(path.parent().expect("fixture parent")).expect("create fixture directory");
    let interactions = [CassetteInteraction {
        when: CassetteRequest {
            path: "/v1/answer".into(),
            method: "POST".into(),
            query_param: Vec::new(),
            header: vec![NameValue {
                name: "Content-Type".into(),
                value: "application/json".into(),
            }],
            body: Some(r#"{"input":"hello"}"#.into()),
            body_encoding: BodyEncoding::Utf8,
            withheld: None,
        },
        then: CassetteResponse {
            status: 200,
            header: vec![NameValue {
                name: "X-Request-Id".into(),
                value: "req_REDACTED_1".into(),
            }],
            body: Some(response.into()),
            body_encoding: BodyEncoding::Utf8,
            withheld: None,
            link: None,
        },
    }];
    fs::write(path, serialize_cassette_interactions(&interactions)).expect("write fixture");
}

#[test]
fn every_reader_uses_the_supplied_repository_or_downstream_root() {
    let scratch = assert_fs::TempDir::new().expect("temporary fixtures");
    for layout in [
        "rig/crates/rig-cassette/fixtures/cassettes",
        "downstream/fixtures/cassettes",
    ] {
        let root = scratch.path().join(layout);
        write_fixture(&root, "nested/unary", r#"{"answer":"ok"}"#);
        write_fixture(
            &root,
            "nested/stream",
            "data: {\"answer\":\"ok\"}\n\ndata: [DONE]\n\n",
        );
        assert_eq!(
            cassette_path(&root, "example", "nested/unary"),
            root.join("example/nested/unary.yaml")
        );
        assert_eq!(
            recorded_exchanges(&root, "example", "nested/unary"),
            vec![RecordedExchange {
                method: "POST".into(),
                path: "/v1/answer".into(),
                query: Vec::new(),
                request_headers: vec![("content-type".into(), "application/json".into())],
                request_body: r#"{"input":"hello"}"#.into(),
                status: 200,
                response_headers: vec![("x-request-id".into(), "req_REDACTED_1".into())],
                response_body: r#"{"answer":"ok"}"#.into(),
            }]
        );
        assert_eq!(
            recorded_exchanges(&root, "example", "nested/stream")[0].response_body,
            "data: {\"answer\":\"ok\"}\n\ndata: [DONE]\n\n"
        );
    }
}

/// Fixture text for the response-header reader's uncertain boundary, written
/// as YAML rather than serialized from the DTOs: duplicate header names, a
/// mixed-case name, and an interaction that recorded no response header at
/// all are all shapes the DTO writer would never produce but a real recording
/// can carry.
const DUPLICATE_RESPONSE_HEADERS: &str = "\
when:
  path: /v1/answer
  method: POST
  query_param:
    - name: ApiVersion
      value: '2026-01'
  body: '{}'
then:
  status: 200
  header:
    - name: Set-Cookie
      value: a=1
    - name: set-cookie
      value: b=2
    - name: X-Request-Id
      value: req_REDACTED_1
  body: '{}'
---
when:
  path: /v1/answer
  method: POST
then:
  status: 204
  body: AQI=
  body_encoding: base64
";

fn write_raw_fixture(root: &Path, scenario: &str, contents: &str) {
    let path = cassette_path(root, "example", scenario);
    fs::create_dir_all(path.parent().expect("fixture parent")).expect("create fixture directory");
    fs::write(&path, contents).expect("write fixture");
}

#[test]
fn recorded_exchanges_keep_headers_query_case_base64_and_absent_bodies() {
    let scratch = assert_fs::TempDir::new().expect("temporary fixtures");
    let root = scratch.path().join("cassettes");
    write_raw_fixture(&root, "headers/response", DUPLICATE_RESPONSE_HEADERS);

    assert_eq!(
        recorded_exchanges(&root, "example", "headers/response"),
        vec![
            RecordedExchange {
                method: "POST".into(),
                path: "/v1/answer".into(),
                query: vec![("ApiVersion".into(), "2026-01".into())],
                request_headers: Vec::new(),
                request_body: "{}".into(),
                status: 200,
                response_headers: vec![
                    ("set-cookie".into(), "a=1".into()),
                    ("set-cookie".into(), "b=2".into()),
                    ("x-request-id".into(), "req_REDACTED_1".into()),
                ],
                response_body: "{}".into(),
            },
            RecordedExchange {
                method: "POST".into(),
                path: "/v1/answer".into(),
                query: Vec::new(),
                request_headers: Vec::new(),
                request_body: String::new(),
                status: 204,
                response_headers: Vec::new(),
                response_body: "AQI=".into(),
            },
        ]
    );
}

#[test]
#[should_panic(expected = "headers/malformed.yaml should deserialize")]
fn a_malformed_fixture_names_its_path_instead_of_reading_as_headerless() {
    let scratch = assert_fs::TempDir::new().expect("temporary fixtures");
    let root = scratch.path().join("cassettes");
    write_raw_fixture(
        &root,
        "headers/malformed",
        "then:\n  status: not-a-number\n",
    );

    let _ = recorded_exchanges(&root, "example", "headers/malformed");
}

#[test]
#[should_panic(expected = "missing.yaml should be readable")]
fn a_missing_fixture_names_its_path() {
    let scratch = assert_fs::TempDir::new().expect("temporary fixtures");
    let root = scratch.path().join("cassettes");

    let _ = recorded_exchanges(&root, "example", "missing");
}

#[tokio::test]
async fn both_constructors_replay_from_an_external_fixture_root() {
    // The test runner invokes this suite in replay mode; no environment mutation
    // is needed, so it remains safe alongside other parallel cassette tests.
    assert_eq!(CassetteMode::current(), CassetteMode::Replay);
    let scratch = assert_fs::TempDir::new().expect("temporary fixtures");
    let root = scratch.path().join("downstream/fixtures/cassettes");
    write_fixture(&root, "unary", r#"{"answer":"ok"}"#);
    for direct in [false, true] {
        let cassette = if direct {
            ProviderCassette::start_via(
                RecordVia::Direct,
                &root,
                "example",
                "unary",
                "https://example.invalid/v1",
            )
            .await
        } else {
            ProviderCassette::start(&root, "example", "unary", "https://example.invalid/v1").await
        };
        let response = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("HTTP client")
            .post(format!("{}/answer", cassette.base_url()))
            .json(&json!({"input":"hello"}))
            .send()
            .await
            .expect("local replay response");
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.json::<Value>().await.expect("response JSON"),
            json!({"answer":"ok"})
        );
        cassette.finish().await;
    }
}
