use super::*;
use google_cloud_auth::credentials::{CacheableResource, CredentialsProvider, EntityTag};
use rig_core::message::AssistantContent;
use rig_core::test_utils::{MockHttpResponse, SequencedHttpClient};

/// Google credentials that always sign with one bearer token.
#[derive(Debug)]
struct Bearer;

impl CredentialsProvider for Bearer {
    async fn headers(
        &self,
        _extensions: http::Extensions,
    ) -> Result<CacheableResource<http::HeaderMap>, google_cloud_auth::errors::CredentialsError>
    {
        let mut data = http::HeaderMap::new();
        data.insert(
            http::header::AUTHORIZATION,
            http::HeaderValue::from_static("Bearer test-token"),
        );
        Ok(CacheableResource::New {
            entity_tag: EntityTag::new(),
            data,
        })
    }

    async fn universe_domain(&self) -> Option<String> {
        None
    }
}

fn client(location: &str, http: SequencedHttpClient) -> anyhow::Result<VertexAi> {
    Ok(VertexAi::builder()
        .with_project("proj")
        .with_location(location)
        .with_credentials(Bearer.into())
        .with_http_client(http)
        .build()?)
}

const REPLY: &str = r#"{"id":"msg_vrtx_1","type":"message","role":"assistant","model":"claude-sonnet-4-6","content":[{"type":"text","text":"Hi"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":1}}"#;

/// A unary request goes to the model's `rawPredict` URL with the
/// credentials' headers, and its body names no model but carries Vertex AI's
/// `anthropic_version`; the reply reads as a Messages reply.
#[tokio::test]
async fn a_call_posts_to_raw_predict_with_google_auth() -> anyhow::Result<()> {
    let http = SequencedHttpClient::new([MockHttpResponse::success(REPLY)]);
    let response = client("global", http.clone())?
        .anthropic("claude-sonnet-4-6")
        .call(CompletionRequest::new("hello"))
        .await?;
    anyhow::ensure!(
        matches!(response.choice.first(), Some(AssistantContent::Text(text)) if text.text == "Hi")
    );

    let requests = http.requests();
    let request = requests
        .first()
        .ok_or_else(|| anyhow::anyhow!("no request"))?;
    anyhow::ensure!(
        request.uri
            == "https://aiplatform.googleapis.com/v1/projects/proj/locations/global/publishers/anthropic/models/claude-sonnet-4-6:rawPredict",
        "{}",
        request.uri
    );
    anyhow::ensure!(
        request.headers.get(http::header::AUTHORIZATION)
            == Some(&http::HeaderValue::from_static("Bearer test-token"))
    );
    anyhow::ensure!(request.headers.get("x-api-key").is_none());
    anyhow::ensure!(request.headers.get("anthropic-version").is_none());
    anyhow::ensure!(request.headers.get("anthropic-beta").is_none());
    let body: serde_json::Value = serde_json::from_slice(&request.body)?;
    anyhow::ensure!(body.get("model").is_none(), "{body}");
    anyhow::ensure!(body.get("anthropic_version") == Some(&ANTHROPIC_VERSION_VERTEX.into()));
    anyhow::ensure!(
        body.get("max_tokens")
            .is_some_and(serde_json::Value::is_u64)
    );
    anyhow::ensure!(body.get("stream").is_none());
    Ok(())
}

/// A streamed request goes to `streamRawPredict` with `stream: true`,
/// configured betas travel as the `anthropic-beta` header, and the event
/// stream reads as Anthropic's.
#[tokio::test]
async fn a_stream_posts_to_stream_raw_predict() -> anyhow::Result<()> {
    let events = [
        r#"{"type":"message_start","message":{"id":"msg_vrtx_2","type":"message","role":"assistant","model":"claude-opus-4-8","content":[],"stop_reason":null,"usage":{"input_tokens":3,"output_tokens":0}}}"#,
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}"#,
        r#"{"type":"content_block_stop","index":0}"#,
        r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}"#,
        r#"{"type":"message_stop"}"#,
    ];
    let sse: String = events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect();
    let http =
        SequencedHttpClient::new([MockHttpResponse::success_typed(sse, "text/event-stream")]);
    let mut model = client("us-east5", http.clone())?.anthropic("claude-opus-4-8@default");
    model.wire.messages.provider = model.wire.messages.provider.with_beta("beta-a");
    let response = model
        .stream(CompletionRequest::new("hello"))?
        .finish()
        .await?;
    anyhow::ensure!(
        matches!(response.choice.first(), Some(AssistantContent::Text(text)) if text.text == "Hi")
    );

    let requests = http.requests();
    let request = requests
        .first()
        .ok_or_else(|| anyhow::anyhow!("no request"))?;
    anyhow::ensure!(
        request.uri
            == "https://us-east5-aiplatform.googleapis.com/v1/projects/proj/locations/us-east5/publishers/anthropic/models/claude-opus-4-8@default:streamRawPredict",
        "{}",
        request.uri
    );
    anyhow::ensure!(
        request.headers.get("anthropic-beta") == Some(&http::HeaderValue::from_static("beta-a"))
    );
    let body: serde_json::Value = serde_json::from_slice(&request.body)?;
    anyhow::ensure!(body.get("stream") == Some(&true.into()), "{body}");
    anyhow::ensure!(body.get("model").is_none(), "{body}");
    // The Vertex AI id takes Claude Opus 4.8's output limit from the catalog,
    // not the family default of 64000.
    anyhow::ensure!(body.get("max_tokens") == Some(&128_000.into()), "{body}");
    Ok(())
}

/// A wire naming a versioned Vertex AI id is sent to that model and takes its
/// catalog facts too.
#[tokio::test]
async fn a_wire_naming_a_versioned_id_takes_its_facts() -> anyhow::Result<()> {
    let http = SequencedHttpClient::new([MockHttpResponse::success(REPLY)]);
    let request = CompletionRequest::new("hello");
    client("global", http.clone())?
        .anthropic("claude-opus-4-8@default")
        .call(request)
        .await?;

    let requests = http.requests();
    let request = requests
        .first()
        .ok_or_else(|| anyhow::anyhow!("no request"))?;
    anyhow::ensure!(
        request
            .uri
            .ends_with("/models/claude-opus-4-8@default:rawPredict"),
        "{}",
        request.uri
    );
    let body: serde_json::Value = serde_json::from_slice(&request.body)?;
    anyhow::ensure!(body.get("max_tokens") == Some(&128_000.into()), "{body}");
    Ok(())
}

/// `global` and the `us` and `eu` multi-regions have hosts of their own;
/// any other location is a regional host.
#[test]
fn each_location_has_its_host() {
    for (location, host) in [
        ("global", "https://aiplatform.googleapis.com/"),
        ("us", "https://aiplatform.us.rep.googleapis.com/"),
        ("eu", "https://aiplatform.eu.rep.googleapis.com/"),
        (
            "europe-west1",
            "https://europe-west1-aiplatform.googleapis.com/",
        ),
    ] {
        let wire = RawPredict::new("proj", location, "claude-opus-4-6");
        assert_eq!(
            wire.messages.provider.base_url,
            format!("{host}v1/projects/proj/locations/{location}/publishers/anthropic/models")
        );
    }
}

/// Fast mode and prices are Vertex AI's own, not those of Anthropic's API,
/// whether an id names its version or not.
#[test]
fn a_claude_model_takes_its_service_modes_and_prices_from_vertex() {
    let builtin = rig_core::catalog::Catalog::builtin();
    let mut differ = 0;
    for spec in builtin.iter() {
        let Some((base, _)) = spec.id.split_once('@') else {
            continue;
        };
        if spec.provider.vendor() != crate::types::completion_response::PROVIDER_NAME {
            continue;
        }
        let anthropic = ProviderId::catalog(ANTHROPIC.name).expect("a catalog provider");
        let Some(origin) = builtin.get_exact(anthropic, base) else {
            continue;
        };
        for id in [base, &spec.id] {
            let facts = claude_facts(id).expect("Anthropic is a catalog provider");
            let claude = facts.for_model(ANTHROPIC.name, id).expect("a Claude model");
            assert_eq!(claude.id, id);
            assert_eq!(claude.details.modes, spec.details.modes, "{id}");
            assert_eq!(claude.pricing, spec.pricing, "{id}");
        }
        differ += usize::from(origin.details.modes != spec.details.modes);
    }
    assert!(differ > 0, "no model tells the two apart");
}
