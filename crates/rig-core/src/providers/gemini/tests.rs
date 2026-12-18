//! The Gemini config's own tests: what it reads, and what it never writes.

use super::{API_KEY_ENV, BASE_URL, GeminiConfig};
use crate::wire::Wire;

/// A wire is data a host may serialize into a scene, a component or a config
/// file, and Gemini's key is the one credential in it. Nothing serialized may
/// carry it.
#[test]
fn a_serialized_config_carries_no_key_material() {
    let gemini = GeminiConfig::new("AIzaSyNOTAREALKEY-0123456789");
    crate::wire::secret::tests::a_config_reloads_without_its_credential(
        &gemini,
        "AIzaSyNOTAREALKEY-0123456789",
        |gemini| &gemini.api_key,
    );
    assert_eq!(
        serde_json::to_string(&gemini).expect("the config serializes"),
        format!(r#"{{"api_key":"[redacted]","base_url":"{BASE_URL}"}}"#)
    );

    // The wires built from it are data too, and the completion wire is the
    // one a host is most likely to store.
    let wire = super::completion::GenerateContent::new(gemini, "gemini-2.5-flash");
    let json = serde_json::to_string(&wire).expect("the wire serializes");
    assert!(
        !json.contains("AIzaSyNOTAREALKEY"),
        "the serialized wire leaked the key: {json}"
    );
    assert!(!format!("{wire:?}").contains("AIzaSyNOTAREALKEY"));

    // …and it is still the key that goes out on the request, so the
    // redaction above is a serialization property, not a lost credential.
    let request = crate::completion::CompletionRequest::new("probe");
    let encoded = wire
        .encode(request, crate::wire::Mode::Unary)
        .expect("the request encodes");
    assert_eq!(
        encoded.request.headers()[GeminiConfig::API_KEY_HEADER],
        "AIzaSyNOTAREALKEY-0123456789",
        "the encoded request lost the key"
    );
}

/// An unusable key stays an error from the request builder, not a request
/// without its key.
#[test]
fn an_unusable_key_fails_the_request() {
    let unusable = GeminiConfig::new("not\na header value")
        .request(http::Method::GET, "/v1beta/models")
        .body(());
    assert!(unusable.is_err(), "an unusable key must not be dropped");
}

/// The one variable the client layer read, unchanged: a host's existing
/// environment keeps working.
#[test]
fn from_env_reads_the_documented_variable() {
    assert_eq!(API_KEY_ENV, "GEMINI_API_KEY");
}

/// `model_id` strips a single `models/` prefix and rejects path-traversal or
/// URI-injection payloads; `describe()` also normalizes `models/` so catalog
/// specs resolve cleanly.
#[test]
fn model_id_validates_path_segment_and_normalizes_prefix() {
    use super::model_id;

    assert_eq!(model_id("gemini-4-neon").expect("bare"), "gemini-4-neon");
    assert_eq!(
        model_id("models/gemini-4-neon").expect("prefixed"),
        "gemini-4-neon"
    );
    for bad in [
        "",
        "models/",
        ".",
        "..",
        "../files",
        "a/b",
        "models/models/gemini-4-neon",
        "gemini-4-neon:predict",
        "gemini-4-neon?alt=sse",
        "gemini-4-neon#frag",
        "gemini-4-neon%2f",
        "gemini-4-neon\\x",
        "gemini 4 neon",
        "gemini-4-neon\n",
    ] {
        assert!(model_id(bad).is_err(), "must reject `{bad}`");
    }

    let wire = rest("models/gemini-2.5-flash");
    let desc = wire.describe();
    assert_eq!(desc.model, Some("gemini-2.5-flash"));
    assert!(
        desc.spec().is_some(),
        "stripped model id resolves catalog spec"
    );
    assert_eq!(
        crate::completion::ReplayTarget::model(&wire),
        "gemini-2.5-flash"
    );
    assert_eq!(
        crate::completion::ReplayTarget::model(&interactions("models/gemini-2.5-flash")),
        "gemini-2.5-flash"
    );
    assert_eq!(
        super::embedding::default_ndims("models/gemini-embedding-001"),
        3072
    );
    assert_eq!(
        super::embedding::Embeddings::new(
            GeminiConfig::new("k"),
            "models/gemini-embedding-001",
            None
        )
        .describe()
        .model,
        Some("gemini-embedding-001")
    );
    assert_eq!(
        super::image_generation::Images {
            provider: GeminiConfig::new("k"),
            model: "models/gemini-3-pro-image".to_owned(),
        }
        .describe()
        .model,
        Some("gemini-3-pro-image")
    );
    assert_eq!(
        super::transcription::Transcriptions {
            provider: GeminiConfig::new("k"),
            model: "models/gemini-2.5-flash".to_owned(),
        }
        .describe()
        .model,
        Some("gemini-2.5-flash")
    );

    let speech = super::audio_generation::Speech {
        provider: GeminiConfig::new("k"),
        model: "../files".to_owned(),
    };
    assert!(
        speech
            .encode(
                crate::audio_generation::AudioGenerationRequest::new("hi", ""),
                crate::wire::Mode::Unary,
            )
            .is_err()
    );

    assert!(
        sent(
            &interactions("gemini-4-neon:predict"),
            crate::completion::CompletionRequest::new("hi"),
        )
        .is_err()
    );
}

/// Encode `request` through `wire` after `Completion::prepare`, returning the
/// JSON body (or `Value::Null` when the wire sends an empty body).
pub(super) fn sent<W>(
    wire: &W,
    request: crate::completion::CompletionRequest,
) -> Result<serde_json::Value, crate::error::ProviderError>
where
    W: Wire<Op = crate::operation::Completion, Payload = crate::wire::Encoded>,
{
    use crate::wire::{Body, Mode, Operation};

    let request = crate::operation::Completion::prepare(request, &wire.describe())?;
    let encoded = wire.encode(request, Mode::Unary)?;
    let Body::Bytes(bytes) = encoded.request.body() else {
        return Err(crate::error::ProviderError::request(
            "a Gemini body is JSON",
        ));
    };
    if bytes.is_empty() {
        return Ok(serde_json::Value::Null);
    }
    Ok(serde_json::from_slice(bytes)?)
}

pub(super) fn rest(model: &str) -> super::completion::GenerateContent {
    super::completion::GenerateContent::new(GeminiConfig::new("k"), model)
}

pub(super) fn interactions(model: &str) -> super::interactions_api::Interactions {
    super::interactions_api::Interactions::new(GeminiConfig::new("k"), model)
}

pub(super) fn refused(
    result: Result<serde_json::Value, crate::error::ProviderError>,
) -> Option<&'static str> {
    match result {
        Err(crate::error::ProviderError::UnsupportedOption(option)) => match option.option {
            std::borrow::Cow::Borrowed(name) => Some(name),
            std::borrow::Cow::Owned(name) => panic!("a GenerationOptions field, got {name}"),
        },
        _ => None,
    }
}
