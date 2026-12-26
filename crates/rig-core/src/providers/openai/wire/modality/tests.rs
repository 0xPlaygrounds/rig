//! The non-chat wires, driven from recorded bytes.

use super::super::tests::{recorded, recorded_json};
use super::*;
use crate::error::{ErrorKind, ProviderError};
use crate::http_client::multipart::PartContent;
use crate::providers::doubleword::QWEN3_EMBEDDING_8B;
use crate::providers::mistral::embedding::{CODESTRAL_EMBED, MISTRAL_EMBED};
use crate::providers::openai::embedding::TEXT_EMBEDDING_ADA_002;
use crate::providers::openai::wire::{
    AZURE, DOUBLEWORD, Dialect, LLAMACPP, MISTRAL, OPENAI, OpenAIConfig, TOGETHER,
};
use crate::test_utils::{RecordingHttpClient, json_body};

/// The batch the embedding cassettes were recorded against.
fn documents() -> Vec<String> {
    vec![
        "Rust values memory safety and predictable performance.".to_owned(),
        "Streaming responses arrive incrementally instead of all at once.".to_owned(),
        "Embeddings turn text into numeric vectors for similarity search.".to_owned(),
    ]
}

/// The vectors come back in request order, joined onto the inputs the
/// request carried — which are not on the wire, so only the operation's fold
/// can supply them.
#[tokio::test]
async fn a_recorded_embedding_reply_zips_onto_the_requests_inputs() {
    let reply = recorded(
        "then",
        "embedding_matrix/normalized_response_is_complete.yaml",
    );
    let wire = Embeddings::new(OpenAIConfig::new("sk-test"), "text-embedding-3-small", None);
    let bound = crate::driver::Model::new(wire, RecordingHttpClient::new(reply));

    let response = bound
        .call(documents())
        .await
        .expect("the recorded reply decodes");

    let inputs: Vec<&str> = response
        .embeddings
        .iter()
        .map(|embedding| embedding.document.as_str())
        .collect();
    assert_eq!(
        inputs,
        documents().iter().map(String::as_str).collect::<Vec<_>>(),
        "vectors must stay paired with the input they belong to, in order"
    );
    assert!(
        response
            .embeddings
            .iter()
            .all(|embedding| embedding.vec.len() == 1536),
        "widths: {:?}",
        response
            .embeddings
            .iter()
            .map(|embedding| embedding.vec.len())
            .collect::<Vec<_>>()
    );
    assert_eq!(response.provider, "openai");
    assert_eq!(response.model.as_deref(), Some("text-embedding-3-small"));
    assert!(response.usage.input_tokens.is_some());
}

/// A batch whose reply carries the wrong number of vectors is a provider
/// defect, and the check lives in the operation's fold rather than in this
/// wire.
#[tokio::test]
async fn a_short_embedding_reply_fails_the_call() {
    let reply = r#"{"object":"list","model":"m","data":[{"object":"embedding","index":0,"embedding":[0.5]}],"usage":{"prompt_tokens":1,"total_tokens":1}}"#;
    let bound = crate::driver::Model::new(
        Embeddings::new(OpenAIConfig::new("sk-test"), "text-embedding-3-small", None),
        RecordingHttpClient::new(reply),
    );
    let error = bound
        .call(documents())
        .await
        .expect_err("three inputs and one vector cannot pair up");
    assert!(
        error.to_string().contains('1') && error.to_string().contains('3'),
        "the error names both counts: {error}"
    );
}

/// Embed two inputs against a reply whose `data` is `data`, returning each
/// input with the first component of the vector it was paired with.
async fn paired(data: &str) -> Result<Vec<(String, f64)>, ProviderError> {
    let reply = format!(
        r#"{{"object":"list","model":"m","data":{data},"usage":{{"prompt_tokens":2,"total_tokens":2}}}}"#
    );
    let bound = crate::driver::Model::new(
        Embeddings::new(OpenAIConfig::new("sk-test"), "text-embedding-3-small", None),
        RecordingHttpClient::new(reply),
    );
    let response = bound.call(vec!["a".to_owned(), "b".to_owned()]).await?;
    Ok(response
        .embeddings
        .into_iter()
        .map(|embedding| {
            let first = embedding.vec.first().copied().unwrap_or(f64::NAN);
            (embedding.document, first)
        })
        .collect())
}

/// A reply that indexes its vectors is read by index, not by arrival.
#[tokio::test]
async fn an_out_of_order_embedding_reply_is_paired_by_index() {
    let pairs = paired(r#"[{"index":1,"embedding":[2.0]},{"index":0,"embedding":[1.0]}]"#)
        .await
        .expect("a complete set of indices decodes");
    assert_eq!(pairs, [("a".to_owned(), 1.0), ("b".to_owned(), 2.0)]);
}

/// A dialect that sends no `index` at all is read in arrival order.
#[tokio::test]
async fn an_indexless_embedding_reply_keeps_arrival_order() {
    let pairs = paired(r#"[{"embedding":[1.0]},{"embedding":[2.0]}]"#)
        .await
        .expect("an indexless reply decodes");
    assert_eq!(pairs, [("a".to_owned(), 1.0), ("b".to_owned(), 2.0)]);
}

/// Indices that do not name each input exactly once fail the call: some
/// absent (even when defaulting to zero would look valid), one repeated, or
/// one past the end.
#[tokio::test]
async fn embedding_indices_that_are_no_permutation_fail_the_call() {
    for data in [
        r#"[{"embedding":[1.0]},{"index":1,"embedding":[2.0]}]"#,
        r#"[{"index":0,"embedding":[1.0]},{"embedding":[2.0]}]"#,
        r#"[{"index":0,"embedding":[1.0]},{"index":0,"embedding":[2.0]}]"#,
        r#"[{"index":0,"embedding":[1.0]},{"index":2,"embedding":[2.0]}]"#,
    ] {
        let outcome = paired(data).await;
        assert!(
            matches!(outcome, Err(ProviderError::Response(_))),
            "{data}: {outcome:?}"
        );
    }
}

/// Direct `decode` without a prior `classify` still reorders by `datum.index`
/// and rejects duplicate indices, and interleaved `classify` calls never
/// bleed order between events.
#[test]
fn embedding_decoder_is_stateless_across_classify_and_direct_decode() {
    use crate::providers::openai::embedding::{
        CompatibleEmbeddingResponse, EmbeddingData, EmbeddingUsage,
    };
    use crate::wire::{Decoder, WireEvent, WireFrame};

    let wire = Embeddings::new(OpenAIConfig::new("sk-test"), "text-embedding-3-small", None);
    let fresh_decoder = || EmbeddingsDecoder {
        requires_usage: wire.provider.dialect.quirks.embedding.requires_usage,
        provider: wire.provider.dialect.name,
        model: wire.model.clone(),
    };
    let mut decoder = fresh_decoder();

    let desc = crate::wire::Descriptor::new("openai");
    let decode_one = |decoder: &mut EmbeddingsDecoder, event: CompatibleEmbeddingResponse| {
        let mut call = crate::wire::Call::new(&desc, Mode::Unary);
        let mut state = crate::wire::State::<Embedding>::new(
            <Embedding as crate::wire::Operation>::fold(&Vec::new(), &mut call),
        );
        let mut items = std::collections::VecDeque::new();
        decoder
            .decode(event, crate::wire::Out::new(&mut state, &mut items))
            .map(|_| {
                state
                    .end
                    .expect("embeddings decode ends the reply")
                    .embeddings
                    .into_iter()
                    .map(|e| e.vec)
                    .collect::<Vec<_>>()
            })
    };

    let first = decoder.classify(WireFrame::from_bytes(
        br#"{"object":"list","model":"m","data":[{"index":1,"embedding":[2.0]},{"index":0,"embedding":[1.0]}],"usage":{"prompt_tokens":2,"total_tokens":2}}"#.to_vec(),
    ));
    let _other = decoder.classify(WireFrame::from_bytes(
        br#"{"object":"list","model":"m","data":[{"embedding":[9.0]},{"embedding":[8.0]}],"usage":{"prompt_tokens":2,"total_tokens":2}}"#.to_vec(),
    ));
    assert!(matches!(first, WireEvent::Known(_)));
    if let WireEvent::Known(event) = first {
        let ordered = decode_one(&mut decoder, event);
        assert_eq!(ordered.ok(), Some(vec![vec![1.0], vec![2.0]]));
    }

    // Fresh decoder decoding a directly constructed event enforces permutation order and rejects duplicates.
    let mut fresh = fresh_decoder();
    let direct = CompatibleEmbeddingResponse {
        object: "list".to_owned(),
        data: vec![
            EmbeddingData {
                object: "embedding".to_owned(),
                embedding: vec![20.0],
                index: 1,
            },
            EmbeddingData {
                object: "embedding".to_owned(),
                embedding: vec![10.0],
                index: 0,
            },
        ],
        model: "m".to_owned(),
        usage: Some(EmbeddingUsage {
            prompt_tokens: 2,
            total_tokens: 2,
            num_cached_tokens: None,
            prompt_tokens_details: None,
        }),
    };
    assert_eq!(
        decode_one(&mut fresh, direct).ok(),
        Some(vec![vec![10.0], vec![20.0]])
    );

    // This cycle needs several swaps at its first position. A duplicate
    // encountered after some moves must not overwrite a settled entry.
    for indices in [[1, 2, 3, 0], [1, 2, 3, 1]] {
        let mut event = CompatibleEmbeddingResponse {
            object: "list".to_owned(),
            data: Vec::new(),
            model: "m".to_owned(),
            usage: Some(EmbeddingUsage::default()),
        };
        for index in indices {
            event.data.push(EmbeddingData {
                object: "embedding".to_owned(),
                embedding: vec![index as f64],
                index,
            });
        }
        let ordered = decode_one(&mut fresh, event);
        if indices.contains(&0) {
            assert_eq!(
                ordered.ok(),
                Some(vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]])
            );
        } else {
            assert!(ordered.is_err());
        }
    }

    let mut dup_decoder = fresh_decoder();
    let duplicate = CompatibleEmbeddingResponse {
        object: "list".to_owned(),
        data: vec![
            EmbeddingData {
                object: "embedding".to_owned(),
                embedding: vec![10.0],
                index: 0,
            },
            EmbeddingData {
                object: "embedding".to_owned(),
                embedding: vec![20.0],
                index: 0,
            },
        ],
        model: "m".to_owned(),
        usage: Some(EmbeddingUsage {
            prompt_tokens: 2,
            total_tokens: 2,
            num_cached_tokens: None,
            prompt_tokens_details: None,
        }),
    };
    assert!(decode_one(&mut dup_decoder, duplicate).is_err());

    // Positional JSON array entry that fails the Indexed presence check must be rejected as Corrupt.
    let positional = decoder.classify(WireFrame::from_bytes(
        br#"{"object":"list","model":"m","data":[{"embedding":[1.0]},["embedding",[2.0],1]],"usage":{"prompt_tokens":2,"total_tokens":2}}"#.to_vec(),
    ));
    assert!(matches!(positional, WireEvent::Corrupt(_)));

    // Error envelope with bad `usage` preserves typed-classifier error diagnostic.
    let corrupt = decoder.classify(WireFrame::from_bytes(
        br#"{"error":{"message":"quota"},"usage":"unavailable"}"#.to_vec(),
    ));
    assert!(matches!(corrupt, WireEvent::Corrupt(_)));
    if let WireEvent::Corrupt(err) = corrupt {
        assert!(
            err.to_string().contains("EmbeddingUsage"),
            "expected typed classifier error on EmbeddingUsage, got: {err}"
        );
    }
}

/// A requested width goes on the wire in the field the dialect spells it
/// with — and the recorded request is what that looks like.
#[test]
fn a_requested_width_matches_the_recorded_request() {
    let encoded = Embeddings::new(
        OpenAIConfig::new("sk-test"),
        "text-embedding-3-small",
        Some(512),
    )
    .encode(documents(), Mode::Unary)
    .expect("the request encodes");
    let body = json_body(&encoded.request);
    assert_eq!(
        body,
        recorded_json("when", "embedding_matrix/dimensions_request.yaml")
    );
}

/// Mistral takes a width in `output_dimension`, and `llama-server` reads no
/// width field at all — so neither can be expressed by sending `dimensions`
/// unconditionally.
#[test]
fn the_dialect_decides_the_width_field() {
    fn width_field(dialect: &Dialect, model: &str) -> Option<String> {
        let encoded = Embeddings::new(OpenAIConfig::with_key(dialect, "k"), model, Some(256))
            .encode(documents(), Mode::Unary)
            .expect("the request encodes");
        let body = json_body(&encoded.request);
        ["dimensions", "output_dimension"]
            .into_iter()
            .find(|field| body.get(*field).is_some())
            .map(str::to_owned)
    }

    assert_eq!(
        width_field(&OPENAI, "text-embedding-3-small"),
        Some("dimensions".to_owned())
    );
    assert_eq!(
        width_field(&MISTRAL, "codestral-embed"),
        Some("output_dimension".to_owned())
    );
    assert_eq!(
        width_field(&LLAMACPP, "nomic-embed"),
        None,
        "`llama-server` ignores a width field, so sending one would leave \
         `ndims()` describing vectors it never returned"
    );
    // OpenAI's legacy Ada model rejects the field outright.
    assert_eq!(width_field(&OPENAI, TEXT_EMBEDDING_ADA_002), None);
}

/// Azure addresses a deployment in the URL and therefore sends no `model`.
#[test]
fn azure_sends_no_model_field() {
    let encoded = Embeddings::new(
        OpenAIConfig::with_key(&AZURE, "k")
            .with_base_url("https://example.openai.azure.com")
            .with_api_version("2024-10-21"),
        "my-deployment",
        None,
    )
    .encode(documents(), Mode::Unary)
    .expect("the request encodes");
    let request = &encoded.request;
    assert_eq!(
        request.uri().to_string(),
        "https://example.openai.azure.com/openai/deployments/my-deployment/embeddings?api-version=2024-10-21"
    );
    let body = json_body(request);
    assert!(body.get("model").is_none(), "{body}");
}

/// A dialect that must report usage and does not is a defect, not an
/// embedding with no accounting.
#[tokio::test]
async fn a_usage_less_reply_fails_a_dialect_that_requires_usage() {
    let reply = r#"{"object":"list","model":"m","data":[{"object":"embedding","index":0,"embedding":[0.5]}]}"#;
    let error = crate::driver::Model::new(
        Embeddings::new(OpenAIConfig::new("sk-test"), "text-embedding-3-small", None),
        RecordingHttpClient::new(reply),
    )
    .call(vec!["one".to_owned()])
    .await
    .expect_err("OpenAI always reports usage");
    assert_eq!(error.kind(), ErrorKind::Response, "{error}");
    assert!(
        error
            .to_string()
            .contains("openai embedding response omitted required usage"),
        "{error}"
    );

    // Together does not guarantee it, so the same reply succeeds there.
    let response = crate::driver::Model::new(
        Embeddings::new(
            OpenAIConfig::with_key(&TOGETHER, "k"),
            "togethercomputer/m2-bert-80M-8k-retrieval",
            None,
        ),
        RecordingHttpClient::new(reply),
    )
    .call(vec!["one".to_owned()])
    .await
    .expect("Together may omit usage");
    assert_eq!(response.embeddings.len(), 1);
}

/// The catalogue decodes and the server's runtime window wins over the
/// length the model was trained with.
#[tokio::test]
async fn a_recorded_model_listing_decodes() {
    let reply = recorded("then", "models/list_models_smoke.yaml");
    let models = crate::driver::Model::new(
        Models::new(OpenAIConfig::new("sk-test")),
        RecordingHttpClient::new(reply),
    )
    .list()
    .await
    .expect("the recorded catalogue decodes");
    assert!(!models.is_empty(), "the catalogue is not empty");
    assert!(
        models.iter().all(|model| !model.id.is_empty()),
        "every entry names a model"
    );

    let reply = crate::test_utils::provider_extensions::recorded_reply(
        "llamacpp",
        "models/list_models_smoke",
        0,
    );
    let models = crate::driver::Model::new(
        Models::new(OpenAIConfig::with_key(&LLAMACPP, "k")),
        RecordingHttpClient::new(reply),
    )
    .list()
    .await
    .expect("the recorded llama.cpp listing decodes");
    assert_eq!(
        models.iter().next().and_then(|m| m.context_length),
        Some(4096)
    );
}

#[tokio::test]
async fn runtime_windows_are_optional_fallbacks_in_mixed_listings() {
    let body = r#"{"data":[
        {"id":"standard","max_context_length":1024,"max_model_len":2048},
        {"id":"vllm","max_model_len":2048,"meta":{"n_ctx":4096}},
        {"id":"local","max_model_len":4294967296,"meta":{"n_ctx":4096,"ignored":1e999}},
        {"id":"training","meta":{"n_ctx_train":8192}},
        {"id":"opaque","meta":[8192]},
        {"id":"invalid","max_model_len":"auto","meta":{"n_ctx":-1}}
    ]}"#;
    let models = crate::driver::Model::new(
        Models::new(OpenAIConfig::new("k")),
        RecordingHttpClient::new(body),
    )
    .list()
    .await
    .expect("opaque metadata does not invalidate a list");
    assert_eq!(
        models.iter().map(|m| m.context_length).collect::<Vec<_>>(),
        [Some(1024), Some(2048), Some(4096), None, None, None]
    );
}

/// The transcription body is multipart, with the model as a form field
/// everywhere but Azure. Strings go bare and arrays go as one `name[]` field
/// per item: OpenAI ignores a JSON-encoded list, Groq rejects an unbracketed
/// name and Mistral rejects a JSON string.
#[test]
fn a_transcription_request_is_multipart() {
    let request = crate::transcription::TranscriptionRequest {
        data: b"RIFF".to_vec(),
        filename: "clip.wav".to_owned(),
        content_type: None,
        language: Some("en".to_owned()),
        prompt: None,
        temperature: None,
        additional_params: Some(serde_json::json!({
            "response_format": "verbose_json",
            "timestamp_granularities": ["segment", "word"],
        })),
    };
    let encoded = Transcriptions::new(OpenAIConfig::new("sk-test"), "whisper-1")
        .encode(request, Mode::Unary)
        .expect("the request encodes");
    let http_request = &encoded.request;
    let Body::Multipart(form) = http_request.body() else {
        panic!("a transcription body is multipart");
    };
    let fields: Vec<(&str, Option<&str>)> = form
        .parts()
        .iter()
        .map(|part| match part.content() {
            PartContent::Text(text) => (part.name(), Some(text.as_str())),
            PartContent::Binary(_) => (part.name(), None),
        })
        .collect();
    assert_eq!(
        fields,
        vec![
            ("model", Some("whisper-1")),
            ("file", None),
            ("language", Some("en")),
            ("response_format", Some("verbose_json")),
            ("timestamp_granularities[]", Some("segment")),
            ("timestamp_granularities[]", Some("word")),
        ],
        "field order is the order these endpoints were always sent in"
    );
    assert_eq!(
        http_request.uri().to_string(),
        "https://api.openai.com/v1/audio/transcriptions"
    );
}

/// Azure transcribes at `/audio/transcriptions`, keeping the spoken
/// language; `/audio/translations` would answer in English.
#[test]
fn azure_transcribes_rather_than_translates() {
    let encoded = Transcriptions::new(
        OpenAIConfig::with_key(&AZURE, "k")
            .with_base_url("https://example.openai.azure.com")
            .with_api_version("2024-10-21"),
        "whisper",
    )
    .encode(
        crate::transcription::TranscriptionRequest::new(b"RIFF".to_vec()),
        Mode::Unary,
    )
    .expect("the request encodes");
    assert_eq!(
        encoded.request.uri().to_string(),
        "https://example.openai.azure.com/openai/deployments/whisper/audio/transcriptions?api-version=2024-10-21"
    );
}

// ── the dialect-specific modality bodies ────────────────────────────────

fn image_req(width: u32, height: u32) -> crate::image_generation::ImageGenerationRequest {
    crate::image_generation::ImageGenerationRequest {
        prompt: "a cat".to_owned(),
        width,
        height,
        images: Vec::new(),
        additional_params: None,
    }
}

fn speech_req(text: &str, voice: &str) -> crate::audio_generation::AudioGenerationRequest {
    crate::audio_generation::AudioGenerationRequest {
        text: text.to_owned(),
        voice: voice.to_owned(),
        speed: 1.0,
        format: None,
        instructions: None,
        additional_params: None,
    }
}

#[tokio::test]
async fn dialect_image_bodies_and_replies_match_each_provider() {
    use crate::providers::openai::wire::{HUGGINGFACE, HYPERBOLIC};
    use crate::providers::xai::DIALECT as XAI;
    use serde_json::json;

    let body_cases: [(&Dialect, &str, u32, u32, &str, Vec<(&str, Value)>, &[&str]); 4] = [
        (
            &XAI,
            "grok-imagine-image-pro",
            1024,
            1024,
            "https://api.x.ai/v1/images/generations",
            vec![
                ("response_format", json!("b64_json")),
                ("aspect_ratio", json!("1:1")),
            ],
            &["size"],
        ),
        (
            &OPENAI,
            "gpt-image-1",
            1024,
            1024,
            "https://api.openai.com/v1/images/generations",
            vec![("size", json!("1024x1024"))],
            &["aspect_ratio"],
        ),
        (
            &HYPERBOLIC,
            "SDXL1.0-base",
            1024,
            768,
            "https://api.hyperbolic.xyz/v1/image/generation",
            vec![
                ("model_name", json!("SDXL1.0-base")),
                ("width", json!(1024)),
                ("height", json!(768)),
            ],
            &["model", "size"],
        ),
        (
            &HUGGINGFACE,
            "stabilityai/stable-diffusion-3-medium-diffusers",
            1024,
            768,
            "https://router.huggingface.co/hf-inference/models/stabilityai/stable-diffusion-3-medium-diffusers",
            vec![
                ("inputs", json!("a cat")),
                ("parameters", json!({"width": 1024, "height": 768})),
            ],
            &["prompt", "model", "size", "width"],
        ),
    ];
    for (dialect, model, w, h, uri, present, absent) in body_cases {
        let encoded = Images::new(OpenAIConfig::with_key(dialect, "k"), model)
            .encode(image_req(w, h), Mode::Unary)
            .expect("encodes");
        assert_eq!(encoded.request.uri().to_string(), uri);
        let body = json_body(&encoded.request);
        for (k, v) in present {
            assert_eq!(body[k], v, "{}: {k}", dialect.name);
        }
        for k in absent {
            assert!(
                body.get(*k).is_none(),
                "{}: unexpected {k} in {body}",
                dialect.name
            );
        }
    }

    let png: &[u8] = b"\x89PNG\r\n\x1a\n\xff\xd8not-json";
    for (dialect, model, reply, expected_bytes, raw_null) in [
        (
            &XAI,
            "grok-imagine-image-pro",
            br#"{"data":[{"b64_json":"aGk="}]}"# as &[u8],
            b"hi" as &[u8],
            false,
        ),
        (
            &HYPERBOLIC,
            "SDXL1.0-base",
            br#"{"images":[{"image":"aGk="}]}"#,
            b"hi",
            false,
        ),
        (&HUGGINGFACE, "black-forest-labs/FLUX.1-dev", png, png, true),
    ] {
        let response = crate::driver::Model::new(
            Images::new(OpenAIConfig::with_key(dialect, "k"), model),
            RecordingHttpClient::new(reply),
        )
        .call(image_req(1024, 768))
        .await
        .expect("decodes");
        assert_eq!(
            (response.image.as_slice(), response.provider.as_str()),
            (expected_bytes, dialect.name)
        );
        if raw_null {
            assert!(response.raw.is_null(), "{}", response.raw);
        }
    }

    let refused = Images::new(OpenAIConfig::with_key(&OPENAI, "key"), "gpt-image-1").encode(
        crate::image_generation::ImageGenerationRequest::new("a cat")
            .image(crate::message::Image::default()),
        Mode::Unary,
    );
    assert!(refused.is_err());
}

#[tokio::test]
async fn dialect_speech_bodies_and_replies_match_each_provider() {
    use crate::providers::openai::wire::HYPERBOLIC;
    use crate::providers::xai::DIALECT as XAI;
    use serde_json::json;

    let body_cases: [(&Dialect, &str, &str, &str, Vec<(&str, Value)>, &[&str]); 4] = [
        (
            &XAI,
            "tts-1",
            "nova",
            "https://api.x.ai/v1/tts",
            vec![
                ("voice_id", json!("nova")),
                ("text", json!("hello")),
                ("language", json!("en")),
            ],
            &["model"],
        ),
        (
            &XAI,
            "tts-1",
            "",
            "https://api.x.ai/v1/tts",
            vec![("voice_id", json!("eve"))],
            &[],
        ),
        (
            &OPENAI,
            "tts-1",
            "nova",
            "https://api.openai.com/v1/audio/speech",
            vec![
                ("voice", json!("nova")),
                ("input", json!("hello")),
                ("model", json!("tts-1")),
            ],
            &[],
        ),
        (
            &HYPERBOLIC,
            "EN",
            "EN-US",
            "https://api.hyperbolic.xyz/v1/audio/generation",
            vec![
                ("language", json!("EN")),
                ("speaker", json!("EN-US")),
                ("text", json!("hello")),
                ("speed", json!(1.0)),
            ],
            &["model", "voice"],
        ),
    ];
    for (dialect, model, voice, uri, present, absent) in body_cases {
        let encoded = Speech::new(OpenAIConfig::with_key(dialect, "k"), model)
            .encode(speech_req("hello", voice), Mode::Unary)
            .expect("encodes");
        assert_eq!(encoded.request.uri().to_string(), uri);
        let body = json_body(&encoded.request);
        for (k, v) in present {
            assert_eq!(body[k], v, "{}: {k}", dialect.name);
        }
        for k in absent {
            assert!(body.get(*k).is_none(), "{}: unexpected {k}", dialect.name);
        }
    }

    for (dialect, model, reply, expected) in [
        (
            &HYPERBOLIC,
            "EN",
            br#"{"audio":"aGk="}"# as &[u8],
            b"hi" as &[u8],
        ),
        (&OPENAI, "tts-1", b"ID3\x04raw-mp3", b"ID3\x04raw-mp3"),
    ] {
        let response = crate::driver::Model::new(
            Speech::new(OpenAIConfig::with_key(dialect, "k"), model),
            RecordingHttpClient::new(reply),
        )
        .call(speech_req("hello", "EN-US"))
        .await
        .expect("decodes");
        assert_eq!(
            (response.audio.as_slice(), response.provider.as_str()),
            (expected, dialect.name)
        );
    }
}

#[test]
fn azure_speech_carries_its_own_api_version() {
    let mut provider = OpenAIConfig::with_key(&AZURE, "k")
        .with_base_url("https://example.openai.azure.com")
        .with_api_version("2024-10-21");
    provider.audio_api_version = Some("2025-04-01-preview".to_owned());
    let speech = Speech::new(provider, "my-tts")
        .encode(speech_req("hi", "alloy"), Mode::Unary)
        .expect("encodes");
    assert_eq!(
        speech.request.uri().to_string(),
        "https://example.openai.azure.com/openai/deployments/my-tts/audio/speech?api-version=2025-04-01-preview"
    );
    let embeddings = Embeddings::new(
        OpenAIConfig::with_key(&AZURE, "k")
            .with_base_url("https://example.openai.azure.com")
            .with_api_version("2024-10-21"),
        "my-embed",
        None,
    )
    .encode(vec!["a".to_owned()], Mode::Unary)
    .expect("encodes");
    assert!(
        embeddings
            .request
            .uri()
            .to_string()
            .ends_with("?api-version=2024-10-21")
    );
}

// ── reranking ───────────────────────────────────────────────────────────

#[tokio::test]
async fn a_recorded_rerank_reply_folds_its_ranking() {
    let reply = r#"{"model":"bge-reranker-v2-m3","object":"list","usage":{"prompt_tokens":37,"total_tokens":37},"results":[{"index":2,"relevance_score":0.98},{"index":0,"relevance_score":0.41},{"index":1,"relevance_score":0.02}]}"#;
    let response = crate::driver::Model::new(
        Rerank::new(OpenAIConfig::with_key(&LLAMACPP, ""), "bge-reranker-v2-m3"),
        RecordingHttpClient::new(reply),
    )
    .call(crate::operation::RerankRequest {
        query: "which is about cats?".to_owned(),
        documents: vec![
            "dogs bark".into(),
            "the sky is blue".into(),
            "cats purr".into(),
        ],
    })
    .await
    .expect("the reply decodes");
    let ranked: Vec<_> = response
        .results
        .iter()
        .map(|r| (r.index, r.relevance_score))
        .collect();
    assert_eq!(ranked, [(2, 0.98), (0, 0.41), (1, 0.02)]);
    assert_eq!(
        (
            response.provider.as_str(),
            response.model.as_deref(),
            response.usage.input_tokens,
            response.usage.total_tokens
        ),
        ("llamacpp", Some("bge-reranker-v2-m3"), Some(37), Some(37))
    );
    assert!(response.results.iter().all(|r| r.document.is_none()));
}

#[test]
fn a_rerank_request_is_the_jina_shape() {
    let encoded = Rerank::new(OpenAIConfig::with_key(&LLAMACPP, ""), "bge-reranker-v2-m3")
        .with_top_n(2)
        .encode(
            crate::operation::RerankRequest {
                query: "q".into(),
                documents: vec!["a".into(), "b".into(), "c".into()],
            },
            Mode::Unary,
        )
        .expect("encodes");
    assert_eq!(
        encoded.request.uri().to_string(),
        "http://localhost:8080/v1/rerank"
    );
    assert_eq!(
        json_body(&encoded.request),
        serde_json::json!({"query": "q", "documents": ["a", "b", "c"], "model": "bge-reranker-v2-m3", "top_n": 2})
    );
    assert_eq!(
        Rerank::new(OpenAIConfig::with_key(&LLAMACPP, ""), "r")
            .describe()
            .capabilities
            .max_documents,
        1024
    );
}

/// The width a dialect's own table documents, and the field suppression that
/// comes with it.
///
/// `ndims()` is what a vector store sizes its index from. `rig_vector_stores::neo4j`
/// validates and creates its index from it. `rig-sqlite` sizes its table
/// from it. A model absent from every table reports 0 and builds an
/// index that cannot hold its own vectors. Doubleword's only embedding model
/// is absent from OpenAI's `text-embedding-*` table, which is why the
/// dialect has to carry its own.
#[test]
fn a_dialects_width_table_supplies_the_default_and_suppresses_the_field() {
    let unasked = Embeddings::new(
        OpenAIConfig::with_key(&DOUBLEWORD, "k"),
        QWEN3_EMBEDDING_8B,
        None,
    );
    assert_eq!(
        unasked.describe().capabilities.ndims,
        4_096,
        "the dialect's table is the only place this model's width is written down"
    );

    // Unasked, the model emits 4096, so the request names no width.
    let encoded = unasked
        .encode(documents(), Mode::Unary)
        .expect("the native width encodes");
    assert!(
        json_body(&encoded.request).get("dimensions").is_none(),
        "{}",
        json_body(&encoded.request)
    );

    // A width the caller names goes out as asked, the native one included.
    for ndims in [512, 4_096] {
        let encoded = Embeddings::new(
            OpenAIConfig::with_key(&DOUBLEWORD, "k"),
            QWEN3_EMBEDDING_8B,
            Some(ndims),
        )
        .encode(documents(), Mode::Unary)
        .expect("a width inside the documented range encodes");
        assert_eq!(
            json_body(&encoded.request)["dimensions"],
            serde_json::json!(ndims)
        );
    }

    // Mistral's fixed-width model is the same mechanism with a different
    // table: 1024 reported, and no `output_dimension` on the wire.
    let mistral = Embeddings::new(OpenAIConfig::with_key(&MISTRAL, "k"), MISTRAL_EMBED, None);
    assert_eq!(mistral.describe().capabilities.ndims, 1_024);
    let encoded = mistral
        .encode(documents(), Mode::Unary)
        .expect("the native width encodes");
    assert!(
        json_body(&encoded.request)
            .get("output_dimension")
            .is_none(),
        "{}",
        json_body(&encoded.request)
    );
}

/// Codestral Embed answers a request naming no width with
/// 1536-wide vectors, under both its ids, so that is the width a handle
/// naming none reports, and the request still names none. A caller who
/// names 1536 still sends it.
#[test]
fn codestral_embed_reports_the_width_it_returns_unasked() {
    for model in [CODESTRAL_EMBED, "codestral-embed-2505"] {
        let unasked = Embeddings::new(OpenAIConfig::with_key(&MISTRAL, "k"), model, None);
        assert_eq!(unasked.describe().capabilities.ndims, 1_536, "{model}");
        let encoded = unasked
            .encode(documents(), Mode::Unary)
            .expect("the native width encodes");
        let body = json_body(&encoded.request);
        assert!(body.get("output_dimension").is_none(), "{body}");

        let encoded = Embeddings::new(OpenAIConfig::with_key(&MISTRAL, "k"), model, Some(1_536))
            .encode(documents(), Mode::Unary)
            .expect("the native width encodes");
        let body = json_body(&encoded.request);
        assert_eq!(body["output_dimension"], serde_json::json!(1_536), "{body}");
    }
}

/// A width the dialect cannot honour is refused before the request is built.
///
/// Request-side, because the reply-side check cannot see it: Doubleword
/// answers an over-wide request `200` with a silently clamped 4096-wide
/// vector, so the disagreement never appears in the reply at all.
#[test]
fn an_unhonourable_width_is_refused_before_the_request_is_built() {
    fn refusal(dialect: &Dialect, model: &str, ndims: usize) -> String {
        let error: ProviderError =
            Embeddings::new(OpenAIConfig::with_key(dialect, "k"), model, Some(ndims))
                .encode(documents(), Mode::Unary)
                .expect_err("a width the dialect cannot honour must not reach the wire")
                .into();
        assert_eq!(error.kind(), ErrorKind::Request, "{error}");
        error.to_string()
    }

    // The two Doubleword refusals read differently, and both texts are the
    // provider's documented contract rather than prose.
    assert_eq!(
        refusal(&DOUBLEWORD, QWEN3_EMBEDDING_8B, 0),
        "RequestError: doubleword embeddings require `dimensions` to be greater than zero"
    );
    for over_or_under in [8_192, 31] {
        assert_eq!(
            refusal(&DOUBLEWORD, QWEN3_EMBEDDING_8B, over_or_under),
            "RequestError: doubleword embeddings require `dimensions` to be between 32 and 4096"
        );
    }

    // Mistral's ceiling, and its fixed-width model refusing the parameter
    // itself rather than a value.
    assert_eq!(
        refusal(&MISTRAL, CODESTRAL_EMBED, 3_073),
        "RequestError: mistral embeddings require `output_dimension` to be at most 3072 for \
         Codestral Embed"
    );
    assert_eq!(
        refusal(&MISTRAL, MISTRAL_EMBED, 512),
        "RequestError: mistral embeddings do not support the `output_dimension` parameter",
        "a fixed-width model has no width to request"
    );

    // rig polices only the range it has a table for. For a model the dialect
    // does not document, the caller's width is the only width there is: it
    // goes out unvalidated and the provider decides.
    let unknown = Embeddings::new(
        OpenAIConfig::with_key(&DOUBLEWORD, "k"),
        "Qwen/Qwen4-Unreleased",
        Some(8_192),
    );
    assert_eq!(unknown.describe().capabilities.ndims, 8_192);
    let encoded = unknown
        .encode(documents(), Mode::Unary)
        .expect("an undocumented model's width is not rig's to refuse");
    assert_eq!(
        json_body(&encoded.request)["dimensions"],
        serde_json::json!(8_192)
    );
}
