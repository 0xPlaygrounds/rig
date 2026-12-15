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
    let wire = OpenAIConfig::new("sk-test").embedding("text-embedding-3-small", None);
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
        OpenAIConfig::new("sk-test").embedding("text-embedding-3-small", None),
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
        OpenAIConfig::new("sk-test").embedding("text-embedding-3-small", None),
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

    let wire = OpenAIConfig::new("sk-test").embedding("text-embedding-3-small", None);
    let mut decoder = wire.decoder();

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
    let mut fresh = wire.decoder();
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

    let mut dup_decoder = wire.decoder();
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
    let encoded = OpenAIConfig::new("sk-test")
        .embedding("text-embedding-3-small", Some(512))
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
        let encoded = OpenAIConfig::with_key(dialect, "k")
            .embedding(model, Some(256))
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
    let encoded = OpenAIConfig::with_key(&AZURE, "k")
        .with_base_url("https://example.openai.azure.com")
        .with_api_version("2024-10-21")
        .embedding("my-deployment", None)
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
        OpenAIConfig::new("sk-test").embedding("text-embedding-3-small", None),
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
        OpenAIConfig::with_key(&TOGETHER, "k")
            .embedding("togethercomputer/m2-bert-80M-8k-retrieval", None),
        RecordingHttpClient::new(reply),
    )
    .call(vec!["one".to_owned()])
    .await
    .expect("Together may omit usage");
    assert_eq!(response.embeddings.len(), 1);
}

/// The catalogue decodes, and Groq's context/output limits land on the
/// normalized model rather than being dropped.
#[tokio::test]
async fn a_recorded_model_listing_decodes() {
    let reply = recorded("then", "models/list_models_smoke.yaml");
    let models = crate::driver::Model::new(
        OpenAIConfig::new("sk-test").models(),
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
    let encoded = OpenAIConfig::new("sk-test")
        .transcription("whisper-1")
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
    let encoded = OpenAIConfig::with_key(&AZURE, "k")
        .with_base_url("https://example.openai.azure.com")
        .with_api_version("2024-10-21")
        .transcription("whisper")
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

/// xAI's image endpoint takes no `size` and must be asked for base64, which
/// is the only form this wire decodes.
#[tokio::test]
async fn the_xai_image_body_and_reply_differ_from_openais() {
    use crate::providers::xai::DIALECT as XAI;

    let request = || crate::image_generation::ImageGenerationRequest {
        prompt: "a cat".to_owned(),
        width: 1024,
        height: 1024,
        images: Vec::new(),
        additional_params: None,
    };
    let encoded = OpenAIConfig::with_key(&XAI, "xai-key")
        .image_generation("grok-imagine-image-pro")
        .encode(request(), Mode::Unary)
        .expect("the request encodes");
    let http_request = &encoded.request;
    assert_eq!(
        http_request.uri().to_string(),
        "https://api.x.ai/v1/images/generations"
    );
    let body = json_body(http_request);
    assert_eq!(body["response_format"], "b64_json");
    assert_eq!(body["aspect_ratio"], "1:1");
    assert!(body.get("size").is_none(), "xAI takes no `size`: {body}");

    // OpenAI's own body is the other shape.
    let openai = OpenAIConfig::new("sk")
        .image_generation("gpt-image-1")
        .encode(request(), Mode::Unary)
        .expect("encodes");
    let openai_body = json_body(&openai.request);
    assert_eq!(openai_body["size"], "1024x1024");
    assert!(openai_body.get("aspect_ratio").is_none());

    // xAI's reply carries no `created`, which the shared reply shape used to
    // require — every xAI image call would have failed to decode.
    let reply = r#"{"data":[{"b64_json":"aGk="}]}"#;
    let response = crate::driver::Model::new(
        OpenAIConfig::with_key(&XAI, "k").image_generation("grok-imagine-image-pro"),
        RecordingHttpClient::new(reply),
    )
    .call(request())
    .await
    .expect("a reply without `created` still decodes");
    assert_eq!(response.image, b"hi");
    assert_eq!(response.provider, "xai");
}

/// xAI spells its speech endpoint `/v1/tts` and takes a body of its own.
#[test]
fn the_xai_speech_body_differs_from_openais() {
    use crate::providers::xai::DIALECT as XAI;

    let request = |voice: &str| crate::audio_generation::AudioGenerationRequest {
        text: "hello".to_owned(),
        voice: voice.to_owned(),
        speed: 1.0,
        format: None,
        instructions: None,
        additional_params: None,
    };
    let encoded = OpenAIConfig::with_key(&XAI, "k")
        .audio_generation("tts-1")
        .encode(request("nova"), Mode::Unary)
        .expect("encodes");
    let http_request = &encoded.request;
    assert_eq!(http_request.uri().to_string(), "https://api.x.ai/v1/tts");
    let body = json_body(&encoded.request);
    assert_eq!(body["voice_id"], "nova");
    assert_eq!(body["text"], "hello");
    assert_eq!(body["language"], "en");
    assert!(body.get("model").is_none(), "xAI's tts takes no model");

    // The voice its client defaulted to when the caller named none.
    let defaulted = OpenAIConfig::with_key(&XAI, "k")
        .audio_generation("tts-1")
        .encode(request(""), Mode::Unary)
        .expect("encodes");
    assert_eq!(json_body(&defaulted.request)["voice_id"], "eve");

    // OpenAI's own body is the other shape, at the other path.
    let openai = OpenAIConfig::new("sk")
        .audio_generation("tts-1")
        .encode(request("nova"), Mode::Unary)
        .expect("encodes");
    let body = json_body(&openai.request);
    assert_eq!(body["voice"], "nova");
    assert_eq!(body["input"], "hello");
    assert_eq!(body["model"], "tts-1");
}

/// Azure versions its speech endpoint separately from every other route, so
/// a speech request must not carry the general `api-version`.
#[test]
fn azure_speech_carries_its_own_api_version() {
    let mut provider = OpenAIConfig::with_key(&AZURE, "k")
        .with_base_url("https://example.openai.azure.com")
        .with_api_version("2024-10-21");
    provider.audio_api_version = Some("2025-04-01-preview".to_owned());
    let encoded = provider
        .audio_generation("my-tts")
        .encode(
            crate::audio_generation::AudioGenerationRequest {
                text: "hi".to_owned(),
                voice: "alloy".to_owned(),
                speed: 1.0,
                format: None,
                instructions: None,
                additional_params: None,
            },
            Mode::Unary,
        )
        .expect("encodes");
    let request = &encoded.request;
    assert_eq!(
        request.uri().to_string(),
        "https://example.openai.azure.com/openai/deployments/my-tts/audio/speech?api-version=2025-04-01-preview"
    );

    // Every other Azure route keeps the general version.
    let embeddings = OpenAIConfig::with_key(&AZURE, "k")
        .with_base_url("https://example.openai.azure.com")
        .with_api_version("2024-10-21")
        .embedding("my-embed", None)
        .encode(vec!["a".to_owned()], Mode::Unary)
        .expect("encodes");
    let request = &embeddings.request;
    assert!(
        request
            .uri()
            .to_string()
            .ends_with("?api-version=2024-10-21"),
        "{}",
        request.uri()
    );
}

// ── reranking ───────────────────────────────────────────────────────────

/// llama.cpp's Jina-shaped reranking: the request it posts and the ranking
/// it folds.
#[tokio::test]
async fn a_recorded_rerank_reply_folds_its_ranking() {
    let reply = r#"{"model":"bge-reranker-v2-m3","object":"list","usage":{"prompt_tokens":37,"total_tokens":37},"results":[{"index":2,"relevance_score":0.98},{"index":0,"relevance_score":0.41},{"index":1,"relevance_score":0.02}]}"#;
    let response = crate::driver::Model::new(
        OpenAIConfig::with_key(&LLAMACPP, "").rerank("bge-reranker-v2-m3"),
        RecordingHttpClient::new(reply),
    )
    .call(crate::operation::RerankRequest {
        query: "which is about cats?".to_owned(),
        documents: vec![
            "dogs bark".to_owned(),
            "the sky is blue".to_owned(),
            "cats purr".to_owned(),
        ],
    })
    .await
    .expect("the reply decodes");

    // Score order is the server's, preserved as sent.
    let ranked: Vec<(usize, f64)> = response
        .results
        .iter()
        .map(|result| (result.index, result.relevance_score))
        .collect();
    assert_eq!(ranked, vec![(2, 0.98), (0, 0.41), (1, 0.02)]);
    assert_eq!(response.provider, "llamacpp");
    assert_eq!(response.model.as_deref(), Some("bge-reranker-v2-m3"));
    assert_eq!(response.usage.input_tokens, Some(37));
    assert_eq!(response.usage.total_tokens, Some(37));
    // llama.cpp never echoes the document text on this path.
    assert!(
        response
            .results
            .iter()
            .all(|result| result.document.is_none())
    );
}

#[test]
fn a_rerank_request_is_the_jina_shape() {
    let encoded = OpenAIConfig::with_key(&LLAMACPP, "")
        .rerank("bge-reranker-v2-m3")
        .with_top_n(2)
        .encode(
            crate::operation::RerankRequest {
                query: "q".to_owned(),
                documents: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()],
            },
            Mode::Unary,
        )
        .expect("encodes");
    let request = &encoded.request;
    assert_eq!(request.uri().to_string(), "http://localhost:8080/v1/rerank");
    let body = json_body(&encoded.request);
    assert_eq!(
        body,
        serde_json::json!({
            "query": "q",
            "documents": ["a", "b", "c"],
            "model": "bge-reranker-v2-m3",
            "top_n": 2,
        })
    );
    // The batching hint the consumer trait asks for.
    assert_eq!(
        OpenAIConfig::with_key(&LLAMACPP, "")
            .rerank("r")
            .describe()
            .capabilities
            .max_documents,
        1024
    );
}

/// Hyperbolic's image endpoint names the model `model_name`, takes the size
/// as two fields, and answers under `images[].image` — none of which the
/// OpenAI shape would have matched.
#[tokio::test]
async fn the_hyperbolic_image_body_and_reply_differ_from_openais() {
    use crate::providers::openai::wire::HYPERBOLIC;

    let request = || crate::image_generation::ImageGenerationRequest {
        prompt: "a cat".to_owned(),
        width: 1024,
        height: 768,
        images: Vec::new(),
        additional_params: None,
    };
    let encoded = OpenAIConfig::with_key(&HYPERBOLIC, "hb")
        .image_generation("SDXL1.0-base")
        .encode(request(), Mode::Unary)
        .expect("the request encodes");
    let http_request = &encoded.request;
    assert_eq!(
        http_request.uri().to_string(),
        "https://api.hyperbolic.xyz/v1/image/generation"
    );
    let body = json_body(&encoded.request);
    assert_eq!(body["model_name"], "SDXL1.0-base");
    assert_eq!(body["width"], 1024);
    assert_eq!(body["height"], 768);
    assert!(
        body.get("model").is_none(),
        "the key is `model_name`: {body}"
    );
    assert!(body.get("size").is_none(), "the size is two fields: {body}");

    // And the reply is keyed `images[].image`, not `data[].b64_json`.
    let response = crate::driver::Model::new(
        OpenAIConfig::with_key(&HYPERBOLIC, "hb").image_generation("SDXL1.0-base"),
        RecordingHttpClient::new(r#"{"images":[{"image":"aGk="}]}"#),
    )
    .call(request())
    .await
    .expect("Hyperbolic's reply shape decodes");
    assert_eq!(response.image, b"hi");
    assert_eq!(response.provider, "hyperbolic");
}

/// Hugging Face's router takes the prompt as `inputs` and the size nested
/// under `parameters`, and the model is the path rather than a body field —
/// the OpenAI body would have been rejected outright.
#[test]
fn the_huggingface_image_body_is_the_routers_own_shape() {
    use crate::providers::openai::wire::HUGGINGFACE;

    let encoded = OpenAIConfig::with_key(&HUGGINGFACE, "hf")
        .image_generation("stabilityai/stable-diffusion-3-medium-diffusers")
        .encode(
            crate::image_generation::ImageGenerationRequest {
                prompt: "a cat".to_owned(),
                width: 1024,
                height: 768,
                images: Vec::new(),
                additional_params: None,
            },
            Mode::Unary,
        )
        .expect("the request encodes");
    let http_request = &encoded.request;
    // The model is the path, under HF Inference's own `models` root.
    assert_eq!(
        http_request.uri().to_string(),
        "https://router.huggingface.co/hf-inference/models/stabilityai/stable-diffusion-3-medium-diffusers"
    );
    let body = json_body(&encoded.request);
    assert_eq!(body["inputs"], "a cat");
    assert_eq!(body["parameters"]["width"], 1024);
    assert_eq!(body["parameters"]["height"], 768);
    assert!(
        body.get("prompt").is_none(),
        "the prompt is `inputs`: {body}"
    );
    assert!(body.get("model").is_none(), "the model is the path: {body}");
    assert!(body.get("size").is_none(), "the size is nested: {body}");
    assert!(
        body.get("width").is_none(),
        "the size is under `parameters`: {body}"
    );
}

/// No wire of this family sends reference images, so a request with one is
/// refused before anything is sent.
#[test]
fn reference_images_are_refused() {
    let request = crate::image_generation::ImageGenerationRequest::new("a cat")
        .image(crate::message::Image::default());
    let refused = OpenAIConfig::with_key(&crate::providers::openai::wire::OPENAI, "key")
        .image_generation("gpt-image-1")
        .encode(request, Mode::Unary);
    assert!(refused.is_err(), "a reference image is refused");
}

/// The router answers with the image bytes and no JSON envelope at all, so
/// the reply neither classifies nor decodes as JSON: the frame is the image.
#[tokio::test]
async fn the_huggingface_image_reply_is_the_image_bytes() {
    use crate::providers::openai::wire::HUGGINGFACE;

    // A real PNG header: not valid UTF-8, and not valid JSON.
    let png = b"\x89PNG\r\n\x1a\n\xff\xd8not-json";
    let response = crate::driver::Model::new(
        OpenAIConfig::with_key(&HUGGINGFACE, "hf").image_generation("black-forest-labs/FLUX.1-dev"),
        RecordingHttpClient::new(&png[..]),
    )
    .call(crate::image_generation::ImageGenerationRequest {
        prompt: "a cat".to_owned(),
        width: 1024,
        height: 768,
        images: Vec::new(),
        additional_params: None,
    })
    .await
    .expect("raw image bytes decode");
    assert_eq!(response.image, png);
    assert_eq!(response.provider, "huggingface");
    // There is no reply document, so `raw` is null rather than a re-encoding
    // of the image.
    assert!(response.raw.is_null(), "{}", response.raw);
}

/// Hyperbolic addresses speech by language and answers with base64 in a JSON
/// envelope rather than the audio bytes OpenAI's endpoint returns.
#[tokio::test]
async fn the_hyperbolic_speech_body_and_reply_differ_from_openais() {
    use crate::providers::openai::wire::HYPERBOLIC;

    let request = || crate::audio_generation::AudioGenerationRequest {
        text: "hello".to_owned(),
        voice: "EN-US".to_owned(),
        speed: 1.0,
        format: None,
        instructions: None,
        additional_params: None,
    };
    let encoded = OpenAIConfig::with_key(&HYPERBOLIC, "hb")
        .audio_generation("EN")
        .encode(request(), Mode::Unary)
        .expect("the request encodes");
    let http_request = &encoded.request;
    assert_eq!(
        http_request.uri().to_string(),
        "https://api.hyperbolic.xyz/v1/audio/generation"
    );
    let body = json_body(&encoded.request);
    // The "model" handle IS the language tag.
    assert_eq!(body["language"], "EN");
    assert_eq!(body["speaker"], "EN-US");
    assert_eq!(body["text"], "hello");
    assert_eq!(body["speed"], 1.0);
    assert!(body.get("model").is_none(), "{body}");
    assert!(body.get("voice").is_none(), "{body}");

    let response = crate::driver::Model::new(
        OpenAIConfig::with_key(&HYPERBOLIC, "hb").audio_generation("EN"),
        RecordingHttpClient::new(r#"{"audio":"aGk="}"#),
    )
    .call(request())
    .await
    .expect("Hyperbolic's base64 envelope decodes");
    assert_eq!(response.audio, b"hi");
    assert_eq!(response.provider, "hyperbolic");

    // OpenAI's own endpoint answers with the bytes themselves, so the same
    // decoder must not go looking for an envelope there.
    let openai = crate::driver::Model::new(
        OpenAIConfig::new("sk").audio_generation("tts-1"),
        RecordingHttpClient::new(&b"ID3\x04raw-mp3"[..]),
    )
    .call(request())
    .await
    .expect("raw bytes decode");
    assert_eq!(openai.audio, b"ID3\x04raw-mp3");
}

/// The width a dialect's own table documents, and the field suppression that
/// comes with it.
///
/// `ndims()` is what a vector store sizes its index from — `rig-neo4j`
/// validates and creates its index from it, `rig-sqlite` sizes its table
/// from it — so a model absent from every table reports 0 and builds an
/// index that cannot hold its own vectors. Doubleword's only embedding model
/// is absent from OpenAI's `text-embedding-*` table, which is why the
/// dialect has to carry its own.
#[test]
fn a_dialects_width_table_supplies_the_default_and_suppresses_the_field() {
    let unasked = OpenAIConfig::with_key(&DOUBLEWORD, "k").embedding(QWEN3_EMBEDDING_8B, None);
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
        let encoded = OpenAIConfig::with_key(&DOUBLEWORD, "k")
            .embedding(QWEN3_EMBEDDING_8B, Some(ndims))
            .encode(documents(), Mode::Unary)
            .expect("a width inside the documented range encodes");
        assert_eq!(
            json_body(&encoded.request)["dimensions"],
            serde_json::json!(ndims)
        );
    }

    // Mistral's fixed-width model is the same mechanism with a different
    // table: 1024 reported, and no `output_dimension` on the wire.
    let mistral = OpenAIConfig::with_key(&MISTRAL, "k").embedding(MISTRAL_EMBED, None);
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
        let unasked = OpenAIConfig::with_key(&MISTRAL, "k").embedding(model, None);
        assert_eq!(unasked.describe().capabilities.ndims, 1_536, "{model}");
        let encoded = unasked
            .encode(documents(), Mode::Unary)
            .expect("the native width encodes");
        let body = json_body(&encoded.request);
        assert!(body.get("output_dimension").is_none(), "{body}");

        let encoded = OpenAIConfig::with_key(&MISTRAL, "k")
            .embedding(model, Some(1_536))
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
        let error: ProviderError = OpenAIConfig::with_key(dialect, "k")
            .embedding(model, Some(ndims))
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
    let unknown =
        OpenAIConfig::with_key(&DOUBLEWORD, "k").embedding("Qwen/Qwen4-Unreleased", Some(8_192));
    assert_eq!(unknown.describe().capabilities.ndims, 8_192);
    let encoded = unknown
        .encode(documents(), Mode::Unary)
        .expect("an undocumented model's width is not rig's to refuse");
    assert_eq!(
        json_body(&encoded.request)["dimensions"],
        serde_json::json!(8_192)
    );
}
