use super::*;
use crate::providers::gemini::completion::GEMINI_3_FLASH_PREVIEW;

fn transcription_request() -> transcription::TranscriptionRequest {
    transcription::TranscriptionRequest {
        data: b"audio bytes".to_vec(),
        filename: "audio.mp3".to_string(),
        content_type: None,
        language: None,
        prompt: None,
        temperature: None,
        additional_params: None,
    }
}

/// The bytes one transcription puts on the wire, pinned by
/// `crates/rig-cassette/fixtures/cassettes/gemini/transcription/transcription_smoke.yaml`: the path,
/// the empty query and the whole JSON document, down to the `null`
/// fields Gemini's request shape keeps. The cassette's `inlineData.data` is a
/// 32 KB mp3; this request's audio is [`transcription_request`]'s, so only
/// that one string differs.
#[test]
fn the_wire_encodes_the_recorded_generate_content_request() {
    let wire = Transcriptions {
        provider: crate::providers::gemini::GeminiConfig::new("test-key"),
        model: GEMINI_3_FLASH_PREVIEW.to_owned(),
    };

    let encoded = wire
        .encode(transcription_request(), Mode::Unary)
        .expect("the request encodes");

    let request = &encoded.request;
    assert_eq!(request.method().as_str(), "POST");
    assert_eq!(
        request.uri().path(),
        "/v1beta/models/gemini-3-flash-preview:generateContent"
    );
    assert_eq!(request.uri().query(), None);
    assert_eq!(
        request
            .headers()
            .get(http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("application/json")
    );
    assert_eq!(encoded.request_id_header, None);

    assert_eq!(
        crate::test_utils::json_body(request),
        serde_json::json!({
            "contents": [{
                "parts": [{
                    "inlineData": {
                        "data": "YXVkaW8gYnl0ZXM=",
                        "mimeType": "audio/mpeg"
                    },
                    "thought": false
                }],
                "role": "user"
            }],
            "generationConfig": {},
            "safetySettings": null,
            "systemInstruction": {
                "parts": [{ "text": TRANSCRIPTION_PREAMBLE, "thought": false }],
                "role": "model"
            },
            "toolConfig": null
        })
    );
}

/// `additional_params` become the generation config, so anything but an
/// object (or nothing) is refused before a request is sent.
#[test]
fn additional_params_that_are_not_an_object_are_refused() {
    let request = transcription::TranscriptionRequest {
        additional_params: Some(serde_json::json!([1])),
        ..transcription_request()
    };
    let error = transcription_body(request).expect_err("an array is no config");
    assert!(
        error.to_string().contains("should be an object, got [1]"),
        "{error}"
    );
}

/// The prompt goes beside the audio, and the output language joins the
/// system instruction.
#[test]
fn the_prompt_and_language_reach_the_wire() {
    let request = transcription::TranscriptionRequest {
        prompt: Some("Names: \"Rig\", café.".to_owned()),
        language: Some("fr".to_owned()),
        ..transcription_request()
    };
    let body: Value =
        serde_json::from_slice(&transcription_body(request).expect("the request encodes"))
            .expect("the body is JSON");

    assert_eq!(
        body.pointer("/contents/0/parts/1"),
        Some(&json!({ "text": "Names: \"Rig\", café.", "thought": false }))
    );
    assert_eq!(
        body.pointer("/systemInstruction/parts/1"),
        Some(&json!({ "text": "Use fr as the output language.", "thought": false }))
    );
}

#[test]
fn transcript_without_response_id_reports_none() {
    let reply = serde_json::json!({
        "candidates": [{"content": {"parts": [{"text": "hello"}]}}]
    });
    let transcript = transcript_of(&reply).expect("a transcript");
    assert_eq!(transcript.response_id, None);
}

/// The system instruction asks for a transcript. With no language set it
/// names no target, so it must not ask for a translation.
#[test]
fn the_instruction_asks_for_a_transcript_not_a_translation() {
    let body: Value = serde_json::from_slice(
        &transcription_body(transcription_request()).expect("the request encodes"),
    )
    .expect("the body is JSON");
    let instruction = body
        .pointer("/systemInstruction/parts/0/text")
        .and_then(Value::as_str)
        .expect("the instruction is text");

    assert!(instruction.starts_with("Transcribe "), "{instruction}");
    assert!(!instruction.contains("Translate"), "{instruction}");
}

#[test]
fn the_callers_content_type_outranks_the_filename() {
    let wire = Transcriptions {
        provider: crate::providers::gemini::GeminiConfig::new("test-key"),
        model: GEMINI_3_FLASH_PREVIEW.to_owned(),
    };
    for (content_type, filename, expected) in [
        (Some("audio/wav"), "audio.mp3", "audio/wav"),
        (Some("audio/ogg"), "file", "audio/ogg"),
        (None, "audio.mp3", "audio/mpeg"),
        (None, "file", "audio/mpeg"),
    ] {
        let mut request = transcription_request();
        request.content_type = content_type.map(str::to_owned);
        request.filename = filename.to_owned();
        let encoded = wire.encode(request, Mode::Unary).expect("encodes");
        let body = crate::test_utils::json_body(&encoded.request);
        let sent = &body["contents"][0]["parts"][0]["inlineData"]["mimeType"];
        assert_eq!(sent, expected, "{content_type:?} {filename}");
    }
}
