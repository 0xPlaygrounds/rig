use std::collections::BTreeMap;

use prost_types::{ListValue, Struct, Value as ProtoValue, value::Kind};

use super::{direct_response_to_map, encode_base64, to_rest, to_rest_dynamic};
use crate::proto::{
    Blob, Candidate, Content, FunctionCall, GenerateContentResponse, Modality, ModalityTokenCount,
    Part, PromptFeedback, UsageMetadata, candidate::FinishReason, part::Data,
};

fn assert_matches_dynamic(response: &GenerateContentResponse, expect_direct: bool) {
    let direct = direct_response_to_map(response);
    assert_eq!(
        direct.is_some(),
        expect_direct,
        "direct fast-path expectation mismatch"
    );
    let actual = to_rest(response);
    let expected = to_rest_dynamic(response);
    assert_eq!(actual.ok(), expected.ok());
}

#[test]
fn direct_serializer_matches_dynamic_across_streaming_payloads() {
    // 1. Empty default response.
    assert_matches_dynamic(&GenerateContentResponse::default(), true);

    // 2. Empty string inside `oneof data = Text("")` must still serialize `"text": ""`,
    //    `Some(0)` index and `Some("")` finishMessage must serialize because they are `optional`.
    assert_matches_dynamic(
        &GenerateContentResponse {
            candidates: vec![Candidate {
                content: Some(Content {
                    parts: vec![Part {
                        data: Some(Data::Text(String::new())),
                        ..Part::default()
                    }],
                    role: String::new(),
                }),
                finish_reason: 0,
                index: Some(0),
                finish_message: Some(String::new()),
                token_count: 0,
                ..Candidate::default()
            }],
            usage_metadata: Some(UsageMetadata::default()),
            ..GenerateContentResponse::default()
        },
        true,
    );

    // 3. Text, thought, thought_signature (lengths 1, 2, 3, 4), inline_data, known and unknown enums.
    for sig_len in [0usize, 1, 2, 3, 4, 65] {
        let sig: Vec<u8> = (0..sig_len).map(|i| (i * 37 + 11) as u8).collect();
        assert_matches_dynamic(
            &GenerateContentResponse {
                candidates: vec![Candidate {
                    content: Some(Content {
                        role: "model".to_owned(),
                        parts: vec![
                            Part {
                                data: Some(Data::Text("thinking...".to_owned())),
                                thought: true,
                                thought_signature: sig.clone(),
                                ..Part::default()
                            },
                            Part {
                                data: Some(Data::InlineData(Blob {
                                    mime_type: "image/png".to_owned(),
                                    data: sig,
                                })),
                                ..Part::default()
                            },
                        ],
                    }),
                    finish_reason: if sig_len == 4 {
                        999
                    } else {
                        FinishReason::Stop as i32
                    },
                    index: Some(1),
                    finish_message: Some("done".to_owned()),
                    token_count: 42,
                    ..Candidate::default()
                }],
                usage_metadata: Some(UsageMetadata {
                    prompt_token_count: 100,
                    candidates_token_count: 50,
                    total_token_count: 150,
                    cached_content_token_count: 20,
                    prompt_tokens_details: vec![
                        ModalityTokenCount {
                            modality: Modality::Text as i32,
                            token_count: 80,
                        },
                        ModalityTokenCount {
                            modality: 777,
                            token_count: 20,
                        },
                    ],
                    cache_tokens_details: vec![ModalityTokenCount {
                        modality: Modality::Audio as i32,
                        token_count: 20,
                    }],
                    candidates_tokens_details: vec![ModalityTokenCount {
                        modality: Modality::Text as i32,
                        token_count: 50,
                    }],
                    tool_use_prompt_token_count: 5,
                    tool_use_prompt_tokens_details: vec![ModalityTokenCount {
                        modality: Modality::Document as i32,
                        token_count: 5,
                    }],
                    thoughts_token_count: 12,
                }),
                model_version: "gemini-2.5-flash".to_owned(),
                response_id: "resp_1".to_owned(),
                ..GenerateContentResponse::default()
            },
            true,
        );
    }

    // 4. FunctionCall with nested Struct, whole floats, -0.0, fractional floats, null, bool, list.
    let mut fields = BTreeMap::new();
    fields.insert(
        "int_val".to_owned(),
        ProtoValue {
            kind: Some(Kind::NumberValue(42.0)),
        },
    );
    fields.insert(
        "neg_zero".to_owned(),
        ProtoValue {
            kind: Some(Kind::NumberValue(-0.0)),
        },
    );
    fields.insert(
        "frac".to_owned(),
        ProtoValue {
            kind: Some(Kind::NumberValue(3.25)),
        },
    );
    fields.insert(
        "null_val".to_owned(),
        ProtoValue {
            kind: Some(Kind::NullValue(0)),
        },
    );
    fields.insert("empty_val".to_owned(), ProtoValue { kind: None });
    fields.insert(
        "flag".to_owned(),
        ProtoValue {
            kind: Some(Kind::BoolValue(false)),
        },
    );
    fields.insert(
        "list".to_owned(),
        ProtoValue {
            kind: Some(Kind::ListValue(ListValue {
                values: vec![
                    ProtoValue {
                        kind: Some(Kind::StringValue("é 𝄞".to_owned())),
                    },
                    ProtoValue {
                        kind: Some(Kind::StructValue(Struct {
                            fields: BTreeMap::new(),
                        })),
                    },
                ],
            })),
        },
    );
    assert_matches_dynamic(
        &GenerateContentResponse {
            candidates: vec![Candidate {
                content: Some(Content {
                    role: "model".to_owned(),
                    parts: vec![
                        Part {
                            data: Some(Data::FunctionCall(FunctionCall {
                                name: "lookup".to_owned(),
                                id: "call_9".to_owned(),
                                args: Some(Struct { fields }),
                            })),
                            ..Part::default()
                        },
                        Part {
                            data: Some(Data::FunctionCall(FunctionCall {
                                name: "empty_args".to_owned(),
                                id: String::new(),
                                args: Some(Struct::default()),
                            })),
                            ..Part::default()
                        },
                    ],
                }),
                ..Candidate::default()
            }],
            ..GenerateContentResponse::default()
        },
        true,
    );

    // 5. Exotic fields fall back seamlessly to dynamic transcoding.
    assert_matches_dynamic(
        &GenerateContentResponse {
            prompt_feedback: Some(PromptFeedback {
                block_reason: 1,
                ..PromptFeedback::default()
            }),
            ..GenerateContentResponse::default()
        },
        false,
    );
}

#[test]
fn base64_matches_rfc4648_vectors() {
    assert_eq!(encode_base64(b""), "");
    assert_eq!(encode_base64(b"f"), "Zg==");
    assert_eq!(encode_base64(b"fo"), "Zm8=");
    assert_eq!(encode_base64(b"foo"), "Zm9v");
    assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
    assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
    assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
}
