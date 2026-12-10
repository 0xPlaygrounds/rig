//! Benchmarks for Gemini gRPC-to-REST chunk transcoding (`rest_chunk`).

use std::collections::BTreeMap;

use divan::AllocProfiler;
use prost_types::{ListValue, Struct, Value as ProtoValue, value::Kind};
use rig_gemini_grpc::completion::rest_chunk;
use rig_gemini_grpc::proto::{
    Candidate, Content, FunctionCall, GenerateContentResponse, Modality, ModalityTokenCount, Part,
    UsageMetadata, candidate::FinishReason, part::Data,
};

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

fn or_exit<T, E: std::fmt::Display>(result: Result<T, E>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(err) => {
            eprintln!("bench failed ({what}): {err}");
            std::process::exit(1);
        }
    }
}

fn text_chunk(text: &str, finish: i32, usage: Option<UsageMetadata>) -> GenerateContentResponse {
    GenerateContentResponse {
        candidates: vec![Candidate {
            content: Some(Content {
                role: "model".to_owned(),
                parts: vec![Part {
                    data: Some(Data::Text(text.to_owned())),
                    ..Part::default()
                }],
            }),
            finish_reason: finish,
            index: Some(0),
            ..Candidate::default()
        }],
        usage_metadata: usage,
        model_version: "gemini-2.5-flash".to_owned(),
        response_id: "resp_bench_001".to_owned(),
        ..GenerateContentResponse::default()
    }
}

fn thought_chunk(text: &str, signature: Vec<u8>) -> GenerateContentResponse {
    GenerateContentResponse {
        candidates: vec![Candidate {
            content: Some(Content {
                role: "model".to_owned(),
                parts: vec![Part {
                    data: Some(Data::Text(text.to_owned())),
                    thought: true,
                    thought_signature: signature,
                    ..Part::default()
                }],
            }),
            index: Some(0),
            ..Candidate::default()
        }],
        model_version: "gemini-2.5-flash".to_owned(),
        response_id: "resp_bench_002".to_owned(),
        ..GenerateContentResponse::default()
    }
}

fn final_usage(thoughts: i32) -> UsageMetadata {
    UsageMetadata {
        prompt_token_count: 1200,
        candidates_token_count: 1000,
        total_token_count: 2200 + thoughts,
        cached_content_token_count: 600,
        prompt_tokens_details: vec![ModalityTokenCount {
            modality: Modality::Text as i32,
            token_count: 1200,
        }],
        candidates_tokens_details: vec![ModalityTokenCount {
            modality: Modality::Text as i32,
            token_count: 1000,
        }],
        thoughts_token_count: thoughts,
        ..UsageMetadata::default()
    }
}

fn tool_call_chunk(index: usize) -> GenerateContentResponse {
    let mut nested = BTreeMap::new();
    nested.insert(
        "path".to_owned(),
        ProtoValue {
            kind: Some(Kind::StringValue(format!("src/module_{index}.rs"))),
        },
    );
    nested.insert(
        "line".to_owned(),
        ProtoValue {
            kind: Some(Kind::NumberValue((index * 10 + 42) as f64)),
        },
    );
    nested.insert(
        "score".to_owned(),
        ProtoValue {
            kind: Some(Kind::NumberValue(0.875)),
        },
    );
    nested.insert(
        "recursive".to_owned(),
        ProtoValue {
            kind: Some(Kind::BoolValue(true)),
        },
    );
    nested.insert(
        "tags".to_owned(),
        ProtoValue {
            kind: Some(Kind::ListValue(ListValue {
                values: vec![
                    ProtoValue {
                        kind: Some(Kind::StringValue("perf".to_owned())),
                    },
                    ProtoValue {
                        kind: Some(Kind::NumberValue(3.0)),
                    },
                ],
            })),
        },
    );

    let mut args = BTreeMap::new();
    args.insert(
        "query".to_owned(),
        ProtoValue {
            kind: Some(Kind::StringValue("find hot allocations".to_owned())),
        },
    );
    args.insert(
        "limit".to_owned(),
        ProtoValue {
            kind: Some(Kind::NumberValue(25.0)),
        },
    );
    args.insert(
        "options".to_owned(),
        ProtoValue {
            kind: Some(Kind::StructValue(Struct { fields: nested })),
        },
    );

    GenerateContentResponse {
        candidates: vec![Candidate {
            content: Some(Content {
                role: "model".to_owned(),
                parts: vec![Part {
                    data: Some(Data::FunctionCall(FunctionCall {
                        name: "search_code".to_owned(),
                        id: format!("call_{index}"),
                        args: Some(Struct { fields: args }),
                    })),
                    ..Part::default()
                }],
            }),
            finish_reason: FinishReason::Stop as i32,
            index: Some(0),
            ..Candidate::default()
        }],
        usage_metadata: Some(final_usage(0)),
        model_version: "gemini-2.5-flash".to_owned(),
        response_id: "resp_bench_003".to_owned(),
        ..GenerateContentResponse::default()
    }
}

#[divan::bench(sample_count = 30)]
fn rest_chunk_stream_1000_text(bencher: divan::Bencher) {
    let mut chunks: Vec<GenerateContentResponse> = (0..999)
        .map(|i| {
            text_chunk(
                if i % 2 == 0 {
                    "token delta "
                } else {
                    "streaming reply "
                },
                0,
                None,
            )
        })
        .collect();
    chunks.push(text_chunk(
        "done.",
        FinishReason::Stop as i32,
        Some(final_usage(0)),
    ));

    bencher.bench_local(|| {
        let mut total_fields = 0usize;
        for chunk in &chunks {
            total_fields += or_exit(rest_chunk(chunk), "rest_chunk").0.len();
        }
        total_fields
    });
}

#[divan::bench(sample_count = 30)]
fn rest_chunk_reasoning_and_text_500x2(bencher: divan::Bencher) {
    let mut chunks = Vec::with_capacity(1000);
    for i in 0..500 {
        let sig = if i == 499 { vec![0xAB; 64] } else { Vec::new() };
        chunks.push(thought_chunk("step of reasoning ", sig));
    }
    for i in 0..499 {
        chunks.push(text_chunk(
            if i % 2 == 0 { "answer " } else { "text " },
            0,
            None,
        ));
    }
    chunks.push(text_chunk(
        "final.",
        FinishReason::Stop as i32,
        Some(final_usage(500)),
    ));

    bencher.bench_local(|| {
        let mut total_fields = 0usize;
        for chunk in &chunks {
            total_fields += or_exit(rest_chunk(chunk), "rest_chunk").0.len();
        }
        total_fields
    });
}

#[divan::bench(sample_count = 30)]
fn rest_chunk_tool_call_100(bencher: divan::Bencher) {
    let chunks: Vec<GenerateContentResponse> = (0..100).map(tool_call_chunk).collect();

    bencher.bench_local(|| {
        let mut total_fields = 0usize;
        for chunk in &chunks {
            total_fields += or_exit(rest_chunk(chunk), "rest_chunk").0.len();
        }
        total_fields
    });
}
