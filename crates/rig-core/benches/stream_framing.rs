//! Throughput, latency, and allocation benchmark for `rig-http` SSE/NDJSON
//! framing and `rig-core` provider stream classification (OpenAI Chat,
//! OpenAI Responses, Anthropic Messages, Gemini) across 200 streamed chunks.
//!
//! `cargo bench --locked -p rig-core --bench stream_framing`.

#![allow(clippy::expect_used, clippy::indexing_slicing)]

use divan::{AllocProfiler, Bencher, black_box};
use rig_core::http_client::framing::{Framing, NdjsonFramer, SseFramer, WireFrame};
use rig_core::providers::anthropic::AnthropicConfig;
use rig_core::providers::anthropic::streaming::MessagesDecoder;
use rig_core::providers::gemini::streaming::GenerateContentDecoder;
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::responses_api::streaming::ResponsesDecoder;
use rig_core::providers::openai::wire::ChatDecoder;
use rig_core::wire::{Decoder, WireEvent};

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

const CHUNKS: usize = 200;

fn openai_chat_sse_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(CHUNKS * 220);
    for i in 0..CHUNKS {
        out.extend_from_slice(
            format!(
                "data: {{\"id\":\"chatcmpl-bench\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"gpt-5.4\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"token{i} \"}},\"finish_reason\":null}}]}}\n\n"
            )
            .as_bytes(),
        );
    }
    out.extend_from_slice(b"data: [DONE]\n\n");
    out
}

fn ollama_ndjson_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(CHUNKS * 160);
    for i in 0..CHUNKS {
        out.extend_from_slice(
            format!(
                "{{\"model\":\"llama3.2\",\"created_at\":\"2026-01-01T00:00:00Z\",\"message\":{{\"role\":\"assistant\",\"content\":\"token{i} \"}},\"done\":false}}\n"
            )
            .as_bytes(),
        );
    }
    out
}

fn openai_chat_frames() -> Vec<String> {
    (0..CHUNKS)
        .map(|i| {
            format!(
                r#"{{"id":"chatcmpl-bench","object":"chat.completion.chunk","created":1700000000,"model":"gpt-5.4","choices":[{{"index":0,"delta":{{"content":"token{i} "}},"finish_reason":null}}]}}"#
            )
        })
        .collect()
}

fn anthropic_frames() -> Vec<String> {
    (0..CHUNKS)
        .map(|i| {
            format!(
                r#"{{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"token{i} "}}}}"#
            )
        })
        .collect()
}

fn responses_frames() -> Vec<String> {
    (0..CHUNKS)
        .map(|i| {
            format!(
                r#"{{"type":"response.output_text.delta","sequence_number":{i},"item_id":"msg_1","output_index":0,"content_index":0,"delta":"token{i} "}}"#
            )
        })
        .collect()
}

fn gemini_frames() -> Vec<String> {
    (0..CHUNKS)
        .map(|i| {
            format!(
                r#"{{"candidates":[{{"content":{{"parts":[{{"text":"token{i} "}}],"role":"model"}},"index":0}}],"usageMetadata":{{"promptTokenCount":12,"candidatesTokenCount":{i},"totalTokenCount":{}}},"modelVersion":"gemini-2.5-flash","responseId":"resp_1"}}"#,
                12 + i
            )
        })
        .collect()
}

#[divan::bench]
fn sse_framer_200_events_4kb_chunks(bencher: Bencher) {
    let payload = openai_chat_sse_bytes();
    bencher.bench_local(|| {
        let mut framer = SseFramer::new();
        let mut count = 0usize;
        for chunk in payload.chunks(4096) {
            for ev in framer.push(chunk) {
                let ev = ev.expect("sse");
                count += ev.data.len();
            }
        }
        black_box(count)
    });
}

#[divan::bench]
fn sse_split_200_events_whole(bencher: Bencher) {
    let payload = openai_chat_sse_bytes();
    bencher.bench_local(|| {
        let frames = Framing::Sse.split(&payload);
        black_box(frames.len())
    });
}

#[divan::bench]
fn ndjson_framer_200_lines_4kb_chunks(bencher: Bencher) {
    let payload = ollama_ndjson_bytes();
    bencher.bench_local(|| {
        let mut framer = NdjsonFramer::new();
        let mut count = 0usize;
        for chunk in payload.chunks(4096) {
            for line in framer.push(chunk) {
                let line = line.expect("ndjson");
                count += line.len();
            }
        }
        black_box(count)
    });
}

#[divan::bench]
fn classify_openai_chat_200_chunks(bencher: Bencher) {
    let frames = openai_chat_frames();
    let decoder = ChatDecoder::new(OpenAIConfig::new("k").dialect.quirks);
    bencher.bench_local(|| {
        let mut count = 0usize;
        for frame in &frames {
            let ev = decoder.classify(WireFrame::Text(frame.clone()));
            if matches!(ev, WireEvent::Known(_)) {
                count += 1;
            }
            black_box(ev);
        }
        black_box(count)
    });
}

#[divan::bench]
fn classify_anthropic_200_chunks(bencher: Bencher) {
    let frames = anthropic_frames();
    let decoder = MessagesDecoder::new(AnthropicConfig::new("k").dialect.quirks);
    bencher.bench_local(|| {
        let mut count = 0usize;
        for frame in &frames {
            let ev = decoder.classify(WireFrame::Text(frame.clone()));
            if matches!(ev, WireEvent::Known(_)) {
                count += 1;
            }
            black_box(ev);
        }
        black_box(count)
    });
}

#[divan::bench]
fn classify_openai_responses_200_chunks(bencher: Bencher) {
    let frames = responses_frames();
    let decoder = ResponsesDecoder::new();
    bencher.bench_local(|| {
        let mut count = 0usize;
        for frame in &frames {
            let ev = decoder.classify(WireFrame::Text(frame.clone()));
            if matches!(ev, WireEvent::Known(_)) {
                count += 1;
            }
            black_box(ev);
        }
        black_box(count)
    });
}

#[divan::bench]
fn classify_gemini_200_chunks(bencher: Bencher) {
    let frames = gemini_frames();
    let decoder = GenerateContentDecoder::default();
    bencher.bench_local(|| {
        let mut count = 0usize;
        for frame in &frames {
            let ev = Decoder::<rig_core::operation::Completion>::classify(
                &decoder,
                WireFrame::Text(frame.clone()),
            );
            if matches!(ev, WireEvent::Known(_)) {
                count += 1;
            }
            black_box(ev);
        }
        black_box(count)
    });
}
