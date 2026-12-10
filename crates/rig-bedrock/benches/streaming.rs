//! Bedrock Converse streaming decode and document reassembly benchmarks.
//!
//! Run with:
//! `cargo bench -p rig-bedrock --bench streaming`

use std::fmt::Display;

use divan::Bencher;
use rig_bedrock::completion::{ANTHROPIC_CLAUDE_SONNET_4_6, Converse, ConverseFrame};
use rig_core::test_utils::history::decode;
use rig_core::wire::Mode;
use serde_json::{Value, json};

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

fn or_exit<T, E: Display>(result: Result<T, E>, what: &str) -> T {
    result.unwrap_or_else(|err| {
        eprintln!("{what}: {err}");
        std::process::exit(1)
    })
}

fn event(value: Value) -> ConverseFrame {
    ConverseFrame::Event(value)
}

fn delta(index: usize, body: Value) -> ConverseFrame {
    event(json!({ "contentBlockDelta": { "contentBlockIndex": index, "delta": body } }))
}

fn start(index: usize, body: Value) -> ConverseFrame {
    event(json!({ "contentBlockStart": { "contentBlockIndex": index, "start": body } }))
}

fn stop(index: usize) -> ConverseFrame {
    event(json!({ "contentBlockStop": { "contentBlockIndex": index } }))
}

fn finish_frames(stop_reason: &str) -> [ConverseFrame; 2] {
    [
        event(json!({ "messageStop": { "stopReason": stop_reason } })),
        event(json!({
            "metadata": {
                "usage": { "inputTokens": 200, "outputTokens": 1000, "totalTokens": 1200 },
                "metrics": { "latencyMs": 42 },
            }
        })),
    ]
}

fn text_stream(tokens: usize) -> Vec<ConverseFrame> {
    let mut frames = Vec::with_capacity(tokens + 4);
    frames.push(event(json!({ "messageStart": { "role": "assistant" } })));
    for i in 0..tokens {
        frames.push(delta(0, json!({ "text": format!("word{i} ") })));
    }
    frames.push(stop(0));
    frames.extend(finish_frames("end_turn"));
    frames
}

fn reasoning_and_text_stream(tokens: usize) -> Vec<ConverseFrame> {
    let mut frames = Vec::with_capacity(tokens * 2 + 6);
    frames.push(event(json!({ "messageStart": { "role": "assistant" } })));
    for i in 0..tokens {
        frames.push(delta(
            0,
            json!({ "reasoningContent": { "text": format!("step{i} ") } }),
        ));
    }
    frames.push(delta(
        0,
        json!({ "reasoningContent": { "signature": "sig-abc123def456" } }),
    ));
    frames.push(stop(0));
    for i in 0..tokens {
        frames.push(delta(1, json!({ "text": format!("reply{i} ") })));
    }
    frames.push(stop(1));
    frames.extend(finish_frames("end_turn"));
    frames
}

fn tool_args_stream(chunks: usize) -> Vec<ConverseFrame> {
    let mut frames = Vec::with_capacity(chunks + 6);
    frames.push(event(json!({ "messageStart": { "role": "assistant" } })));
    frames.push(start(
        0,
        json!({ "toolUse": { "toolUseId": "tooluse_1", "name": "write_file" } }),
    ));
    frames.push(delta(
        0,
        json!({ "toolUse": { "input": "{\"content\":\"" } }),
    ));
    let body_chunk = "abcdefghij".repeat(6);
    for _ in 0..chunks {
        frames.push(delta(0, json!({ "toolUse": { "input": body_chunk } })));
    }
    frames.push(delta(0, json!({ "toolUse": { "input": "\"}" } })));
    frames.push(stop(0));
    frames.extend(finish_frames("tool_use"));
    frames
}

#[divan::bench]
fn stream_text_1000_tokens(bencher: Bencher<'_, '_>) {
    let wire = Converse::new(ANTHROPIC_CLAUDE_SONNET_4_6);
    let template = text_stream(1_000);
    bencher
        .with_inputs(|| template.clone())
        .bench_local_values(|frames| {
            let response = or_exit(decode(&wire, Mode::Streaming, frames), "decode text stream");
            divan::black_box(response.choice.len())
        });
}

#[divan::bench]
fn stream_reasoning_and_text_500x2(bencher: Bencher<'_, '_>) {
    let wire = Converse::new(ANTHROPIC_CLAUDE_SONNET_4_6);
    let template = reasoning_and_text_stream(500);
    bencher
        .with_inputs(|| template.clone())
        .bench_local_values(|frames| {
            let response = or_exit(
                decode(&wire, Mode::Streaming, frames),
                "decode reasoning+text stream",
            );
            divan::black_box(response.choice.len())
        });
}

#[divan::bench]
fn stream_tool_args_30k(bencher: Bencher<'_, '_>) {
    let wire = Converse::new(ANTHROPIC_CLAUDE_SONNET_4_6);
    let template = tool_args_stream(500);
    bencher
        .with_inputs(|| template.clone())
        .bench_local_values(|frames| {
            let response = or_exit(decode(&wire, Mode::Streaming, frames), "decode tool stream");
            divan::black_box(response.choice.len())
        });
}
