//! Benchmarks for `rig-markdown` word wrapping and markdown rendering.
//!
//! `cargo bench -p rig-markdown --bench markdown`.

use ratatui_core::style::{Color, Style};
use ratatui_core::text::{Line, Span};
use rig_markdown::markdown::{Palette, Plain, has_table, render};
use rig_markdown::wrap::{wrap, wrap_all};

#[global_allocator]
static ALLOC: divan::AllocProfiler = divan::AllocProfiler::system();

fn main() {
    divan::main();
}

/// Realistic TUI screen lines: mix of short lines (do not wrap), long prose
/// paragraphs, bulleted list items, syntax-highlighted multi-span code lines,
/// and occasional Unicode/emoji lines.
fn screen_lines() -> Vec<Line<'static>> {
    let mut lines = Vec::with_capacity(200);
    let kw = Style::new().cyan().bold();
    let ident = Style::new();
    let lit = Style::new().green();
    let comment = Style::new().dark_gray();
    for i in 0..40 {
        // Short plain line (fits width 80).
        lines.push(Line::from(format!(
            "Section {i}: summary of verified changes"
        )));
        // Long plain prose line (wraps to 3 rows at width 80).
        lines.push(Line::from(
            "The streaming decoder parses each SSE frame once into a pre-sized map, \
             avoiding redundant discriminator scans and repeated map reallocation on \
             every incremental text delta.",
        ));
        // Bulleted hanging-indent line (wraps under text).
        lines.push(Line::from(format!(
            "  - Item {i}: verifies that wrapped continuation rows preserve the list \
             marker indentation and drop trailing whitespace cleanly across breaks."
        )));
        // Multi-span styled code line (fits width 80).
        lines.push(Line::from(vec![
            Span::styled("    fn ", kw),
            Span::styled(format!("process_chunk_{i}"), ident),
            Span::styled("(buf: &[u8]) -> ", ident),
            Span::styled("Result<usize>", kw),
            Span::styled(" { // fast path", comment),
        ]));
        // Multi-span long styled line (wraps across spans).
        lines.push(Line::from(vec![
            Span::styled("    let ", kw),
            Span::styled("message = ", ident),
            Span::styled(
                "\"Streaming frame classification avoids double parsing across all six provider wire families\"",
                lit,
            ),
            Span::styled("; // verified on recorded cassettes", comment),
        ]));
    }
    lines
}

fn unicode_lines() -> Vec<Line<'static>> {
    (0..50)
        .map(|i| {
            Line::from(format!(
                "• Résumé #{i}: café naïve 日本語のテキスト 👩‍💻 testing grapheme-safe wrapping across wide CJK and emoji clusters."
            ))
        })
        .collect()
}

fn reply_markdown() -> String {
    let mut doc = String::with_capacity(16 * 1024);
    doc.push_str("# Performance Analysis\n\n");
    for i in 0..15 {
        doc.push_str(&format!(
            "## Stage {i}: Request Encoding & Streaming\n\n\
             Each turn prepares **conversation history** and encodes `CompletionRequest` \
             bodies directly into a pre-sized buffer. See [the guide](https://example.com/{i}) \
             for details on *cache-prefix stability* and ~~legacy paths~~.\n\n\
             - First bullet with inline `code_span_{i}` and multiple words that wrap cleanly.\n\
             - Second bullet explaining how `FinalBody` splices pre-serialized JSON fields.\n\
             - Third bullet noting zero-copy replay of unchanged provider items.\n\n\
             > [!NOTE]\n\
             > Cache-prefix bytes stay identical across consecutive turns in the session.\n\n\
             ```rust\n\
             fn encode_turn_{i}(messages: &[Message], out: &mut Vec<u8>) -> usize {{\n\
                 let start = out.len();\n\
                 for msg in messages {{\n\
                     write_message(msg, out);\n\
                 }}\n\
                 out.len() - start\n\
             }}\n\
             ```\n\n"
        ));
    }
    doc.push_str(
        "## Benchmark Table\n\n\
         | Provider | Before (ms) | After (ms) | Speedup | Notes |\n\
         | --- | --- | --- | --- | --- |\n\
         | OpenAI Chat | 10.89 | 8.19 | 1.33x | Single-pass frame decode and pre-sized maps |\n\
         | Anthropic | 4.62 | 3.93 | 1.18x | Fast-path text_delta and thinking_delta reassembly |\n\
         | Gemini | 16.18 | 13.62 | 1.19x | In-place usageMetadata updates without subtree clones |\n\
         | Cohere | 8.88 | 6.47 | 1.37x | Direct in-place text append without temp maps |\n\
         | Ollama | 4.67 | 3.31 | 1.41x | Single-pass NDJSON decode and unchanged-field skip |\n\
         | Responses | 6.69 | 5.32 | 1.26x | Single-pass tagged-or-whole classification |\n",
    );
    doc
}

#[divan::bench(sample_count = 50)]
fn wrap_short_ascii(bencher: divan::Bencher) {
    let line = Line::from("    let result = compute_fingerprint(&block); // fast path");
    bencher.bench_local(|| wrap(&line, 80));
}

#[divan::bench(sample_count = 50)]
fn wrap_long_ascii(bencher: divan::Bencher) {
    let line = Line::from(
        "  - The streaming decoder parses each SSE frame once into a pre-sized map, \
         avoiding redundant discriminator scans and repeated map reallocation on every \
         incremental text delta across all six wire families.",
    );
    bencher.bench_local(|| wrap(&line, 80));
}

#[divan::bench(sample_count = 30)]
fn wrap_all_screen_200(bencher: divan::Bencher) {
    let lines = screen_lines();
    bencher.bench_local(|| wrap_all(&lines, 80));
}

#[divan::bench(sample_count = 30)]
fn wrap_all_unicode_50(bencher: divan::Bencher) {
    let lines = unicode_lines();
    bencher.bench_local(|| wrap_all(&lines, 60));
}

#[divan::bench(sample_count = 30)]
fn render_reply_80(bencher: divan::Bencher) {
    let doc = reply_markdown();
    let palette = Palette {
        code: Color::DarkGray,
        note: Color::Blue,
        tip: Color::Green,
        important: Color::Magenta,
        warning: Color::Yellow,
        caution: Color::Red,
        plain: false,
    };
    bencher.bench_local(|| render(&doc, &palette, Some(80), &Plain));
}

#[divan::bench(args = ["no_table", "with_table"], sample_count = 50)]
fn markdown_has_table(bencher: divan::Bencher, kind: &str) {
    let full = reply_markdown();
    let doc = if kind == "with_table" {
        full
    } else {
        full.split("## Benchmark Table")
            .next()
            .unwrap_or_default()
            .to_owned()
    };
    bencher.bench_local(|| has_table(&doc));
}
