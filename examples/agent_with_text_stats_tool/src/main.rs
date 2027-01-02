//! Demonstrates a Rig tool that runs entirely locally: the agent can ask
//! for exact text statistics (words, characters, sentences, estimated
//! reading time) instead of guessing them.
//!
//! Counting is a pure function, so it is unit-tested below without any
//! network or model call. Requires `OPENAI_API_KEY` for the model call.

use anyhow::Result;
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::{DynamicTool, ToolExecutionError};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TextStatsArgs {
    /// The text to measure.
    text: String,
}

/// Count words, characters, sentences and estimate reading time at
/// 200 words per minute. Pure and deterministic, so the model gets exact
/// numbers it could not reliably produce itself.
fn text_stats(text: &str) -> String {
    let words = text.split_whitespace().count();
    let characters = text.chars().count();
    let sentences = text
        .chars()
        .filter(|c| matches!(c, '.' | '!' | '?'))
        .count();
    let reading_seconds = (words as f64 / 200.0 * 60.0).ceil() as u64;
    format!(
        "{words} words, {characters} characters, {sentences} sentences, \
         about {reading_seconds} seconds to read aloud"
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct(
            "You help users measure text. Use the text_stats tool before \
             answering, and report only the numbers it returns.",
        )
        .tools([DynamicTool::typed(
            "text_stats",
            "Count words, characters and sentences in a text and estimate \
             reading time. Runs locally; no network involved.",
            |args: TextStatsArgs| async move {
                if args.text.trim().is_empty() {
                    Err(ToolExecutionError::invalid_args("text must not be empty"))
                } else {
                    Ok(text_stats(&args.text))
                }
            },
        )?])
        .max_tokens(1024)
        .max_turns(3)
        .prompt(
            "How long is this paragraph? \"Rig is a library for building \
             LLM applications in Rust. It provides a common interface over \
             many model providers. Tools let an agent call your own code.\"",
        )
        .await?;
    println!("{response}");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::text_stats;

    #[test]
    fn counts_words_characters_and_sentences() {
        let stats = text_stats("Hello world. Rig is fun!");
        assert!(stats.starts_with("5 words, 24 characters, 2 sentences"));
    }

    #[test]
    fn handles_text_without_sentence_punctuation() {
        let stats = text_stats("just three words");
        assert!(stats.starts_with("3 words, 16 characters, 0 sentences"));
    }

    #[test]
    fn estimates_reading_time_at_200_words_per_minute() {
        let text = "word ".repeat(200);
        let stats = text_stats(text.trim());
        assert!(stats.contains("about 60 seconds"));
    }

    #[test]
    fn counts_unicode_characters_not_bytes() {
        let stats = text_stats("héllo");
        assert!(stats.starts_with("1 words, 5 characters"));
    }
}
