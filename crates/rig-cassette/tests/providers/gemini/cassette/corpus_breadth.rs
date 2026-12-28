//! Matrix N of the effect corpus, the gemini rows.

use rig::agent::AgentBuilder;
use rig::effect::EffectFamily;
use rig::providers::gemini;
use rig::run::OutputMode;
use rig_cassette::agent::AgentReplayExt;

use super::super::support::with_gemini_cassette;
use crate::goldens::{EmbedPrompt, event_schema, families};
use crate::smoke_suites::{
    CORPUS_READY_PROMPT, CORPUS_STRUCTURED_OUTPUT_PROMPT, assert_corpus_event, corpus_host_bus,
    run_corpus_custom_at_outcome, run_corpus_output_mode_streamed, run_corpus_text_delta_stop,
    run_corpus_tool_dispatch_cancelled,
};
use crate::support::BASIC_PREAMBLE;

const MODEL: &str = gemini::completion::GEMINI_2_5_FLASH;

#[tokio::test]
async fn output_tool_streamed_effect_log_is_the_golden_fixture() {
    with_gemini_cassette("corpus_breadth/output_tool_streamed", |c| async move {
        let log =
            run_corpus_output_mode_streamed(c.completion(MODEL), OutputMode::Tool, true).await;
        crate::goldens::golden_effects("gemini_breadth_output_tool_streamed", &log);
    })
    .await;
}

#[tokio::test]
async fn text_delta_stop_effect_log_is_the_golden_fixture() {
    with_gemini_cassette("corpus_breadth/text_delta_stop", |c| async move {
        let log = run_corpus_text_delta_stop(c.completion(MODEL)).await;
        crate::goldens::golden_effects("gemini_breadth_text_delta_stop", &log);
    })
    .await;
}

#[tokio::test]
async fn tool_dispatch_cancelled_effect_log_is_the_golden_fixture() {
    with_gemini_cassette("corpus_breadth/tool_dispatch_cancelled", |c| async move {
        let log = run_corpus_tool_dispatch_cancelled(c.completion(MODEL)).await;
        crate::goldens::golden_effects("gemini_breadth_tool_dispatch_cancelled", &log);
    })
    .await;
}

#[tokio::test]
async fn custom_at_outcome_effect_log_is_the_golden_fixture() {
    with_gemini_cassette("corpus_breadth/custom_at_outcome", |c| async move {
        let log = run_corpus_custom_at_outcome(c.completion(MODEL)).await;
        crate::goldens::golden_effects("gemini_breadth_custom_at_outcome", &log);
    })
    .await;
}

#[tokio::test]
async fn output_tool_unary_effect_log_is_the_golden_fixture() {
    with_gemini_cassette("corpus_breadth/output_tool_unary", |c| async move {
        let recorder = rig_cassette::effect_log::EffectLogRecorder::new();
        let agent = AgentBuilder::new(c.completion(MODEL))
            .name("golden")
            .preamble(BASIC_PREAMBLE)
            .temperature(0.0)
            .output_schema_raw(event_schema())
            .output_mode(OutputMode::Tool)
            .record_to(recorder.clone())
            .build();
        let response = agent
            .prompt(CORPUS_STRUCTURED_OUTPUT_PROMPT)
            .await
            .expect("the agent answers");
        assert_corpus_event(&response.output());
        let log = agent.stamp(recorder.take());
        assert_eq!(families(&log), [EffectFamily::Completion]);
        crate::goldens::golden_effects("gemini_breadth_output_tool_unary", &log);
    })
    .await;
}

#[tokio::test]
async fn embed_prompt_effect_log_is_the_golden_fixture() {
    with_gemini_cassette("corpus_breadth/embed_prompt", |c| async move {
        let (handlers, model_key) = corpus_host_bus(
            c.completion(MODEL),
            false,
            Some(c.embedding(gemini::embedding::EMBEDDING_001, None).into()),
        );
        let recorder = rig::cassette::effect_log::EffectLogRecorder::new();
        handlers.record_to(recorder.clone());
        let agent = AgentBuilder::over_handlers(handlers.clone(), "golden", model_key)
            .name("golden")
            .preamble(BASIC_PREAMBLE)
            .temperature(0.0)
            .add_hook(EmbedPrompt)
            .build();
        let output = agent
            .prompt(CORPUS_READY_PROMPT)
            .await
            .expect("the agent answers")
            .output();
        assert!(!output.is_empty());
        let log = agent.stamp(recorder.take());
        drop(agent);
        assert_eq!(
            families(&log),
            [EffectFamily::Embed, EffectFamily::Completion]
        );
        crate::goldens::golden_effects("gemini_breadth_embed_prompt", &log);
    })
    .await;
}
