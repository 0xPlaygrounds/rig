//! Matrix N of the effect corpus, the openai rows.

use rig::agent::AgentBuilder;
use rig::effect::EffectFamily;
use rig::providers::openai;
use rig::run::OutputMode;

use super::super::support::with_openai_cassette;
use crate::goldens::families;
use crate::smoke_suites::{
    CORPUS_READY_PROMPT, run_corpus_custom_at_outcome, run_corpus_output_mode_streamed,
    run_corpus_text_delta_stop, run_corpus_tool_dispatch_cancelled, store_false,
};
use crate::support::BASIC_PREAMBLE;

const MODEL: &str = openai::GPT_4O;

#[tokio::test]
async fn output_tool_streamed_effect_log_is_the_golden_fixture() {
    with_openai_cassette("corpus_breadth/output_tool_streamed", |c| async move {
        let log =
            run_corpus_output_mode_streamed(c.openai.completion(MODEL), OutputMode::Tool, true)
                .await;
        crate::goldens::golden_effects("openai_breadth_output_tool_streamed", &log);
    })
    .await;
}

#[tokio::test]
async fn text_delta_stop_effect_log_is_the_golden_fixture() {
    with_openai_cassette("corpus_breadth/text_delta_stop", |c| async move {
        let log = run_corpus_text_delta_stop(c.openai.completion(MODEL)).await;
        crate::goldens::golden_effects("openai_breadth_text_delta_stop", &log);
    })
    .await;
}

#[tokio::test]
async fn tool_dispatch_cancelled_effect_log_is_the_golden_fixture() {
    with_openai_cassette("corpus_breadth/tool_dispatch_cancelled", |c| async move {
        let log = run_corpus_tool_dispatch_cancelled(c.openai.completion(MODEL)).await;
        crate::goldens::golden_effects("openai_breadth_tool_dispatch_cancelled", &log);
    })
    .await;
}

#[tokio::test]
async fn custom_at_outcome_effect_log_is_the_golden_fixture() {
    with_openai_cassette("corpus_breadth/custom_at_outcome", |c| async move {
        let log = run_corpus_custom_at_outcome(c.openai.completion(MODEL)).await;
        crate::goldens::golden_effects("openai_breadth_custom_at_outcome", &log);
    })
    .await;
}

#[tokio::test]
async fn prompted_streamed_effect_log_is_the_golden_fixture() {
    with_openai_cassette("corpus_breadth/prompted_streamed", |c| async move {
        let log = run_corpus_output_mode_streamed(
            c.openai.completion(MODEL),
            OutputMode::Prompted,
            false,
        )
        .await;
        crate::goldens::golden_effects("openai_breadth_prompted_streamed", &log);
    })
    .await;
}

#[tokio::test]
async fn a_second_run_continues_from_the_first_runs_messages() {
    with_openai_cassette("corpus_breadth/memory_two_runs", |c| async move {
        let recorder = rig_cassette::effect_log::EffectLogRecorder::new();
        let agent = AgentBuilder::new(c.openai.completion(MODEL))
            .name("golden")
            .preamble(BASIC_PREAMBLE)
            .temperature(0.0)
            .additional_params(store_false())
            .record_to(recorder.clone())
            .build();
        let first = agent
            .prompt(CORPUS_READY_PROMPT)
            .await
            .expect("the agent answers");
        assert!(!first.output().is_empty());
        let second = agent
            .prompt("Now reply with the single word: again.")
            .history(first.messages.clone())
            .await
            .expect("the agent answers");
        assert!(!second.output().is_empty());
        assert_eq!(
            families(&recorder.take()),
            [EffectFamily::Completion, EffectFamily::Completion]
        );
    })
    .await;
}
