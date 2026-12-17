//! Matrix A of the effect corpus, the Gemini cells: retrieval effects.

use rig::effect::{EffectFamily, EffectKind};
use rig::providers::gemini;
use rig_cassette::agent::AgentReplayExt;

use super::super::support::with_gemini_cassette;
use crate::goldens::{
    ADD_THEN_SUBTRACT_PROMPT, EmbedSubtract, FACTS, RETRIEVED_TOOLS_PREAMBLE, families, tool_index,
};
use crate::smoke_suites::{
    retrieve_kinds, retrieved_ids, retrieved_texts, run_corpus_context_and_tools,
    run_corpus_dynamic_context, run_corpus_retrieved_tools,
};
use crate::support::Adder;

const EMBEDDING: &str = gemini::embedding::EMBEDDING_001;
const MODEL: &str = gemini::completion::GEMINI_2_5_FLASH;

#[tokio::test]
async fn dynamic_context_one_effect_log_is_the_golden_fixture() {
    with_gemini_cassette(
        "corpus_retrieval/dynamic_context_one",
        |client| async move {
            run_corpus_dynamic_context(
                client.completion(MODEL),
                client.embedding(EMBEDDING, None),
                &FACTS,
                1,
                false,
                "gemini_retrieval_dynamic_context_one",
                |log| {
                    assert_eq!(retrieve_kinds(log), ["top_n"]);
                    assert_eq!(retrieved_ids(log)[0].len(), 1);
                    assert!(retrieved_texts(log)[0].contains("glarb-glarb"));
                    assert_eq!(
                        log.header
                            .required
                            .get(&rig::effect::HandlerKey::from("golden/retrieve:context#0")),
                        Some(&EffectFamily::Retrieve)
                    );
                },
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn dynamic_context_two_streamed_effect_log_is_the_golden_fixture() {
    with_gemini_cassette(
        "corpus_retrieval/dynamic_context_two_streamed",
        |client| async move {
            run_corpus_dynamic_context(
                client.completion(MODEL),
                client.embedding(EMBEDDING, None),
                &FACTS,
                2,
                true,
                "gemini_retrieval_dynamic_context_two_streamed",
                |log| assert_eq!(retrieved_ids(log)[0].len(), 2),
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn dynamic_context_over_sampled_effect_log_is_the_golden_fixture() {
    with_gemini_cassette(
        "corpus_retrieval/dynamic_context_over_sampled",
        |client| async move {
            run_corpus_dynamic_context(
                client.completion(MODEL),
                client.embedding(EMBEDDING, None),
                &FACTS,
                5,
                false,
                "gemini_retrieval_dynamic_context_over_sampled",
                |log| assert_eq!(retrieved_ids(log)[0].len(), 3),
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn dynamic_context_empty_index_effect_log_is_the_golden_fixture() {
    with_gemini_cassette(
        "corpus_retrieval/dynamic_context_empty_index",
        |client| async move {
            run_corpus_dynamic_context(
                client.completion(MODEL),
                client.embedding(EMBEDDING, None),
                &[],
                1,
                false,
                "gemini_retrieval_dynamic_context_empty_index",
                |log| {
                    assert_eq!(retrieved_ids(log), [Vec::<String>::new()]);
                    let EffectKind::Completion { request, .. } = &log.records[1].kind else {
                        panic!("expected completion record");
                    };
                    assert!(request.documents.is_empty());
                },
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn retrieved_tools_one_effect_log_is_the_golden_fixture() {
    with_gemini_cassette(
        "corpus_retrieval/retrieved_tools_one",
        |client| async move {
            run_corpus_retrieved_tools(
                client.completion(MODEL),
                client.embedding(EMBEDDING, None),
                false,
                "gemini_retrieval_retrieved_tools_one",
                |log| {
                    assert_eq!(retrieve_kinds(log), ["top_n_ids", "top_n_ids"]);
                    assert_eq!(retrieved_ids(log)[0], ["subtract"]);
                    assert_eq!(
                        log.header
                            .required
                            .get(&rig::effect::HandlerKey::from("golden/retrieve:tools#0")),
                        Some(&EffectFamily::Retrieve)
                    );
                },
            )
            .await;
        },
    )
    .await;
}

#[tokio::test]
async fn retrieved_tools_with_static_effect_log_is_the_golden_fixture() {
    with_gemini_cassette(
        "corpus_retrieval/retrieved_tools_with_static",
        |client| async move {
            let mut toolset = rig::tool::ToolSet::default();
            toolset
                .add_retrieved_tool(EmbedSubtract)
                .expect("tool context");
            let index = tool_index(client.embedding(EMBEDDING, None), &toolset).await;
            let recorder = rig_cassette::effect_log::EffectLogRecorder::new();
            let agent = rig::AgentBuilder::new(client.completion(MODEL))
                .name("golden")
                .preamble(RETRIEVED_TOOLS_PREAMBLE)
                .temperature(0.0)
                .tool(Adder)
                .retrieved_tools(1, index, toolset)
                .record_to(recorder.clone())
                .build();
            let response = agent
                .prompt(ADD_THEN_SUBTRACT_PROMPT)
                .max_turns(6)
                .await
                .expect("answers");
            assert!(response.output().contains("21"), "{}", response.output());
            let log = agent.stamp(recorder.take());
            assert_eq!(
                families(&log),
                [
                    EffectFamily::Retrieve,
                    EffectFamily::Completion,
                    EffectFamily::Tool,
                    EffectFamily::Retrieve,
                    EffectFamily::Completion,
                    EffectFamily::Tool,
                    EffectFamily::Retrieve,
                    EffectFamily::Completion
                ]
            );
            crate::goldens::golden_effects("gemini_retrieval_retrieved_tools_with_static", &log);
        },
    )
    .await;
}

#[tokio::test]
async fn context_and_tools_effect_log_is_the_golden_fixture() {
    with_gemini_cassette("corpus_retrieval/context_and_tools", |client| async move {
        run_corpus_context_and_tools(
            client.completion(MODEL),
            client.embedding(EMBEDDING, None),
            client.embedding(EMBEDDING, None),
            "gemini_retrieval_context_and_tools",
            true,
        )
        .await;
    })
    .await;
}
