//! Matrix A of the effect corpus, the OpenAI cells: retrieval effects.

use rig::providers::openai;

use super::super::support::with_openai_cassette;
use crate::goldens::FACTS;
use crate::smoke_suites::{
    retrieved_ids, run_corpus_context_and_tools, run_corpus_dynamic_context,
    run_corpus_retrieved_tools,
};

const EMBEDDING: &str = openai::TEXT_EMBEDDING_3_SMALL;
const MODEL: &str = openai::GPT_4O;

#[tokio::test]
async fn dynamic_context_one_effect_log_is_the_golden_fixture() {
    with_openai_cassette(
        "corpus_retrieval/dynamic_context_one",
        |client| async move {
            let log = run_corpus_dynamic_context(
                client.openai.completion(MODEL),
                client.openai.embedding(EMBEDDING, None),
                &FACTS,
                1,
                false,
            )
            .await;
            assert_eq!(retrieved_ids(&log)[0].len(), 1);
            crate::goldens::golden_effects("openai_retrieval_dynamic_context_one", &log);
        },
    )
    .await;
}

#[tokio::test]
async fn dynamic_context_one_streamed_effect_log_is_the_golden_fixture() {
    with_openai_cassette(
        "corpus_retrieval/dynamic_context_one_streamed",
        |client| async move {
            let log = run_corpus_dynamic_context(
                client.openai.completion(MODEL),
                client.openai.embedding(EMBEDDING, None),
                &FACTS,
                1,
                true,
            )
            .await;
            crate::goldens::golden_effects("openai_retrieval_dynamic_context_one_streamed", &log);
        },
    )
    .await;
}

#[tokio::test]
async fn retrieved_tools_one_effect_log_is_the_golden_fixture() {
    with_openai_cassette(
        "corpus_retrieval/retrieved_tools_one",
        |client| async move {
            let log = run_corpus_retrieved_tools(
                client.openai.completion(MODEL),
                client.openai.embedding(EMBEDDING, None),
                false,
            )
            .await;
            assert_eq!(retrieved_ids(&log)[0], ["subtract"]);
            crate::goldens::golden_effects("openai_retrieval_retrieved_tools_one", &log);
        },
    )
    .await;
}

#[tokio::test]
async fn retrieved_tools_one_streamed_effect_log_is_the_golden_fixture() {
    with_openai_cassette(
        "corpus_retrieval/retrieved_tools_one_streamed",
        |client| async move {
            let log = run_corpus_retrieved_tools(
                client.openai.completion(MODEL),
                client.openai.embedding(EMBEDDING, None),
                true,
            )
            .await;
            crate::goldens::golden_effects("openai_retrieval_retrieved_tools_one_streamed", &log);
        },
    )
    .await;
}

#[tokio::test]
async fn context_and_tools_effect_log_is_the_golden_fixture() {
    with_openai_cassette("corpus_retrieval/context_and_tools", |client| async move {
        let log = run_corpus_context_and_tools(
            client.openai.completion(MODEL),
            client.openai.embedding(EMBEDDING, None),
            client.openai.embedding(EMBEDDING, None),
            false,
        )
        .await;
        crate::goldens::golden_effects("openai_retrieval_context_and_tools", &log);
    })
    .await;
}
