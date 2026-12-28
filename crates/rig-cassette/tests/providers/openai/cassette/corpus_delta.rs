//! Matrix K of the effect corpus, the live chat-completions wire.

use rig::providers::openai;

use super::super::support::with_openai_cassette;
use crate::smoke_suites::run_corpus_delta_baseline;

#[tokio::test]
async fn chat_baseline_effect_log_is_the_golden_fixture() {
    with_openai_cassette("corpus_delta/chat_baseline", |client| async move {
        let log = run_corpus_delta_baseline(client.chat.completion(openai::GPT_4O)).await;
        crate::goldens::golden_effects("openai_delta_chat_baseline", &log);
    })
    .await;
}
