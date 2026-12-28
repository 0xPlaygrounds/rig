//! Matrix K of the effect corpus, the live interactions wire.

use rig::providers::gemini;

use super::super::support::with_gemini_cassette;
use crate::smoke_suites::run_corpus_delta_baseline;

#[tokio::test]
async fn interactions_baseline_effect_log_is_the_golden_fixture() {
    with_gemini_cassette("corpus_delta/interactions_baseline", |client| async move {
        let log =
            run_corpus_delta_baseline(client.interactions(gemini::completion::GEMINI_2_5_FLASH))
                .await;
        crate::goldens::golden_effects("gemini_delta_interactions_baseline", &log);
    })
    .await;
}
