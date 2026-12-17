//! OpenAI streaming tools smoke coverage.

use rig::providers::openai;

use super::super::support::with_openai_cassette;
use crate::smoke_suites::run_streaming_tools_smoke;

#[tokio::test]
async fn streaming_tools_smoke() {
    with_openai_cassette("streaming_tools/streaming_tools_smoke", |c| async move {
        run_streaming_tools_smoke(c.openai.completion(openai::GPT_4O), Some(2)).await;
    })
    .await;
}
