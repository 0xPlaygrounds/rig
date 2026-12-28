//! ChatGPT request-hook regression coverage.

use anyhow::Result;

use crate::chatgpt::{LIVE_MODEL, live_client};
use crate::smoke_suites::run_request_hook_records_prompt_and_response;

#[tokio::test]
#[ignore = "requires ChatGPT credentials or existing OAuth cache"]
async fn request_hook_records_prompt_and_response() -> Result<()> {
    run_request_hook_records_prompt_and_response(live_client().await.completion(LIVE_MODEL)).await
}
