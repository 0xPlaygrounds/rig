//! OpenAI Chat Completions tool-call argument truncation matrix.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use rig::tool::Tool;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::super::support::with_openai_cassette_result;
use crate::chat_matrices::{
    TRUNCATION_PREAMBLE, TRUNCATION_PROMPT, assert_recorded_truncated_tool_stream,
    file_report_tool_definition,
};

#[derive(Clone)]
struct FileReport {
    invocations: Arc<AtomicUsize>,
}

#[derive(Debug, Deserialize, Serialize)]
struct FileReportArgs {
    summary: String,
}

#[derive(Debug, thiserror::Error)]
#[error("file report failed")]
struct FileReportError;

impl Tool for FileReport {
    const NAME: &'static str = "file_report";
    type Error = FileReportError;
    type Args = FileReportArgs;
    type Output = String;

    fn description(&self) -> String {
        "File an incident report".to_owned()
    }

    fn parameters(&self) -> Value {
        file_report_tool_definition().parameters
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> std::result::Result<Self::Output, Self::Error> {
        self.invocations.fetch_add(1, Ordering::SeqCst);
        Ok(args.summary)
    }
}

#[tokio::test]
async fn streaming_gpt4o_low_agent() -> Result<()> {
    const S: &str = "chat_tool_truncation_matrix/streaming_gpt4o_low_agent";
    let observed = Arc::new(Mutex::new(None::<(Vec<String>, usize)>));
    with_openai_cassette_result("chat_tool_truncation_matrix/streaming_gpt4o_low_agent", {
        let observed = Arc::clone(&observed);
        move |client| async move {
            let invocations = Arc::new(AtomicUsize::new(0));
            let agent = rig::AgentBuilder::new(client.chat.completion("gpt-4o-mini"))
                .preamble(TRUNCATION_PREAMBLE)
                .tool(FileReport {
                    invocations: Arc::clone(&invocations),
                })
                .additional_params(json!({ "tool_choice": "required" }))
                .max_tokens(16)
                .max_turns(1)
                .build();
            let mut stream = agent
                .prompt(TRUNCATION_PROMPT)
                .history(Vec::<rig::completion::Message>::new())
                .max_turns(1)
                .stream();
            let errors = crate::support::collect_stream_observation(&mut stream)
                .await
                .errors;
            *observed.lock().expect("mutex") = Some((errors, invocations.load(Ordering::SeqCst)));
            Ok::<_, anyhow::Error>(())
        }
    })
    .await?;

    assert_recorded_truncated_tool_stream("openai", S, "gpt-4o-mini", 16, "required", false);
    let (errors, invocations) = observed.lock().expect("mutex").take().expect("observation");
    anyhow::ensure!(invocations == 0, "{S}: partial call is never invoked");
    anyhow::ensure!(
        errors.iter().all(|e| !e.contains("ProviderResponseError")),
        "{S}: {errors:?}"
    );
    Ok(())
}
