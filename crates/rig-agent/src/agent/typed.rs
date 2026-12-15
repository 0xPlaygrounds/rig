//! Typed run outputs with optional retries for execution or deserialization failures.
//! Native prompting parses final text. Extractors request a submission tool.
//!
//! ```no_run
//! # async fn example(agent: rig_agent::Agent) -> Result<(), rig_agent::completion::StructuredOutputError> {
//! let response = agent.prompt("List three colors.").typed::<Vec<String>>().retries(1).await?;
//! assert_eq!(response.output.len(), 3);
//! # Ok(())
//! # }
//! ```

use std::{future::IntoFuture, marker::PhantomData};

use futures::StreamExt;
use schemars::{JsonSchema, schema_for};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use rig_core::structured_output;
use rig_core::wasm_compat::{WasmBoxedFuture, WasmCompatSend};
use tracing_futures::Instrument;

use super::{
    engine::{AcceptResponse, DriveItem, Medium, drive_agent},
    runner::{AgentRunner, no_final_response},
};
use crate::{
    completion::{Message, StructuredOutputError, Usage},
    run::response::{CompletionCall, PromptResponse},
    run::{OutputMode, spec::UnhandledInvalidToolCall},
};

/// A typed run's response: the deserialized value plus the accepted attempt's
/// transcript, the run's usage, and completion calls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TypedPromptResponse<T> {
    /// The parsed structured output.
    pub output: T,
    /// Usage accumulated across every attempt, including attempts that
    /// received a billed response but failed to produce a parseable value.
    pub usage: Usage,
    /// Successfully completed completion requests made by the accepted attempt.
    ///
    /// `usage` remains the aggregate across the whole run. Use the last
    /// entry's usage to inspect the final completion request's prompt/context
    /// length. An entry whose counters are all `None` means the provider
    /// reported no usage metrics for that request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub completion_calls: Vec<CompletionCall>,
    /// The accepted attempt's transcript; see
    /// [`PromptResponse::messages`](crate::agent::PromptResponse::messages).
    /// Append it to caller-owned history to continue the conversation.
    #[serde(default)]
    pub messages: Vec<Message>,
}

impl<T> TypedPromptResponse<T> {
    /// Returns successfully completed completion requests made by this agent run.
    ///
    /// An entry whose counters are all `None` means the provider reported no
    /// usage metrics for that request.
    pub fn completion_calls(&self) -> &[CompletionCall] {
        &self.completion_calls
    }

    /// Number of completion requests this agent run made.
    pub fn requests(&self) -> usize {
        self.completion_calls.len()
    }
}

/// How a typed run recovers `T` from the accepted [`PromptResponse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputSource {
    /// Parse the model's final text; tolerate prose or fences around the JSON.
    Native,
    /// The value is the arguments of the run's output tool call; the model not
    /// calling it is an empty response.
    OutputTool,
}

/// The typed-output state of an [`AgentRunner`]: how `T` is recovered from the
/// accepted response and how many failed attempts are retried.
#[derive(Debug)]
pub struct TypedOutput<T> {
    source: OutputSource,
    retries: usize,
    _t: PhantomData<fn() -> T>,
}

impl AgentRunner {
    /// Request a native structured answer and parse the final text as `T`.
    /// The schema and output mode apply only to this run. Use
    /// [`Agent::extractor`](super::Agent::extractor) for the submit-tool protocol.
    /// A resumed run already owns its output policy. Awaiting a typed resume
    /// returns a request error without loading memory or calling the model.
    pub fn typed<T>(mut self) -> AgentRunner<TypedOutput<T>>
    where
        T: JsonSchema + DeserializeOwned + WasmCompatSend,
    {
        let spec = self.config.spec_mut();
        spec.output_schema = Some(rig_core::completion::OutputSchema::new(schema_for!(T)));
        spec.output_mode = OutputMode::Native;
        AgentRunner::from_runner(self, OutputSource::Native)
    }
}

/// A run that deserializes its accepted output as `T`.
///
/// Configure it with the same setters as [`AgentRunner`], then `.await` it for
/// a [`TypedPromptResponse<T>`]. With a [`retries`](AgentRunner::retries) budget, a
/// failed attempt (run error, empty output, unparseable output) is retried
/// from scratch; usage accumulates across attempts.
impl<T> AgentRunner<TypedOutput<T>>
where
    T: JsonSchema + DeserializeOwned + WasmCompatSend,
{
    /// An output-tool typed run over an already configured runner: the value
    /// is the arguments of the run's output tool call. Unhandled invalid tool
    /// calls are ignored rather than failing the run.
    pub(crate) fn output_tool(runner: AgentRunner) -> Self {
        Self::from_runner(
            runner.unhandled_invalid_tool_call(UnhandledInvalidToolCall::Ignore),
            OutputSource::OutputTool,
        )
    }

    fn from_runner(runner: AgentRunner, source: OutputSource) -> Self {
        let output = TypedOutput {
            source,
            retries: 0,
            _t: PhantomData,
        };
        runner.replace_output(output).0
    }

    /// Retry a failed attempt up to `retries` more times. An attempt fails when
    /// the run errors, produces no output, or produces output that does not
    /// parse as `T`. Usage accumulates across attempts. Only an accepted
    /// answer enters automatic memory. Retrying can repeat tool effects.
    pub fn retries(mut self, retries: usize) -> Self {
        self.output.retries = retries;
        self
    }

    async fn send(
        self,
        ambient: tracing::Span,
    ) -> Result<TypedPromptResponse<T>, StructuredOutputError> {
        let (
            mut runner,
            TypedOutput {
                source, retries, ..
            },
        ) = self.replace_output(());
        if matches!(runner.origin, super::runner::RunOrigin::Resume(_)) {
            return Err(crate::completion::PromptError::Provider(
                rig_core::ProviderError::request(
                    "a resumed run keeps its saved output policy; use typed() on a fresh prompt",
                ),
            )
            .into());
        }
        let mut usage = Usage::default();
        let mut attempt = 0;

        loop {
            if retries > 0 {
                tracing::debug!(
                    "Attempting to extract structured output. Retries left: {}",
                    retries - attempt
                );
            }
            let next = (attempt < retries).then(|| runner.clone());
            let result = run_attempt::<T>(runner, ambient.clone(), source).await;
            let attempt_usage = match &result {
                Ok((response, _)) => response.usage,
                Err((_, usage)) => *usage,
            };
            // An attempt that finished no call is not a call that reported nothing.
            if attempt_usage != Usage::default() {
                usage += attempt_usage;
            }
            let outcome = result
                .map(|(response, output)| TypedPromptResponse {
                    output,
                    usage,
                    completion_calls: response.completion_calls,
                    messages: response.messages,
                })
                .map_err(|(err, _)| err);
            match (outcome, next) {
                (Err(_), Some(next)) => {
                    tracing::warn!(
                        "Attempt {attempt} to extract structured output failed. Retrying..."
                    );
                    runner = next;
                    attempt += 1;
                }
                (outcome, _) => return outcome,
            }
        }
    }
}

struct Attempt<T> {
    source: OutputSource,
    output: Option<Result<T, (StructuredOutputError, Usage)>>,
}

impl<T: DeserializeOwned + WasmCompatSend> AcceptResponse for Attempt<T> {
    fn accept(&mut self, response: &PromptResponse) -> bool {
        let output = recover_output(response, self.source).map_err(|err| (err, response.usage));
        let accepted = output.is_ok();
        self.output = Some(output);
        accepted
    }
}

/// Drain past the terminal yield so dispatch lineage closes before a retry.
async fn run_attempt<T: DeserializeOwned + WasmCompatSend>(
    runner: AgentRunner,
    ambient: tracing::Span,
    source: OutputSource,
) -> Result<(PromptResponse, T), (StructuredOutputError, Usage)> {
    let mut attempt = Attempt {
        source,
        output: None,
    };
    let mut driver = Box::pin(drive_agent(runner, Medium::Typed(&mut attempt), ambient));
    let mut result = None;
    while let Some(item) = driver.next().await {
        match item {
            Ok(DriveItem::Done(response)) => result = Some(Ok(response)),
            Err(error) => result = Some(Err(error)),
            _ => {}
        }
    }
    drop(driver);
    match (result, attempt.output) {
        // A save can fail even after the value was accepted.
        (Some(Err((err, usage))), _) => Err((err.into(), usage)),
        (_, Some(Err(error))) => Err(error),
        (Some(Ok(response)), Some(Ok(output))) => Ok((response, output)),
        _ => Err((no_final_response().into(), Usage::default())),
    }
}

/// Recover `T` from an accepted response according to the run's output mode.
fn recover_output<T: DeserializeOwned>(
    response: &PromptResponse,
    source: OutputSource,
) -> Result<T, StructuredOutputError> {
    let output = response.output();
    match source {
        OutputSource::Native => {
            if output.is_empty() {
                return Err(StructuredOutputError::EmptyResponse);
            }
            structured_output::json_in_text(&output)
                .map_err(|error| deserialization_error(&output, error))
        }
        OutputSource::OutputTool => {
            // A whole JSON answer is the run's output too: the protocol accepts
            // schema-valid text, and a model that rejects forced tool choice
            // answers in native structured output instead of calling the tool.
            match response.output_tool_calls() {
                0 => serde_json::from_str(output.trim()).map_err(|_| {
                    tracing::warn!(
                        "The submit tool was not called. If this happens more than once, please ensure the model you are using is powerful enough to reliably call tools."
                    );
                    StructuredOutputError::EmptyResponse
                }),
                submissions => {
                    if submissions > 1 {
                        tracing::warn!(
                            "Multiple submit calls detected, using the first one. Providers / agents should only ensure one submit call."
                        );
                    }
                    serde_json::from_str(&output)
                        .map_err(|error| deserialization_error(&output, error))
                }
            }
        }
    }
}

fn deserialization_error(output: &str, error: serde_json::Error) -> StructuredOutputError {
    StructuredOutputError::Deserialization {
        output: output.to_string(),
        error,
    }
}

impl<T> IntoFuture for AgentRunner<TypedOutput<T>>
where
    T: JsonSchema + DeserializeOwned + WasmCompatSend + 'static,
{
    type Output = Result<TypedPromptResponse<T>, StructuredOutputError>;
    type IntoFuture = WasmBoxedFuture<'static, Self::Output>;

    fn into_future(self) -> Self::IntoFuture {
        // Captured in the synchronous part of the call, like `run()`: a
        // typed run belongs to the span it was started in, not to the task
        // that first polls it.
        let ambient = tracing::Span::current();
        let run_under = ambient.clone();
        Box::pin(self.send(run_under).instrument(ambient))
    }
}
