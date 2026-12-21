//! Typed run outputs with optional retries for failures before acceptance.
//! Only attempts that decode successfully can be saved to conversation memory.
//!
//! ```no_run
//! # async fn example(agent: rig_agent::Agent) -> Result<(), rig_agent::completion::StructuredOutputError> {
//! let response = agent.prompt_typed::<Vec<String>>("List three colors.").retries(1).await?;
//! assert_eq!(response.output.len(), 3);
//! # Ok(())
//! # }
//! ```

use std::{future::IntoFuture, marker::PhantomData};

use schemars::{JsonSchema, schema_for};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use rig_core::structured_output;
use rig_core::wasm_compat::{WasmBoxedFuture, WasmCompatSend};
use tracing_futures::Instrument;

use super::{Agent, AgentBuilder, Running, engine::Accept};
use crate::{
    completion::{Message, PromptError, StructuredOutputError, Usage},
    run::OutputMode,
    run::response::{CompletionCall, PromptResponse},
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

impl PromptResponse {
    pub(super) fn with_output<T>(self, output: T) -> TypedPromptResponse<T> {
        TypedPromptResponse {
            output,
            usage: self.usage,
            completion_calls: self.completion_calls,
            messages: self.messages,
        }
    }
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

/// How a typed run recovers `T` from the final [`PromptResponse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputSource {
    /// Parse the model's final text; tolerate prose or fences around the JSON.
    Native,
    /// Prefer output-tool arguments, accepting whole JSON text as a fallback.
    OutputTool,
}

/// Keep the decoded value or its diagnostic with the caller while the engine settles.
struct Reader<T> {
    source: OutputSource,
    output: Option<Result<T, StructuredOutputError>>,
}

impl<T: DeserializeOwned + WasmCompatSend> Accept for Reader<T> {
    fn accept(&mut self, response: &PromptResponse) -> bool {
        self.output
            .insert(recover_output(response, self.source))
            .is_ok()
    }
}

/// The typed-output state of an `AgentBuilder<Running>`: how `T` is recovered from the
/// accepted response and how many failed attempts are retried.
#[derive(Debug)]
pub struct TypedOutput<T> {
    source: OutputSource,
    retries: usize,
    _t: PhantomData<fn() -> T>,
}

/// A run that deserializes its accepted output as `T`.
///
/// Configure it with the same setters as `AgentBuilder<Running>`, then `.await` it for
/// a [`TypedPromptResponse<T>`]. With a [`retries`](AgentBuilder::retries) budget, a
/// failure before acceptance is retried from scratch. Usage accumulates across
/// attempts.
impl<T> AgentBuilder<Running<TypedOutput<T>>>
where
    T: JsonSchema + DeserializeOwned + WasmCompatSend,
{
    /// A native-mode typed run: the schema for `T` is the run's structured
    /// output schema and the model's final text is parsed as `T`.
    pub(crate) fn native(agent: &Agent, prompt: impl Into<Message>) -> Self {
        let mut runner = agent.prompt(prompt);
        runner.config.spec_mut().output_schema =
            Some(rig_core::completion::OutputSchema::new(schema_for!(T)));
        // Native typed prompting parses final text rather than requiring an output call.
        runner.config.spec_mut().output_mode = OutputMode::Native;
        Self::from_runner(runner, OutputSource::Native)
    }

    pub(crate) fn output_tool(runner: AgentBuilder<Running>) -> Self {
        Self::from_runner(runner, OutputSource::OutputTool)
    }

    fn from_runner(runner: AgentBuilder<Running>, source: OutputSource) -> Self {
        let output = TypedOutput {
            source,
            retries: 0,
            _t: PhantomData,
        };
        runner.replace_output(output).0
    }

    /// Retry up to `retries` times on failures before acceptance: run errors,
    /// empty output, or output that does not parse as `T`. Accepted replies
    /// are terminal and never retried, including when saving to memory fails,
    /// because an uncertain save may have committed. A decoding failure
    /// settles as an error without saving to memory. Usage accumulates across
    /// attempts. Retrying does not undo earlier tool effects.
    pub fn retries(mut self, retries: usize) -> Self {
        self.stage.output.retries = retries;
        self
    }

    async fn send(
        self,
        ambient: tracing::Span,
    ) -> Result<TypedPromptResponse<T>, StructuredOutputError> {
        let (mut runner, output) = self.replace_output(());
        let retries = output.retries;
        let mut usage = Usage::default();
        let mut attempt = 0;

        loop {
            if retries > 0 {
                tracing::debug!(
                    remaining = retries - attempt,
                    "Extracting structured output"
                );
            }
            let next = (attempt < retries).then(|| runner.clone());
            let mut reader = Reader {
                source: output.source,
                output: None,
            };
            let result = runner.run_under(ambient.clone(), Some(&mut reader)).await;
            let attempt_usage = match &result {
                Ok(response) => response.usage,
                Err((_, usage)) => *usage,
            };
            // An attempt that finished no call is not a call that reported nothing.
            if attempt_usage != Usage::default() {
                usage += attempt_usage;
            }
            let error = match (reader.output, result) {
                (Some(Err(error)), _) => error,
                (Some(Ok(_)), Err((mut err, _))) => {
                    if let PromptError::Memory {
                        response: Some(response),
                        ..
                    } = &mut err
                    {
                        response.usage = usage;
                    }
                    return Err(err.into());
                }
                (None, Err((err, _))) => err.into(),
                (None, Ok(_)) => StructuredOutputError::EmptyResponse,
                (Some(Ok(output)), Ok(mut response)) => {
                    response.usage = usage;
                    return Ok(response.with_output(output));
                }
            };
            let Some(next) = next else { return Err(error) };
            tracing::warn!(attempt, "Retrying failed structured output attempt");
            runner = next;
            attempt += 1;
        }
    }
}

/// Recover `T` before accepting a response.
fn recover_output<T: DeserializeOwned>(
    response: &PromptResponse,
    source: OutputSource,
) -> Result<T, StructuredOutputError> {
    let output = response.output();
    match (source, response.output_tool_calls()) {
        (OutputSource::Native, _) => return decode_native(output),
        // A provider that rejects forced tool choice may answer with whole JSON instead.
        (OutputSource::OutputTool, 0) => return serde_json::from_str(output.trim()).map_err(|_| {
            tracing::warn!(
                "The submit tool was not called. If this happens more than once, please ensure the model you are using is powerful enough to reliably call tools."
            );
            StructuredOutputError::EmptyResponse
        }),
        (OutputSource::OutputTool, 1) => {}
        (OutputSource::OutputTool, _) => tracing::warn!(
            "Multiple submit calls detected, using the first one. Providers / agents should only ensure one submit call."
        ),
    }
    serde_json::from_str(&output)
        .map_err(|error| StructuredOutputError::Deserialization { output, error })
}

pub(super) fn decode_native<T: DeserializeOwned>(
    output: String,
) -> Result<T, StructuredOutputError> {
    if output.is_empty() {
        return Err(StructuredOutputError::EmptyResponse);
    }
    structured_output::json_in_text(&output)
        .map_err(|error| StructuredOutputError::Deserialization { output, error })
}

impl<T> IntoFuture for AgentBuilder<Running<TypedOutput<T>>>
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
        Box::pin(self.send(ambient.clone()).instrument(ambient))
    }
}
