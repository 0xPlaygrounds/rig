//! Typed run outputs with optional retries for execution or deserialization failures.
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
/// failed attempt (run error, empty output, unparseable output) is retried
/// from scratch; usage accumulates across attempts.
impl<T> AgentBuilder<Running<TypedOutput<T>>>
where
    T: JsonSchema + DeserializeOwned + WasmCompatSend,
{
    /// A native-mode typed run: the schema for `T` is the run's structured
    /// output schema and the model's final text is parsed as `T`.
    pub(crate) fn native(agent: &Agent, prompt: impl Into<Message>) -> Self {
        let mut runner = AgentBuilder::from_agent(agent, prompt);
        runner.config.spec_mut().output_schema =
            Some(rig_core::completion::OutputSchema::new(schema_for!(T)));
        // Native typed prompting parses final text rather than requiring an output call.
        runner.config.spec_mut().output_mode = OutputMode::Native;
        Self::from_runner(runner, OutputSource::Native)
    }

    /// An output-tool typed run over an already configured runner: the value
    /// is the arguments of the run's output tool call. Unhandled invalid tool
    /// calls are ignored rather than failing the run.
    pub(crate) fn output_tool(runner: AgentBuilder<Running>) -> Self {
        Self::from_runner(
            runner.unhandled_invalid_tool_call(UnhandledInvalidToolCall::Ignore),
            OutputSource::OutputTool,
        )
    }

    fn from_runner(runner: AgentBuilder<Running>, source: OutputSource) -> Self {
        let output = TypedOutput {
            source,
            retries: 0,
            _t: PhantomData,
        };
        runner.replace_output(output).0
    }

    /// Retry a failed attempt up to `retries` more times. An attempt fails when
    /// the run errors, produces no output, or produces output that does not
    /// parse as `T`. Usage accumulates across attempts. A decoding failure
    /// settles as an error without saving to memory. Retrying does not undo
    /// earlier tool effects.
    pub fn retries(mut self, retries: usize) -> Self {
        self.stage.output.retries = retries;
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
                source,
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
            let outcome = match (reader.output, result) {
                (Some(Err(error)), _) => Err(error),
                (_, Err((err, _))) => Err(err.into()),
                (None, Ok(_)) => Err(StructuredOutputError::EmptyResponse),
                (Some(Ok(output)), Ok(response)) => Ok(TypedPromptResponse {
                    output,
                    usage,
                    completion_calls: response.completion_calls,
                    messages: response.messages,
                }),
            };
            match (outcome, next) {
                (Err(_), Some(next)) => {
                    tracing::warn!(attempt, "Retrying failed structured output attempt");
                    runner = next;
                    attempt += 1;
                }
                (outcome, _) => return outcome,
            }
        }
    }
}

/// Recover `T` before accepting a response.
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
                .map_err(|error| StructuredOutputError::Deserialization { output, error })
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
                        .map_err(|error| StructuredOutputError::Deserialization { output, error })
                }
            }
        }
    }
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
        let run_under = ambient.clone();
        Box::pin(self.send(run_under).instrument(ambient))
    }
}
