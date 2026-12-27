//! Caller-owned exchanges with a completion model or a configured agent.

use std::{ops::ControlFlow, sync::Arc};

use futures::StreamExt;
use rig_core::{
    DynModel,
    completion::{CompletionRequest, CompletionResponse, ToolDefinition, Usage},
    error::{ProviderError, ResponseFault},
    message::{Message, StopReason, turn_failure},
    operation::Completion,
    streaming::{Item, StreamEvent},
    structured_output,
    tool::RegisteredTool,
    wasm_compat::WasmCompatSend,
};
use schemars::{JsonSchema, schema_for};
use serde::de::DeserializeOwned;

use super::{
    Agent, AgentBuilder, CompletionCall, PromptResponse, Running, TypedPromptResponse,
    typed::decode_native,
};
use crate::completion::{PromptError, StructuredOutputError};
use crate::run::{
    AgentRun, AgentRunStep, ExecCall, ModelTurn, ModelTurnOutcome, PendingToolCall, RunSpec,
    prepare_request,
};

/// Direct prompts and agent configuration for concrete and erased completion models.
/// [`Self::instruct`] and [`Self::with_tool`] start an agent builder.
///
/// ```no_run
/// use rig_agent::ModelExt;
/// # async fn example(model: rig_core::DynModel<rig_core::operation::Completion>) -> Result<(), rig_agent::completion::PromptError> {
/// let answer = model.ask("What is a fixed point?").await?;
/// let mut chat = model.chat();
/// chat.prompt("Give an example of recursion.").await?;
/// chat.stream_text("Explain it.", |s| eprint!("{s}")).await?;
/// # Ok(())
/// # }
/// ```
pub trait ModelExt: Into<DynModel<Completion>> {
    /// Ask once, without history. Reject incomplete, failed or blank text answers.
    fn ask(
        &self,
        input: impl Into<Message>,
    ) -> impl Future<Output = Result<ChatReply<String>, PromptError>> + WasmCompatSend + 'static
    where
        Self: Clone,
    {
        let model = self.clone().into();
        let request = CompletionRequest::new(input);
        async move {
            let response = model.call(request).await?;
            let output = final_text(&response)?;
            Ok(ChatReply::direct(response, output))
        }
    }

    /// Ask once for native structured output, checking the schema and decoding locally.
    /// No tool is installed and a rejected answer is not retried.
    fn extract<T>(
        &self,
        input: impl Into<Message>,
    ) -> impl Future<Output = Result<ChatReply<T>, StructuredOutputError>> + WasmCompatSend + 'static
    where
        Self: Clone,
        T: JsonSchema + DeserializeOwned + WasmCompatSend + 'static,
    {
        let model = self.clone().into();
        let prompt = Arc::new(input.into());
        async move {
            let (response, output) = typed(&model, &[], &prompt).await?;
            Ok(ChatReply::direct(response, output))
        }
    }

    /// Drive a run to its next external decision without installing handlers.
    /// `Continue` returns unanswered calls in emission order. `Break` returns
    /// the completed receipt. Only a model step sends a request.
    /// Provider-hosted tools can run during inference. No local tool executes.
    ///
    /// Supply the request settings used to start the run. Its saved budgets
    /// and invalid-call policy apply. Check arguments and permission before
    /// acting. Answer any subset with [`AgentRun::answer`] and drive again.
    /// An interrupted request may be reissued as in [`AgentRun::next_step`].
    /// The preceding model label records the model id, or the provider name if absent.
    ///
    /// ```no_run
    /// use rig_agent::{AgentRun, ModelExt, run::{ExecCall, RunSpec}, tool::ToolResult};
    /// use std::ops::ControlFlow::{Break, Continue};
    /// # async fn example(
    /// #     model: impl ModelExt + Clone,
    /// #     tools: &[std::sync::Arc<rig_core::completion::ToolDefinition>],
    /// #     mut review: impl FnMut(&ExecCall) -> ToolResult,
    /// # ) -> Result<String, rig_agent::completion::PromptError> {
    /// let spec = RunSpec { max_turns: Some(4), ..RunSpec::new() };
    /// let mut run = AgentRun::from_spec(&spec, "Schedule a meeting", None);
    /// loop {
    ///     match model.drive(&mut run, &spec, tools).await? {
    ///         Break(reply) => return Ok(reply.output()),
    ///         Continue(calls) => {
    ///             for call in calls {
    ///                 let result = review(&call);
    ///                 run.answer(call.answer(result))?;
    ///             }
    ///         }
    ///     }
    /// }
    /// # }
    /// ```
    ///
    /// # Errors
    /// Returns preparation, provider and run errors. If any pending call
    /// is malformed after argument normalization, the batch remains available
    /// through [`AgentRun::next_step`] for individual recovery.
    fn drive<'a>(
        &self,
        run: &'a mut AgentRun,
        spec: &'a RunSpec,
        tools: &'a [Arc<ToolDefinition>],
    ) -> impl Future<Output = Result<ControlFlow<PromptResponse, Vec<ExecCall>>, PromptError>>
    + WasmCompatSend
    + 'a
    where
        Self: Clone,
    {
        drive(self.clone().into(), run, spec, tools)
    }

    /// Start a new transcript. Each prompt sends one logical model request.
    fn chat(self) -> Chat<DynModel<Completion>> {
        Chat {
            destination: self.into(),
            history: Vec::new(),
        }
    }

    /// Configure an agent with a system prompt. Use [`AgentBuilder::prompt`]
    /// for one run or [`AgentBuilder::build`] for reuse.
    ///
    /// ```no_run
    /// use rig_agent::ModelExt;
    /// # async fn example(model: impl ModelExt) -> Result<(), rig_agent::completion::PromptError> {
    /// let reply = model.instruct("Speak French.").prompt("Hello!").await?;
    /// println!("{reply}");
    /// # Ok(())
    /// # }
    /// ```
    fn instruct(self, preamble: impl Into<String>) -> AgentBuilder {
        AgentBuilder::new(self).preamble(preamble)
    }

    /// Grant a tool and configure an agent. Set [`AgentBuilder::max_turns`] to
    /// allow a follow-up request after a tool result. The default is one call.
    fn with_tool(self, tool: impl Into<RegisteredTool>) -> AgentBuilder {
        AgentBuilder::new(self).tool(tool)
    }
}

impl<M: Into<DynModel<Completion>>> ModelExt for M {}

async fn drive(
    model: DynModel<Completion>,
    run: &mut AgentRun,
    spec: &RunSpec,
    tools: &[Arc<ToolDefinition>],
) -> Result<ControlFlow<PromptResponse, Vec<ExecCall>>, PromptError> {
    loop {
        let (prompt, history, turn) = match run.next_step()? {
            AgentRunStep::Done(reply) => return Ok(ControlFlow::Break(reply)),
            AgentRunStep::CallTools { calls } => {
                return calls
                    .into_iter()
                    .map(|call| match call {
                        PendingToolCall::Execute(call) => Ok::<_, PromptError>(call),
                        PendingToolCall::Malformed(call) => Err(PromptError::malformed_call(
                            call.name(),
                            call.raw_arguments(),
                            1,
                            None,
                        )),
                    })
                    .collect::<Result<_, _>>()
                    .map(ControlFlow::Continue);
            }
            AgentRunStep::CallModel {
                prompt,
                history,
                turn,
            } => (prompt, history, turn),
        };
        let prepared = prepare_request(
            spec,
            &model.capabilities().completion,
            prompt,
            &history,
            tools.to_vec(),
            run.output_tool_name(),
            None,
        )?;
        run.advertise_tools(turn, prepared.request.tools.clone());
        run.set_previous_model(model.id().unwrap_or_else(|| model.name()).into());
        let response = model.call(prepared.request).await?;
        let mut outcome =
            run.model_response(ModelTurn::from_response(response, prepared.policy))?;
        while matches!(outcome, ModelTurnOutcome::NeedsResolution(_)) {
            outcome = run.resolve_unhandled_invalid_tool_call()?;
        }
    }
}

/// A destination and an explicit transcript. Each turn borrows the chat exclusively.
/// Only a successful result appends messages. Dropping a turn cannot undo external effects.
///
/// ```no_run
/// # async fn example(builder: rig_agent::AgentBuilder, model: rig_core::DynModel<rig_core::operation::Completion>) -> Result<(), rig_agent::completion::PromptError> {
/// let mut chat = builder.build_chat();
/// chat.prompt("Find an available bakery name.").await?;
/// let mut chat = chat.on(model);
/// let reply = chat.stream_text("Why?", |s| eprint!("{s}")).await?;
/// # Ok(())
/// # }
/// ```
pub struct Chat<M> {
    /// The model or agent handling this conversation.
    pub destination: M,
    /// Canonical messages, including tool calls and results. Switch only to a
    /// destination authorized to receive the entire transcript.
    pub history: Vec<Arc<Message>>,
}

/// The answer and accounting for one exchange. Its messages belong to the chat.
/// Use [`Agent::prompt`] for a standalone response with structured assistant content.
#[derive(Debug)]
pub struct ChatReply<T> {
    /// Final text or decoded value.
    pub output: T,
    /// Aggregate usage across the run.
    pub usage: Usage,
    /// Completed requests of the accepted attempt, in order.
    pub completion_calls: Vec<CompletionCall>,
}

impl<T> ChatReply<T> {
    fn direct(response: CompletionResponse, output: T) -> Self {
        Self {
            output,
            usage: response.usage,
            completion_calls: vec![CompletionCall {
                call_index: 0,
                usage: response.usage,
                identity: response.identity(),
                finish_reason: response.finish_reason(),
                raw: response.raw,
            }],
        }
    }
}

impl<M> Chat<M> {
    /// Continue directly on `model` without carrying tools or agent policy forward.
    pub fn on(self, model: impl Into<DynModel<Completion>>) -> Chat<DynModel<Completion>> {
        Chat {
            destination: model.into(),
            history: self.history,
        }
    }

    /// Continue with this agent's tools and policy. Explicit history bypasses
    /// the memory store, even when empty.
    pub fn delegate(self, agent: Agent) -> Chat<Agent> {
        Chat {
            destination: agent,
            history: self.history,
        }
    }

    /// Consume the transcript, copying only messages still shared with another owner.
    pub fn into_messages(self) -> Vec<Message> {
        self.history.into_iter().map(Arc::unwrap_or_clone).collect()
    }
}

fn final_text(response: &CompletionResponse) -> Result<String, PromptError> {
    let stop = response.stop();
    if let Some(reason) = turn_failure(
        &response.choice,
        Some(&stop),
        response.finish_reason().as_ref(),
    ) {
        return Err(PromptError::failed_turn(Some(&stop), reason));
    }
    if stop != StopReason::Stop {
        let detail = format!("expected a final answer, got {stop:?}");
        return Err(ProviderError::response(ResponseFault::Mismatch, detail).into());
    }
    let text = response.text();
    if text.trim().is_empty() {
        return Err(ProviderError::response(ResponseFault::Missing, "no answer text").into());
    }
    Ok(text)
}

fn request(history: &[Arc<Message>], prompt: &Arc<Message>) -> CompletionRequest {
    CompletionRequest::from(Vec::<Message>::new()).messages(history.iter().chain([prompt]).cloned())
}

async fn typed<T: JsonSchema + DeserializeOwned>(
    model: &DynModel<Completion>,
    history: &[Arc<Message>],
    prompt: &Arc<Message>,
) -> Result<(CompletionResponse, T), StructuredOutputError> {
    let request = request(history, prompt);
    let schema = schema_for!(T);
    let response = model
        .call(request.output_schema(schema.clone()))
        .await
        .map_err(PromptError::from)?;
    let text = final_text(&response)?;
    if let Err(problems) = structured_output::validate_text(Some(schema.as_value()), &text) {
        return Err(PromptError::OutputSchemaMismatch {
            output: text,
            output_tool: None,
            problems,
            chat_history: history
                .iter()
                .chain([prompt])
                .map(|m| m.as_ref().clone())
                .collect(),
        }
        .into());
    }
    Ok((response, decode_native(text)?))
}

impl Chat<DynModel<Completion>> {
    fn commit<T>(
        &mut self,
        prompt: Arc<Message>,
        mut response: CompletionResponse,
        output: T,
    ) -> ChatReply<T> {
        let mut assistant = response.head();
        assistant.content = std::mem::take(&mut response.choice);
        self.history
            .extend([prompt, Arc::new(Message::Assistant(assistant))]);
        ChatReply::direct(response, output)
    }

    /// Ask once and append only a complete, nonblank text answer and its prompt.
    pub async fn prompt(
        &mut self,
        input: impl Into<Message>,
    ) -> Result<ChatReply<String>, PromptError> {
        let prompt = Arc::new(input.into());
        let request = request(&self.history, &prompt);
        let response = self.destination.call(request).await?;
        let output = final_text(&response)?;
        Ok(self.commit(prompt, response, output))
    }

    /// Request native structured output once. Validate and decode the answer
    /// before committing the original assistant message, not a reserialization.
    pub async fn prompt_typed<T>(
        &mut self,
        input: impl Into<Message>,
    ) -> Result<ChatReply<T>, StructuredOutputError>
    where
        T: JsonSchema + DeserializeOwned + WasmCompatSend + 'static,
    {
        let prompt = Arc::new(input.into());
        let (response, output) = typed(&self.destination, &self.history, &prompt).await?;
        Ok(self.commit(prompt, response, output))
    }

    /// Forward provisional text in arrival order. Commit the folded response
    /// only after the stream ends successfully with a complete text answer.
    pub async fn stream_text(
        &mut self,
        input: impl Into<Message>,
        mut display: impl FnMut(&str),
    ) -> Result<ChatReply<String>, PromptError> {
        let prompt = Arc::new(input.into());
        let request = request(&self.history, &prompt);
        let mut stream = self.destination.stream(request)?;
        while let Some(item) = stream.next().await {
            if let Item::Event(StreamEvent::Text { text, .. }) = item? {
                display(&text);
            }
        }
        let response = stream.finish().await?;
        let output = final_text(&response)?;
        Ok(self.commit(prompt, response, output))
    }
}

impl AgentBuilder {
    /// Build an agent with an empty caller-owned transcript instead of using a store.
    pub fn build_chat(self) -> Chat<Agent> {
        Chat {
            destination: self.build(),
            history: Vec::new(),
        }
    }
}

impl Chat<Agent> {
    fn start<O>(&self, run: AgentBuilder<Running<O>>) -> AgentBuilder<Running<O>> {
        run.shared_history(self.history.clone())
    }

    fn text(&mut self, reply: PromptResponse) -> ChatReply<String> {
        let output = reply.output();
        self.commit(reply.with_output(output))
    }

    fn commit<T>(&mut self, reply: TypedPromptResponse<T>) -> ChatReply<T> {
        self.history
            .extend(reply.messages.into_iter().map(Arc::new));
        ChatReply {
            output: reply.output,
            usage: reply.usage,
            completion_calls: reply.completion_calls,
        }
    }

    /// Run a prompt with the current agent's defaults.
    pub async fn prompt(
        &mut self,
        input: impl Into<Message>,
    ) -> Result<ChatReply<String>, PromptError> {
        let reply = self.start(self.destination.prompt(input)).await?;
        Ok(self.text(reply))
    }

    /// Run a structured prompt. Append only after deserialization succeeds.
    pub async fn prompt_typed<T>(
        &mut self,
        input: impl Into<Message>,
    ) -> Result<ChatReply<T>, StructuredOutputError>
    where
        T: JsonSchema + DeserializeOwned + WasmCompatSend + 'static,
    {
        let reply = self
            .start(self.destination.prompt_typed::<T>(input))
            .await?;
        Ok(self.commit(reply))
    }

    /// Display provisional text, including fragments preceding tools or failures.
    /// Commit only once [`AgentBuilder::stream_text`] returns successfully.
    pub async fn stream_text(
        &mut self,
        input: impl Into<Message>,
        display: impl FnMut(&str),
    ) -> Result<ChatReply<String>, PromptError> {
        let reply = self
            .start(self.destination.prompt(input))
            .stream_text(display)
            .await?;
        Ok(self.text(reply))
    }
}

#[cfg(test)]
mod tests;
