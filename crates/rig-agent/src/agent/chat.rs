//! Caller-owned exchanges with a completion model or a configured agent.

use std::sync::Arc;

use futures::StreamExt;
use rig_core::{
    DynModel,
    completion::{CompletionRequest, CompletionResponse, Usage},
    error::ProviderError,
    message::{Message, StopReason, turn_failure},
    operation::Completion,
    streaming::{Item, StreamEvent},
    structured_output,
    tool::RegisteredTool,
    wasm_compat::WasmCompatSend,
};
use schemars::{JsonSchema, schema_for};
use serde::de::DeserializeOwned;

use super::{Agent, AgentBuilder, CompletionCall, PromptResponse, Running};
use crate::completion::{PromptError, StructuredOutputError};

/// Direct prompts and explicit tool grants for concrete and erased completion models.
/// Only [`Self::with_tool`] installs an agent runtime.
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

    /// Start a new transcript. Each prompt sends one logical model request.
    fn chat(self) -> Chat<DynModel<Completion>> {
        Chat {
            destination: self.into(),
            history: Vec::new(),
        }
    }

    /// Grant a tool and configure an agent. Set [`AgentBuilder::max_turns`] to
    /// allow a follow-up request after a tool result. The default is one call.
    fn with_tool(self, tool: impl Into<RegisteredTool>) -> AgentBuilder {
        AgentBuilder::new(self).tool(tool)
    }
}

impl<M: Into<DynModel<Completion>>> ModelExt for M {}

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
        return Err(ProviderError::Response(reason).into());
    }
    if stop != StopReason::Stop {
        return Err(
            ProviderError::Response(format!("expected a final answer, got {stop:?}")).into(),
        );
    }
    let text = response.text();
    if text.trim().is_empty() {
        return Err(ProviderError::Response("no answer text".into()).into());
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
    let output = structured_output::json_in_text(&text).map_err(|error| {
        StructuredOutputError::Deserialization {
            output: text,
            error,
        }
    })?;
    Ok((response, output))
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
    fn start<O>(&self, mut run: AgentBuilder<Running<O>>) -> AgentBuilder<Running<O>> {
        run.stage.chat_history = Some(self.history.clone());
        run
    }

    fn text(&mut self, reply: PromptResponse) -> ChatReply<String> {
        self.commit(
            reply.output(),
            reply.usage,
            reply.completion_calls,
            reply.messages,
        )
    }

    fn commit<T>(
        &mut self,
        output: T,
        usage: Usage,
        completion_calls: Vec<CompletionCall>,
        messages: Vec<Message>,
    ) -> ChatReply<T> {
        self.history.extend(messages.into_iter().map(Arc::new));
        ChatReply {
            output,
            usage,
            completion_calls,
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
        Ok(self.commit(
            reply.output,
            reply.usage,
            reply.completion_calls,
            reply.messages,
        ))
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
