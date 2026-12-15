//! Caller-owned exchanges with an agent.

use std::sync::Arc;

use rig_core::{completion::Usage, message::Message, wasm_compat::WasmCompatSend};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;

use super::{Agent, AgentBuilder, CompletionCall, PromptResponse, Running};
use crate::completion::{PromptError, StructuredOutputError};

/// A reusable agent and an explicit transcript. Runs bypass the agent's memory store,
/// even with empty history. Only a successful result appends messages. Dropping a
/// turn leaves the transcript unchanged but cannot undo external effects.
///
/// ```no_run
/// # async fn example(builder: rig_agent::AgentBuilder) -> Result<(), rig_agent::completion::PromptError> {
/// let mut chat = builder.build_chat();
/// chat.prompt("Suggest a name for a bakery.").await?;
/// let reply = chat.stream_text("Why?", |s| eprint!("{s}")).await?;
/// # Ok(())
/// # }
/// ```
pub struct Chat {
    /// Replace this to change models, tools and policy for subsequent prompts.
    pub agent: Agent,
    /// Canonical messages, including tool calls and results. Switching agents
    /// shares this history with the next destination.
    pub history: Vec<Arc<Message>>,
}

/// The answer and accounting for one exchange. Its messages belong to the chat.
/// Use [`Agent::prompt`] for a standalone response with structured assistant content.
pub struct ChatReply<T> {
    /// Final text or decoded value.
    pub output: T,
    /// Aggregate usage across the run.
    pub usage: Usage,
    /// Completed requests of the accepted attempt, in order.
    pub completion_calls: Vec<CompletionCall>,
}

impl AgentBuilder {
    /// Build an agent with an empty caller-owned transcript instead of using a store.
    pub fn build_chat(self) -> Chat {
        Chat {
            agent: self.build(),
            history: Vec::new(),
        }
    }
}

impl Chat {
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
        let reply = self.start(self.agent.prompt(input)).await?;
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
        let reply = self.start(self.agent.prompt_typed::<T>(input)).await?;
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
            .start(self.agent.prompt(input))
            .stream_text(display)
            .await?;
        Ok(self.text(reply))
    }

    /// Consume the transcript, copying only messages still shared with another owner.
    pub fn into_messages(self) -> Vec<Message> {
        self.history.into_iter().map(Arc::unwrap_or_clone).collect()
    }
}

#[cfg(test)]
mod tests;
