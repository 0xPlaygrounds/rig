//! Typed extraction through an agent's `submit` output tool, with configurable retries.
//!
//! ```no_run
//! use rig_agent::agent::AgentBuilder;
//! use rig_core::{Model, providers::openai::{self, OpenAI}};
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! #[derive(serde::Deserialize, serde::Serialize, schemars::JsonSchema)]
//! struct Person { name: String, age: u8 }
//! let model = OpenAI::from_env()?.completion(openai::GPT_4O);
//! let extractor = AgentBuilder::new(model).extractor::<Person>().retries(2);
//! let person = extractor.extract("John is 30.").await?.output;
//! # Ok(())
//! # }
//! ```

use std::marker::PhantomData;

use schemars::JsonSchema;
use serde::de::DeserializeOwned;

use rig_core::{
    message::{Message, ToolChoice},
    wasm_compat::{WasmCompatSend, WasmCompatSync},
};

use crate::agent::{Agent, AgentBuilder, OutputMode, Running, TypedOutput};
use crate::run::UnhandledInvalidToolCall;

const SUBMIT_TOOL_NAME: &str = "submit";

/// An agent configured for structured extraction: every [`extract`](Self::extract)
/// is a one-call `AgentBuilder<Running>` in output-tool mode with this extractor's retry
/// budget.
pub struct Extractor<T>
where
    T: JsonSchema + DeserializeOwned + WasmCompatSend + WasmCompatSync,
{
    agent: Agent,
    retries: usize,
    _t: PhantomData<T>,
}

impl<T> Extractor<T>
where
    T: JsonSchema + DeserializeOwned + WasmCompatSend + WasmCompatSync,
{
    /// Extract structured data from `text`.
    ///
    /// The returned run supports history, a per-run model, and retry overrides,
    /// and can be awaited for a
    /// [`TypedPromptResponse<T>`](crate::agent::TypedPromptResponse).
    /// Without a `submit` call, the entire text must decode as `T` or the
    /// attempt counts as an empty response. Retries start from scratch.
    /// Usage accumulates across attempts, including attempts that received a
    /// billed response but failed extraction; attempts whose completion call
    /// itself errored contribute no usage.
    pub fn extract(&self, text: impl Into<Message>) -> AgentBuilder<Running<TypedOutput<T>>> {
        let mut runner = self.agent.prompt(text).max_turns(1);
        let spec = runner.config.spec_mut();
        spec.output_tool_name = Some(SUBMIT_TOOL_NAME.into());
        spec.output_tool_description =
            Some("Submit the structured data you extracted from the provided text.".into());
        spec.augment_output_preamble = false;
        spec.unhandled_invalid_tool_call = UnhandledInvalidToolCall::Ignore;
        AgentBuilder::output_tool(runner).retries(self.retries)
    }

    /// Append instructions to the extractor's preamble. The extraction
    /// preamble itself is fixed (it tells the model to call the output
    /// tool); this adds to it, as [`AgentBuilder::append_preamble`] does,
    /// and never replaces it.
    pub fn append_preamble(mut self, preamble: &str) -> Self {
        let current = &mut self.agent.config.spec_mut().preamble;
        *current = Some(format!(
            "{}\n\n=============== ADDITIONAL INSTRUCTIONS ===============\n{preamble}",
            current.take().unwrap_or_default()
        ));
        self
    }

    /// Set the maximum number of retries for the extractor.
    pub fn retries(mut self, retries: usize) -> Self {
        self.retries = retries;
        self
    }
}

impl AgentBuilder {
    /// Build an extractor of `T`, keeping the configured preamble as
    /// additional instructions after the extraction prompt. Use
    /// [`Self::without_preamble`] first to discard it.
    ///
    /// Replaces the schema, tool choice and output mode. Each extraction
    /// attempt requests one turn with the `submit` tool required.
    pub fn extractor<T>(mut self) -> Extractor<T>
    where
        T: JsonSchema + DeserializeOwned + WasmCompatSend + WasmCompatSync + 'static,
    {
        let instructions = self.config.spec_mut().preamble.take();
        let extractor = Extractor {
            agent: self
                .preamble("\
                    You are an AI assistant whose purpose is to extract structured data from the provided text.\n\
                    You will have access to a `submit` function that defines the structure of the data to extract from the provided text.\n\
                    Use the `submit` function to submit the structured data.\n\
                    Be sure to fill out every field and ALWAYS CALL THE `submit` function, even with default values!!!.
                ")
                .output_schema::<T>()
                .tool_choice(ToolChoice::Required)
                .output_mode(OutputMode::Tool)
                .build(),
            retries: 0,
            _t: PhantomData,
        };
        match instructions {
            Some(text) => extractor.append_preamble(&text),
            None => extractor,
        }
    }
}

#[cfg(test)]
mod tests;
