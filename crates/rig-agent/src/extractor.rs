//! Typed extraction through an agent's `submit` output tool, with configurable retries.
//!
//! ```no_run
//! use rig_agent::Agent;
//! use rig_core::{Model, providers::openai::{self, OpenAI}};
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! #[derive(serde::Deserialize, serde::Serialize, schemars::JsonSchema)]
//! struct Person { name: String, age: u8 }
//! let model = OpenAI::from_env()?.completion(openai::GPT_4O);
//! let extractor = Agent::new(model).extractor::<Person>().retries(2);
//! let person = extractor.extract("John is 30.").await?.output;
//! # Ok(())
//! # }
//! ```

use std::marker::PhantomData;

use schemars::JsonSchema;
use serde::de::DeserializeOwned;

use rig_core::{
    message::{Message, ToolChoice},
    wasm_compat::WasmCompatSend,
};

use crate::agent::{Agent, AgentBuilder, AgentRunner, OutputMode, TypedOutput};

const SUBMIT_TOOL_NAME: &str = "submit";
const PREAMBLE: &str = "\
                    You are an AI assistant whose purpose is to extract structured data from the provided text.\n\
                    You will have access to a `submit` function that defines the structure of the data to extract from the provided text.\n\
                    Use the `submit` function to submit the structured data.\n\
                    Be sure to fill out every field and ALWAYS CALL THE `submit` function, even with default values!!!.
                ";

/// A reusable one-turn submit-tool configuration for `T`.
pub struct Extractor<T> {
    agent: Agent,
    retries: usize,
    _t: PhantomData<fn() -> T>,
}

impl AgentBuilder {
    /// Build an extractor with this agent's tools, hooks and context.
    /// Replaces the preamble, output schema, tool choice and output mode.
    pub fn extractor<T>(self) -> Extractor<T>
    where
        T: JsonSchema + DeserializeOwned + WasmCompatSend,
    {
        self.build().extractor()
    }
}

impl Agent {
    /// Configure this agent to extract `T` using the required `submit` tool.
    /// Replaces the preamble, output schema, tool choice and output mode.
    /// Add task instructions with [`Extractor::append_preamble`].
    pub fn extractor<T>(mut self) -> Extractor<T>
    where
        T: JsonSchema + DeserializeOwned + WasmCompatSend,
    {
        let spec = self.config.spec_mut();
        spec.preamble = Some(PREAMBLE.to_owned());
        spec.output_schema = Some(rig_core::completion::OutputSchema::new(
            schemars::schema_for!(T),
        ));
        spec.tool_choice = Some(ToolChoice::Required);
        spec.output_mode = OutputMode::Tool;
        Extractor {
            agent: self,
            retries: 0,
            _t: PhantomData,
        }
    }
}

impl<T: JsonSchema + DeserializeOwned + WasmCompatSend> Extractor<T> {
    /// Extract `T` from `text`. Accept the submit arguments or a complete JSON
    /// answer when the provider uses native structured output instead.
    /// The run can override the model, history and retry budget.
    pub fn extract(&self, text: impl Into<Message>) -> AgentRunner<TypedOutput<T>> {
        let runner = self.agent.prompt(text).max_turns(1).output_tool(
            SUBMIT_TOOL_NAME,
            "Submit the structured data you extracted from the provided text.",
            false,
        );
        AgentRunner::<TypedOutput<T>>::output_tool(runner).retries(self.retries)
    }

    /// Append task instructions after the fixed extraction prompt.
    pub fn append_preamble(mut self, preamble: &str) -> Self {
        let instructions = self
            .agent
            .config
            .spec_mut()
            .preamble
            .get_or_insert_default();
        instructions.push_str("\n\n=============== ADDITIONAL INSTRUCTIONS ===============\n");
        instructions.push_str(preamble);
        self
    }

    /// Set the default number of additional attempts per input.
    pub fn retries(mut self, retries: usize) -> Self {
        self.retries = retries;
        self
    }
}

#[cfg(test)]
mod tests;
