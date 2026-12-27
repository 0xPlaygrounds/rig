use rig::error::ProviderError;
use rig::prelude::*;
use rig::{
    agent::Agent,
    completion::PromptError,
    extractor::Extractor,
    message::Message,
    providers::anthropic::{self, Anthropic},
    rig_tool,
    tool::ToolExecutionError,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

const CHAIN_OF_THOUGHT_PROMPT: &str = "
You are an assistant that extracts reasoning steps from a given prompt.
Do not return text, only return a tool call.
";

#[derive(Deserialize, Serialize, Debug, Clone, JsonSchema)]
struct ChainOfThoughtSteps {
    steps: Vec<String>,
}

struct ReasoningAgent {
    chain_of_thought_extractor: Extractor<ChainOfThoughtSteps>,
    executor: Agent,
}

impl ReasoningAgent {
    async fn prompt(&self, prompt: impl Into<Message> + Send) -> Result<String, PromptError> {
        let prompt: Message = prompt.into();
        let chat_history = vec![prompt.clone()];
        let extracted = self
            .chain_of_thought_extractor
            .extract(prompt)
            .await
            .map_err(|e| {
                tracing::error!("Extraction error: {:?}", e);
                ProviderError::Provider("".into())
            })?
            .output;
        if extracted.steps.is_empty() {
            return Ok("No reasoning steps provided.".into());
        }
        let mut reasoning_prompt = String::new();
        for (i, step) in extracted.steps.iter().enumerate() {
            reasoning_prompt.push_str(&format!("Step {}: {}\n", i + 1, step));
        }
        let response = self
            .executor
            .prompt(reasoning_prompt.as_str())
            .history(&chat_history)
            .max_turns(20)
            .await?;
        tracing::info!(
            "full chat history generated: {}",
            serde_json::to_string_pretty(&response.messages)
                .unwrap_or_else(|_| "<failed to serialize chat history>".to_string())
        );
        Ok(response.output())
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_target(false)
        .init();

    // The Anthropic client, from `ANTHROPIC_API_KEY`.
    let anthropic_client = Anthropic::from_env()?;
    // One model serves the extractor and the executor: erase it once, clone the handle.
    let model = anthropic_client
        .completion(anthropic::completion::CLAUDE_SONNET_4_6)
        .erase();
    let agent = ReasoningAgent {
        chain_of_thought_extractor: AgentBuilder::new(model.clone())
            .extractor()
            .append_preamble(CHAIN_OF_THOUGHT_PROMPT),

        executor: AgentBuilder::new(model)
            .preamble(
                "You are an assistant here to help the user select which tool is most appropriate to perform arithmetic operations.
                Follow these instructions closely.
                1. Consider the user's request carefully and identify the core elements of the request.
                2. Select which tool among those made available to you is appropriate given the context.
                3. This is very important: never perform the operation yourself.
                4. When you think you've finished calling tools for the operation, present the final result from the series of tool calls you made.
                "
            )
            .tool(Add)
            .tool(Subtract)
            .tool(Multiply)
            .tool(Divide)
            .build(),
    };

    // Prompt the agent and print the response
    let result = agent
        .prompt("Calculate ((15 + 25) * (100 - 50)) / (200 / (10 + 10))")
        .await?;

    println!("\n\nReasoning Agent Chat History: {result}");

    Ok(())
}

/// Add x and y together
#[rig_tool]
fn add(
    /// The first number to add
    x: i32,
    /// The second number to add
    y: i32,
) -> Result<i32, ToolExecutionError> {
    Ok(x + y)
}

/// Subtract y from x (i.e.: x - y)
#[rig_tool]
fn subtract(
    /// The number to subtract from
    x: i32,
    /// The number to subtract
    y: i32,
) -> Result<i32, ToolExecutionError> {
    Ok(x - y)
}

/// Compute the product of x and y (i.e.: x * y)
#[rig_tool]
fn multiply(
    /// The first factor in the product
    x: i32,
    /// The second factor in the product
    y: i32,
) -> Result<i32, ToolExecutionError> {
    Ok(x * y)
}

/// Compute the Quotient of x and y (i.e.: x / y). Useful for ratios.
#[rig_tool]
fn divide(
    /// The Dividend of the division. The number being divided
    x: i32,
    /// The Divisor of the division. The number by which the dividend is being divided
    y: i32,
) -> Result<i32, ToolExecutionError> {
    if y == 0 {
        Err(ToolExecutionError::other("Division by zero"))
    } else {
        Ok(x / y)
    }
}
