use rig::prelude::*;
use rig::providers::anthropic::{self, Anthropic};
use rig::rig_tool;
use rig::tool::ToolExecutionError;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::DEBUG)
        .with_target(false)
        .init();

    // Create Anthropic client
    let openai_client = Anthropic::from_env()?;

    // Create RAG agent with a single context prompt and a dynamic tool source
    let agent = AgentBuilder::new(openai_client.completion(anthropic::completion::CLAUDE_SONNET_4_6))
        .preamble(
            "You are an assistant here to help the user select which tool is most appropriate to perform arithmetic operations.
            Follow these instructions closely.
            1. Consider the user's request carefully and identify the core elements of the request.
            2. Select which tool among those made available to you is appropriate given the context.
            3. This is very important: never perform the operation yourself.
            "
        )
        .tool(Add)
        .tool(Subtract)
        .tool(Multiply)
        .tool(Divide)
        .build();

    // Prompt the agent and print the response
    let result = agent
        .prompt("Calculate 5 - 2 = ?. Describe the result to me.")
        .max_turns(20)
        .await?
        .output();

    println!("\n\nOpenAI Calculator Agent: {result}");

    // Prompt the agent again and print the response
    let result = agent
        .prompt("Calculate (3 + 5) / 9  = ?. Describe the result to me.")
        .max_turns(20)
        .await?
        .output();

    println!("\n\nOpenAI Calculator Agent: {result}");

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
