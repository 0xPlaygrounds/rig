//! Demonstrates adding small context documents directly to an agent.
//! Requires `COHERE_API_KEY`.
//! Run it to see the model answer from the supplied in-memory facts.

use anyhow::Result;
use rig::AgentBuilder;
use rig::providers::cohere::{COMMAND_A_03_2025, Cohere};

const CONTEXT_DOCS: [&str; 3] = [
    "Definition of a *flurbo*: A flurbo is a green alien that lives on cold planets.",
    "Definition of a *glarb-glarb*: A glarb-glarb is an ancient tool used by the ancestors of the inhabitants of planet Jiro to farm the land.",
    "Definition of a *linglingdong*: A term used by inhabitants of the far side of the moon to describe humans.",
];

#[tokio::main]
async fn main() -> Result<()> {
    let model = Cohere::from_env()?.completion(COMMAND_A_03_2025);
    let response = CONTEXT_DOCS
        .into_iter()
        .fold(AgentBuilder::new(model), AgentBuilder::context)
        .prompt("What does \"glarb-glarb\" mean?")
        .await?;
    println!("{response}");

    Ok(())
}
