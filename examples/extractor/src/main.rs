//! Demonstrates typed extraction and extraction with usage metadata.
//! Requires `OPENAI_API_KEY`.
//! Run it to compare a plain structured extraction with a usage-aware one.

use anyhow::Result;
use rig::AgentBuilder;
use rig::providers::openai::{GPT_4O, OpenAI};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, JsonSchema, Serialize)]
struct Person {
    #[schemars(required)]
    first_name: Option<String>,
    #[schemars(required)]
    last_name: Option<String>,
    #[schemars(required)]
    job: Option<String>,
}

const FIRST_INPUT: &str = "Hello my name is John Doe! I am a software engineer.";
const SECOND_INPUT: &str = "Jane Smith is a data scientist.";

#[tokio::main]
async fn main() -> Result<()> {
    let model = OpenAI::from_env()?.completion(GPT_4O);
    let extractor = AgentBuilder::new(model).extractor::<Person>();

    let person = extractor.extract(FIRST_INPUT).await?.output;
    println!("{}", serde_json::to_string_pretty(&person)?);

    let response = extractor.extract(SECOND_INPUT).await?;
    println!("{}", serde_json::to_string_pretty(&response.output)?);
    println!("total tokens: {}", response.usage.total_tokens.unwrap_or(0));

    Ok(())
}
