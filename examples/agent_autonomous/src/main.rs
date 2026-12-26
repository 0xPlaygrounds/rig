//! Demonstrates an autonomous extractor loop that keeps feeding its own output back in.
//! Requires `OPENAI_API_KEY`.
//! Run it to watch the extractor keep counting upward until the stop condition is met.

use anyhow::Result;
use rig::operation::Completion;
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};

use schemars::JsonSchema;

#[derive(Debug, serde::Deserialize, JsonSchema, serde::Serialize)]
struct Counter {
    /// The latest counter value produced by the extractor.
    number: u32,
}

const TARGET_NUMBER: u32 = 2000;
const STEP_DELAY: std::time::Duration = std::time::Duration::from_secs(1);

fn build_counter_extractor(
    model: impl Into<DynModel<Completion>>,
) -> rig::extractor::Extractor<Counter> {
    rig::AgentBuilder::new(model).extractor().append_preamble(
        "
            Add a random whole number between 1 and 64 to the number you receive.
            Return only the updated number.
        ",
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    let extractor = build_counter_extractor(OpenAI::from_env()?.completion(openai::GPT_4O));
    let mut current_number = 0;
    let mut step = 1;
    let mut interval = tokio::time::interval(STEP_DELAY);

    loop {
        let next_number = extractor
            .extract(current_number.to_string())
            .await?
            .output
            .number;
        // The extractor checks the reply's shape, not its arithmetic. The model
        // sometimes returns only the number it meant to add.
        if next_number < current_number {
            println!("Step {step}: {current_number} -> {next_number} (rejected: lower)");
        } else {
            println!("Step {step}: {current_number} -> {next_number}");
            current_number = next_number;
        }

        if current_number >= TARGET_NUMBER {
            break;
        }

        step += 1;
        interval.tick().await;
    }

    println!("Finished with number: {current_number}");

    Ok(())
}
