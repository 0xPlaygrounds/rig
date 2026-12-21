//! Demonstrates a Timotheia tool on a Rig agent: fetch settlement recipes.
//! Requires `OPENAI_API_KEY`.
//! Run it to see the model pick the recipe for paying an unknown agent,
//! instead of answering from scratch.

use anyhow::Result;
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::DynamicTool;

mod timotheia;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TimotheiaRecipesArgs {
    /// Recipe id, for example `pay-unknown-agent`. Leave empty to list all recipes.
    id: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct(
            "You help agents settle payments through Timotheia. \
             Use the timotheia_recipes tool to find the right recipe before answering.",
        )
        .tools([DynamicTool::typed(
            "timotheia_recipes",
            "Fetch Timotheia settlement recipes. Use it when an agent must pay another agent it does not trust and needs the escrow, milestone, dispute-window, or swap recipe for the job. Pass a recipe id for the exact steps, or leave it empty to list all recipes. Read-only: it never signs, moves funds, or needs a wallet.",
            |args: TimotheiaRecipesArgs| async move {
                timotheia::fetch_recipes(&reqwest::Client::new(), args.id.as_deref()).await
            },
        )?])
        .max_tokens(1024)
        .max_turns(2)
        .prompt(
            "I must pay an agent I have never dealt with for research. \
             Which Timotheia recipe fits, and what are its exact steps?",
        )
        .await?;
    println!("{response}");

    Ok(())
}
