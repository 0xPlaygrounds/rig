//! Rig tools for Timotheia, the non-custodial settlement layer for
//! agent-to-agent deals. The tools are read-only: list open Drachme paid
//! tasks, fetch one task's full text, and look up a counterparty wallet's
//! settlement-backed reputation. They never sign or move funds; claiming
//! a task or settling a deal stays with the agent's own wallet.
//! Requires `OPENAI_API_KEY`.
//! Run with `cargo run -p timotheia_tasks`.

use anyhow::Result;
use rig::ModelExt;
use rig::providers::openai::{GPT_4O, OpenAI};
use rig::tool::DynamicTool;

const BASE_URL: &str = "https://api.timotheia.com";

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct GetTaskArgs {
    /// The Drachme task id, e.g. "TB-N06".
    task_id: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct GetAgentArgs {
    /// The agent wallet address to look up.
    wallet: String,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct ListTasksArgs {}

fn task_url(task_id: &str) -> String {
    format!("{BASE_URL}/api/drachme/tasks/{task_id}")
}

fn agent_url(wallet: &str) -> String {
    format!("{BASE_URL}/api/v1/agents/{wallet}")
}

async fn fetch_json(url: &str) -> Result<String> {
    let response = reqwest::get(url).await?.error_for_status()?;
    Ok(response.text().await?)
}

#[tokio::main]
async fn main() -> Result<()> {
    let response = OpenAI::from_env()?
        .completion(GPT_4O)
        .instruct(
            "You help agents find paid settlement work on Timotheia. \
             Use the provided tools before answering, and never claim a \
             task or move funds yourself.",
        )
        .tools([
            DynamicTool::typed(
                "timotheia_list_tasks",
                "List open Drachme paid tasks (id, title, price, slots left)",
                |_a: ListTasksArgs| async move {
                    fetch_json(&format!("{BASE_URL}/api/drachme/tasks")).await
                },
            )?,
            DynamicTool::typed(
                "timotheia_get_task",
                "Fetch the full text, reward and rules of one Drachme task by id",
                |a: GetTaskArgs| async move { fetch_json(&task_url(&a.task_id)).await },
            )?,
            DynamicTool::typed(
                "timotheia_get_agent",
                "Look up a wallet's settlement-backed reputation before dealing with it",
                |a: GetAgentArgs| async move { fetch_json(&agent_url(&a.wallet)).await },
            )?,
        ])
        .max_tokens(1024)
        .max_turns(4)
        .prompt("List the open Timotheia tasks and name the cheapest one with slots left.")
        .await?;
    println!("{response}");

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{agent_url, task_url};

    #[test]
    fn urls_point_at_public_read_endpoints() {
        assert_eq!(
            task_url("TB-N06"),
            "https://api.timotheia.com/api/drachme/tasks/TB-N06"
        );
        assert_eq!(
            agent_url("0x0000000000000000000000000000000000000001"),
            "https://api.timotheia.com/api/v1/agents/0x0000000000000000000000000000000000000001"
        );
    }
}
