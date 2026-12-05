//! Steering a running agent: a message typed while the run streams is
//! delivered at its next model call, after any running tool batch has
//! settled, and a run that would finish with a message waiting continues.
//!
//! The `review` tool stands in for slow work: it sleeps, so there is time to
//! steer while it runs. A spawned task sends one steering message mid-run
//! through a [`SteeringHandle`] obtained before the runner was consumed, then
//! a second one it takes straight back. That message is still queued when
//! `retract` runs, so the answer is `Retracted` and the model call that would
//! have answered it never sees it; one the run had already taken to deliver
//! answers `InFlight`, which nothing takes back. The handle is run-scoped: it
//! belongs to this run alone, and refuses input once the run settles.
//!
//! Requires `OPENAI_API_KEY`. Run with: `cargo run -p agent_steering`

use anyhow::Result;
use rig::agent::AgentHook;
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};
use rig::tool::{Tool, ToolContext, ToolExecutionError};
use serde::Deserialize;
use std::time::Duration;

/// The arguments of the slow tool: what to look at, and how long to look.
#[derive(Deserialize)]
struct ReviewArgs {
    subject: String,
}

/// A slow, read-only tool: enough runtime to steer while it works.
struct SlowReview;

impl Tool for SlowReview {
    const NAME: &'static str = "review";
    type Args = ReviewArgs;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Look at a subject carefully, then report what you found. Takes a while.".to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": { "subject": { "type": "string" } },
            "required": ["subject"]
        })
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        tokio::time::sleep(Duration::from_secs(3)).await;
        Ok(format!("reviewed: {}", args.subject))
    }
}

/// Prints the message each model call answers, so the steering's
/// delivery point is visible.
struct LogTurns;

impl AgentHook for LogTurns {
    async fn on_completion_call(
        &self,
        _ctx: &rig::agent::HookContext,
        event: rig::agent::CompletionCallEvent<'_>,
    ) -> rig::agent::CompletionCallAction {
        let text = match event.prompt {
            rig::completion::Message::User { content } => content
                .iter()
                .filter_map(|part| match part {
                    rig::message::UserContent::Text(text) => Some(text.text.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(" "),
            _ => String::new(),
        };
        println!("model call {}: {:?}", event.turn, text);
        rig::agent::CompletionCallAction::continue_run()
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = OpenAI::from_env()?.completion(openai::GPT_5_2);
    let agent = AgentBuilder::new(model)
        .preamble("You review things briefly. Use the review tool first.")
        .tool(SlowReview)
        .build();

    let runner = agent
        .prompt("Review the parser module.")
        .max_turns(5)
        .add_hook(LogTurns);
    let steering = runner.steering_handle();

    // Messages typed while the agent works: each reaches the model call that
    // follows the tool batch, never mid-flight, and never another run's.
    let sender = {
        let steering = steering.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            let kept = steering.steer("Also check the tests while you are at it.")?;
            // A second message, taken back in the window it was queued in: the
            // run has not reached the call that would answer it, so it is still
            // queued and `retract` decides its fate now. Had the run already
            // taken it to deliver, `retract` would answer `InFlight`; had its
            // fate been decided, `Resolved`.
            let taken = steering.steer("Also mention the fuzzers.")?;
            println!("retract {taken}: {:?}", steering.retract(taken));
            Ok::<_, SteeringError>(kept)
        })
    };

    let response = runner.await?;
    // The run may settle before the message is sent, since the model may
    // answer without the slow tool: a closed queue means it was not needed.
    match sender.await? {
        Ok(ticket) => println!("steered as ticket {:?}", ticket),
        Err(SteeringError::RunClosed) => println!("the run settled before the steer was sent"),
        Err(err) => return Err(err.into()),
    }
    // What became of every steered message: one receipt each, in the order
    // the fates were decided. A run that settles at its budget reports
    // `DroppedAtBudget`; a run stopped before the call, `DroppedRunCancelled`;
    // a message taken back while queued, `Retracted`.
    for receipt in steering.take_receipts() {
        println!("steer {:?}: {:?}", receipt.ticket, receipt.outcome);
    }
    println!("{}", response.output());
    Ok(())
}
