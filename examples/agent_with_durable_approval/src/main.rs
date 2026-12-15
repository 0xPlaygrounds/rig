//! Tool-call approval that survives a serialization boundary.
//!
//! When the model asks for tools, the example writes the whole [`AgentRun`] to a
//! JSON file and rebuilds it from that file before asking for a decision, so the
//! pause could span processes or days. Each call is approved (run it), denied (the
//! reason becomes the tool result), edited (run it with new JSON arguments), or
//! aborted (stop the run).
//!
//! An empty or unknown choice denies. EOF at the choice prompt aborts.
//! It is a UX step, not a security boundary, so enforce authorization in the tool.
//! Requires `OPENAI_API_KEY`. Run with `cargo run -p agent_with_durable_approval`.

use anyhow::Result;
use rig::completion::CompletionRequest;
use rig::providers::openai::{self, OpenAI};
use rig::run::{
    AgentRun, AgentRunStep, ExecCall, ModelTurn, ModelTurnOutcome, PendingToolCall, TurnPolicy,
};
use rig::tool::{Tool, ToolContext, ToolResult, ToolSet};
use serde::Deserialize;
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// One read-only tool and one side-effecting tool worth gating.
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
#[error("tool failed: {0}")]
struct ToolError(String);

#[derive(Deserialize)]
struct BalanceArgs {
    account: String,
}

struct GetBalance;

impl Tool for GetBalance {
    const NAME: &'static str = "get_balance";
    type Error = ToolError;
    type Args = BalanceArgs;
    type Output = String;

    fn description(&self) -> String {
        "Get the balance of an account.".to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": { "account": { "type": "string", "description": "Account id" } },
            "required": ["account"]
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        println!("   💰 [get_balance] -> {}", args.account);
        Ok(format!("account {} balance: $1000", args.account))
    }
}

#[derive(Deserialize)]
struct TransferArgs {
    to: String,
    amount: u64,
}

struct TransferFunds;

impl Tool for TransferFunds {
    const NAME: &'static str = "transfer_funds";
    type Error = ToolError;
    type Args = TransferArgs;
    type Output = String;

    fn description(&self) -> String {
        "Transfer funds to an account.".to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {
                "to": { "type": "string", "description": "Destination account id" },
                "amount": { "type": "integer", "description": "Amount in whole dollars" }
            },
            "required": ["to", "amount"]
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        // A real implementation would move money here.
        println!("   🏦 [transfer_funds] -> ${} to {}", args.amount, args.to);
        Ok(format!("transferred ${} to {}", args.amount, args.to))
    }
}

// ---------------------------------------------------------------------------
// Fail-closed stdin reader (None on EOF / closed stdin / read error).
// ---------------------------------------------------------------------------

async fn ask(prompt: &str) -> Option<String> {
    use std::io::Write;
    print!("{prompt}");
    let _ = std::io::stdout().flush();
    tokio::task::spawn_blocking(|| {
        let mut line = String::new();
        match std::io::stdin().read_line(&mut line) {
            Ok(0) | Err(_) => None,
            Ok(_) => Some(line.trim().to_owned()),
        }
    })
    .await
    .ok()?
}

// None aborts the run. Only the choice is case insensitive.
async fn review(call: &ExecCall, tools: &ToolSet) -> Option<ToolResult> {
    let name = call.name();
    let args = call.arguments().to_string();
    println!("\n⏸  approval required: {name}({args})");
    let choice = ask("     [a]pprove / [d]eny / [e]dit args / a[b]ort? ").await?;
    let args = match choice.to_ascii_lowercase().as_str() {
        "a" | "approve" => args,
        "e" | "edit" => {
            let edited = ask("     replacement JSON args (single line): ").await;
            let Some(Ok(value)) = edited.as_deref().map(serde_json::from_str::<Value>) else {
                println!("     ! no valid JSON; denying instead");
                return Some(ToolResult::skipped(
                    "denied: the reviewer supplied no valid JSON to edit with",
                ));
            };
            value.to_string()
        }
        "d" | "deny" => {
            let reason = ask("     reason (shown to the model): ")
                .await
                .filter(|r| !r.is_empty())
                .unwrap_or_else(|| "denied by the human reviewer".to_string());
            return Some(ToolResult::skipped(reason));
        }
        "b" | "abort" => return None,
        _ => return Some(ToolResult::skipped("denied: no clear approval given")),
    };
    Some(tools.execute(name, args, &mut ToolContext::new()).await)
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = OpenAI::from_env()?.completion(openai::GPT_4O);
    let preamble = "You are a banking assistant. Use the tools to carry out the user's request. \
                    Call one tool at a time.";
    let mut tools = ToolSet::default();
    tools.add_tool(GetBalance);
    tools.add_tool(TransferFunds);
    // Every turn advertises the entire fixed registry without forcing a choice.
    let policy = TurnPolicy::new(tools.names().map(str::to_owned).collect(), None, None)?;

    let prompt = "Check the balance of account A-1, then transfer $500 to account B-2.";
    println!("User: {prompt}");

    // Where the suspended run is checkpointed between approval rounds.
    let state_path = std::env::temp_dir().join("rig_durable_approval.json");
    let _ = std::fs::remove_file(&state_path);

    let mut run = AgentRun::new(prompt).max_turns(10);

    loop {
        match run.next_step()? {
            AgentRunStep::CallModel {
                prompt,
                history,
                turn,
            } => {
                println!("\n→ model call #{turn}");
                let request = CompletionRequest::new(prompt)
                    .messages(history)
                    .preamble(preamble)
                    .tools(tools.tool_definitions());
                let reply = ModelTurn::from_response(model.call(request).await?, policy.clone());
                if let ModelTurnOutcome::NeedsResolution(context) = run.model_response(reply)? {
                    eprintln!("model called unknown tool `{}`", context.tool_name);
                    run.resolve_unhandled_invalid_tool_call()?;
                }
            }

            AgentRunStep::CallTools { .. } => {
                // Review only tickets reissued from the trusted checkpoint.
                std::fs::write(&state_path, serde_json::to_vec_pretty(&run)?)?;
                println!("\n💾 run suspended to {}", state_path.display());

                run = serde_json::from_slice(&std::fs::read(&state_path)?)?;
                let AgentRunStep::CallTools { calls } = run.next_step()? else {
                    anyhow::bail!("resumed run must re-emit the pending tool calls");
                };

                for call in calls {
                    let answer = match call {
                        PendingToolCall::Execute(call) => {
                            let Some(result) = review(&call, &tools).await else {
                                let _ = std::fs::remove_file(&state_path);
                                println!("\nrun aborted by the reviewer");
                                return Ok(());
                            };
                            call.answer(result)
                        }
                        PendingToolCall::Malformed(call) => call.answer(None),
                        other => anyhow::bail!("unsupported pending call {other:?}"),
                    };
                    run.answer(answer)?;
                }

                let _ = std::fs::remove_file(&state_path);
            }

            AgentRunStep::Done(response) => {
                println!("\n✓ {}", response.output());
                return Ok(());
            }
        }
    }
}
