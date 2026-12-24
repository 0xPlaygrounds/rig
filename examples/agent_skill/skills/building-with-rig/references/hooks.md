# Hooks

A hook sees each step of a run and can change or stop it. Implement `AgentHook` and override only
the methods you need. Add it with `.add_hook(..)` on the builder or on one run.

| Method | Can return |
|---|---|
| `on_run_start` | `HookAction::Continue`, `rewrite(prompt)`, `stop(reason)` |
| `on_model_select` (not async) | `Continue`, `select(label)`, `stop(reason)` |
| `on_completion_call` | `Continue`, `HookAction::Apply(RequestPatch)`, `stop(reason)` |
| `on_dispatch`, before each tool call and model request | `DispatchAction::proceed()`, `skip(reason)`, `stop(reason)`, `rewrite_tool_args(kind, args)` |
| `on_outcome`, after each of them | `OutcomeAction::proceed()`, `rewrite_tool_result(&event, text)`, `stop(reason)` |
| `on_model_turn_finished` | `Continue`, `repeat()`, `retry_with_feedback(text)`, `stop(reason)` |
| `on_invalid_tool_call` | `None`, or `Some(InvalidToolCallAction::..)` |
| `on_text_delta`, `on_reasoning_delta`, `on_tool_call_delta` | `Continue`, `stop(reason)` |
| `on_run_settled` | nothing, it only observes |

## Allow or refuse a tool call

```rust
use rig::agent::{AgentHook, DispatchAction, DispatchEvent, HookContext};
use rig::prelude::*;
use rig::serde_json::{Value, from_str, json};
use rig::test_utils::MockTurn;
use rig::tool::ToolExecutionError;

/// Send money to an account.
#[rig::rig_tool]
async fn transfer(to: String, amount: u64) -> Result<String, ToolExecutionError> {
    Ok(format!("sent {amount} to {to}"))
}

struct TransferLimit(u64);

impl AgentHook for TransferLimit {
    async fn on_dispatch(&self, _: &HookContext, event: DispatchEvent<'_>) -> DispatchAction {
        // Model requests pass here too. They have no tool name.
        if event.tool_name() != Some("transfer") {
            return DispatchAction::proceed();
        }
        let args = event
            .tool_args()
            .and_then(|args| from_str::<Value>(args).ok());
        match args.and_then(|args| args.get("amount")?.as_u64()) {
            Some(amount) if amount <= self.0 => DispatchAction::proceed(),
            _ => DispatchAction::skip(format!("transfers above {} need a person", self.0)),
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::from_turns([
        MockTurn::tool_call("call_1", "transfer", json!({ "to": "bob", "amount": 900 })),
        MockTurn::text("That needs a person."),
    ]);
    let agent = AgentBuilder::new(model.clone())
        .tool(Transfer)
        .add_hook(TransferLimit(100))
        .max_turns(2)
        .build();
    agent.prompt("Send Bob 900.").await?;

    let requests = model.requests();
    let result = format!("{:?}", requests.last().and_then(|r| r.chat_history.last()));
    assert!(result.contains("need a person"));
    Ok(())
}
```

`skip` gives the model the reason as the tool result, so it can explain or try something else.
`stop` ends the run with `PromptError::Cancelled`. On a model request use `stop`, not `skip`.

A hook is a policy in the same process as the agent. The tool, or the service it calls, still has to
check that the user may do this.

For an approval that takes hours or happens in another process, drive the run yourself with
`model.drive(&mut run, &spec, &definitions)`. The run is serializable between steps. See the
`agent_with_durable_approval` example in the rig repository.

## Change one request

`on_completion_call` returns a `RequestPatch` for that request only.

```rust,no_run
use rig::agent::{AgentHook, CompletionCallEvent, HookAction, HookContext, RequestPatch};
use rig::message::ToolChoice;

/// Makes the model answer on the last request of the budget.
struct AnswerAtTheEnd {
    max_turns: usize,
}

impl AgentHook for AnswerAtTheEnd {
    async fn on_completion_call(
        &self,
        ctx: &HookContext,
        _: CompletionCallEvent<'_>,
    ) -> HookAction<RequestPatch> {
        if ctx.turn() < self.max_turns {
            return HookAction::Continue;
        }
        HookAction::Apply(RequestPatch::new().tool_choice(ToolChoice::None))
    }
}
```

Forcing a tool on every turn loops until the budget is gone. Force it on turn 1 only, and only on a
model that takes a forced tool (see `models.md`).

Recent Claude models tie their thinking to the system prompt, the tools and the messages before it.
On Anthropic's own API rig asks for thinking that no longer matches to be dropped, so a patch to
`preamble`, `active_tools` or `history` in the middle of a conversation costs the model its earlier
reasoning. `tool_choice` and `max_tokens` do not.

## Order

Hooks run in the order they were added, the agent's before the run's.

- Rewrites and model selections chain: a later hook sees the earlier result. Request patches merge: a
  later hook does not see the earlier patch, and for one field the last value wins.
- A skip or a stop ends the chain. Put a hook that must see everything first.
- A hook that overrides `observes` is not called for a kind it answers `false` to. It then cannot
  block that kind either.

Hooks are awaited, so a slow hook slows the run. For state shared between hooks of one run use
`ctx.scratchpad()`.

## Calls to tools that do not exist

By default an unknown tool name fails the run with `PromptError::UnknownToolCall`. Return
`Some(InvalidToolCallAction::retry("Use one of: .."))` from `on_invalid_tool_call` to tell the model,
and set `.max_invalid_tool_call_retries(n)` on the run. It is 0 by default. Arguments that are not a
JSON object do not fail the run: rig answers them with an error the model can read.
