# Errors, retries, tests

## What a run returns

`agent.prompt(..)` fails with `PromptError`. The enum is non-exhaustive.

| Variant | Meaning |
|---|---|
| `Provider(ProviderError)`, `Report(ErrorReport)` | a request failed. Read both through `failure_class()` |
| `MaxTurns` | the budget ran out. Raise it, or find out why the model keeps calling tools |
| `UnknownToolCall` | the model named a tool that does not exist |
| `OutputSchemaMismatch` | the answer missed the schema after its retries |
| `Cancelled` | a hook stopped the run, or retrieval failed. `reason` tells which |
| `Memory` | the store failed. After a failed save, `response` holds the answer |

`FailureClass` says what to do next: `RateLimited`, `Overloaded`, `Transport` and `Timeout` can pass
later. `Final`, `Auth`, `Refusal`, `ModelUnavailable` and `ContextOverflow` cannot without a change.
`Cancelled` came from your side.

## Retries

rig retries nothing unless you ask. Two places:

- `RetryPolicy` as a layer on the model (see `models.md`) repeats one request.
- `.turn_retry(RetryPolicy::new(2))` on an agent repeats a failed model turn, as long as no tool has
  run and no answer text was streamed.

```rust
use std::time::Duration;

use rig::driver::{Backoff, RetryPolicy};
use rig::prelude::*;
use rig::test_utils::MockTurn;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let overloaded = axum::http::StatusCode::SERVICE_UNAVAILABLE;
    let model = Model::from_turns([
        MockTurn::provider_response_error(overloaded, "busy", "req-1"),
        MockTurn::text("done"),
    ]);
    let retry = RetryPolicy::new(2).with_backoff(Backoff::fixed(Duration::from_millis(1)));
    let agent = AgentBuilder::new(model.clone()).turn_retry(retry).build();

    assert_eq!(agent.prompt("hi").await?.output(), "done");
    assert_eq!(model.request_count(), 2);
    Ok(())
}
```

Do not wrap `agent.prompt(..)` in a loop of your own when the agent has tools with side effects. The
new run starts from the prompt and calls them again.

## Answering over HTTP

Log the error and send a constant text. The provider's message can repeat the prompt.

```rust
use axum::http::StatusCode;
use rig::completion::PromptError;
use rig::error::FailureClass;

fn status(error: &PromptError) -> StatusCode {
    let class = match error {
        PromptError::Provider(error) => error.failure_class(),
        PromptError::Report(report) => report.failure_class(),
        _ => return StatusCode::INTERNAL_SERVER_ERROR,
    };
    match class {
        FailureClass::RateLimited => StatusCode::TOO_MANY_REQUESTS,
        FailureClass::Overloaded | FailureClass::Transport | FailureClass::Timeout => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        // A rejected key or a request the provider refuses is a fault of this service.
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn main() {
    let limited = PromptError::from(rig::ProviderError::from_http_response(
        StatusCode::TOO_MANY_REQUESTS,
        "slow down",
    ));
    assert_eq!(status(&limited), StatusCode::TOO_MANY_REQUESTS);
}
```

Give a hook that refuses a request its own constant reason, and map `Cancelled` with that reason to
a 400.

## Tests without a provider

Enable `test-utils` in `[dev-dependencies]`. `Model::from_turns` plays a script, and a clone of it
shows what the agent sent. In a crate the body below is a `#[tokio::test]`.

```rust
use rig::prelude::*;
use rig::serde_json::json;
use rig::test_utils::MockTurn;
use rig::tool::ToolExecutionError;

/// Add two numbers.
#[rig::rig_tool]
fn add(x: i64, y: i64) -> Result<i64, ToolExecutionError> {
    Ok(x + y)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::from_turns([
        MockTurn::tool_call("call_1", "add", json!({ "x": 2, "y": 3 })),
        MockTurn::text("5"),
    ]);
    let agent = AgentBuilder::new(model.clone())
        .tool(Add)
        .max_turns(2)
        .build();

    assert_eq!(agent.prompt("What is 2 + 3?").await?.output(), "5");
    assert_eq!(model.request_count(), 2);
    let requests = model.requests();
    let first = requests.first().ok_or("no request")?;
    assert_eq!(first.tools.len(), 1);
    Ok(())
}
```

- `Model::text("..")` scripts one answer, `Model::from_stream_turns(..)` a streamed one.
- Each request takes one turn. A script that is too short fails the run.
- `MockTurn::provider_response_error(status, body, request_id)` scripts a failure.
- `MockEmbeddings::model()` gives every text the same vector. It tests the plumbing, not the ranking.
- Assert on what your code sent and on what the tools did. The text of a scripted answer proves
  nothing. The quality of a real model's answers needs a separate, paid evaluation.

## Telemetry

rig emits `tracing` spans with the OpenTelemetry GenAI names. Set `.name(..)` on each agent, or its
spans cannot be told apart. `record_content_telemetry(true)` adds prompts, tool arguments and answers
to the spans. It is off by default: switch it on for one agent or one run, not for a whole service.
