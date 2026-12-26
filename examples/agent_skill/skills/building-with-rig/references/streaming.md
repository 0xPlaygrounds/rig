# Streaming

## Only the text

`stream_text` calls a closure with each fragment and returns the complete response.

```rust,no_run
use rig::prelude::*;

async fn tell(agent: &Agent, prompt: &str) -> Result<(), PromptError> {
    let response = agent
        .prompt(prompt)
        .stream_text(|text| print!("{text}"))
        .await?;
    println!("\n{:?} tokens", response.usage.total_tokens);
    Ok(())
}
```

The text is provisional. It can come before a tool call, or belong to a turn a hook rejects.

## Every event

`stream()` starts nothing until it is polled. Errors arrive as items, and an `Err` is the last item.

```rust,no_run
use futures::StreamExt;
use rig::agent::MultiTurnStreamItem;
use rig::prelude::*;
use rig::streaming::{Item, StreamEvent};

async fn show(agent: &Agent, prompt: &str) -> Result<(), PromptError> {
    let mut stream = agent.prompt(prompt).max_turns(3).stream();
    while let Some(item) = stream.next().await {
        match item? {
            MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Text {
                text,
                ..
            })) => print!("{text}"),
            MultiTurnStreamItem::ToolExecutionStarted { tool_call } => {
                println!("\n[running {}]", tool_call.function.name);
            }
            MultiTurnStreamItem::ModelTurnRetried { .. } => println!("\n[starting over]"),
            MultiTurnStreamItem::FinalResponse(response) => {
                println!("\n{} requests", response.requests());
            }
            _ => {} // the enum is non-exhaustive
        }
    }
    Ok(())
}
```

- Show `ToolExecutionStarted` and `ToolResultItem` as progress. Record `ToolResult`: it arrives once
  all calls of the turn have settled.
- `ToolResult` does not prove that a tool ran, because a hook may have skipped it.
  `ToolExecutionCommitted` does.
- After `ModelTurnRetried`, discard what you displayed for that turn.
- To keep the conversation, append `response.messages` of the `FinalResponse` to your history. It
  excludes the history you sent. `chat.stream_text(..)` does this for you.

To cancel, drop the stream. Work a tool has already done stays done. To slow the producer down, stop
polling.

## Over HTTP

Server-sent events with axum. The agent is built once and shared. The client gets a constant text
on failure, and the details go to the log.

```rust,no_run
use std::convert::Infallible;
use std::time::Duration;

use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use futures::{Stream, StreamExt, future};
use rig::agent::MultiTurnStreamItem;
use rig::prelude::*;
use rig::streaming::{Item, StreamEvent};

async fn chat(
    State(agent): State<Agent>,
    prompt: String,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let deadline = tokio::time::sleep(Duration::from_secs(300));
    let events = agent
        .prompt(prompt)
        .max_turns(3)
        .stream()
        .filter_map(|item| {
            future::ready(match item {
                Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Text {
                    text,
                    ..
                }))) => Some(Event::default().json_data(text).unwrap_or_default()),
                Ok(MultiTurnStreamItem::FinalResponse(_)) => {
                    Some(Event::default().event("done").data("ok"))
                }
                Ok(_) => None,
                Err(error) => {
                    eprintln!("chat failed: {error}");
                    Some(Event::default().event("error").data("the answer failed"))
                }
            })
        })
        .take_until(deadline)
        .map(Ok);
    Sse::new(events).keep_alive(KeepAlive::default())
}

fn router(agent: Agent) -> axum::Router {
    axum::Router::new()
        .route("/chat", axum::routing::post(chat))
        .with_state(agent)
}
```

A client that disconnects drops the stream, which cancels the run. A stream that ends without a
`done` or `error` event hit the deadline. `json_data` keeps line breaks in the text intact. If a
hook of the agent rejects turns, forward `ModelTurnRetried` too, so that the client can discard text.
