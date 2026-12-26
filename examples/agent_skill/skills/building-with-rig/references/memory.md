# Conversations

Each `agent.prompt(..)` starts with an empty history. There are three ways to continue one.

| Who keeps the messages | Use |
|---|---|
| A value in your program | `builder.build_chat()` or `model.chat()` |
| Your own `Vec<Message>` or storage | `agent.chat(prompt, &mut messages)`, or `.history(messages)` and then append `response.messages` |
| A rig store | `.memory(store)` and `.conversation(log)`, with the `memory` feature |

## A chat value

```rust
use rig::prelude::*;
use rig::test_utils::MockTurn;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::from_turns([MockTurn::text("Hi Ada."), MockTurn::text("Ada.")]);
    let mut chat = model.instruct("Be brief.").build_chat();
    chat.prompt("I am Ada.").await?;
    let reply = chat.prompt("What is my name?").await?;
    assert_eq!(reply.output, "Ada.");
    assert_eq!(chat.history.len(), 4);
    Ok(())
}
```

A turn is added only when it succeeds. Do not push the messages again. A chat takes the turn budget
of its agent, so set `.max_turns(n)` on the builder when it has tools.

`.history(..)` on a run only sends messages. Append the new ones yourself:
`history.extend(response.messages)`. They include tool calls and results.

## A store

```rust
use rig::memory::MemoryStore;
use rig::prelude::*;
use rig::test_utils::MockTurn;

/// One log per user and conversation. Both ids have a fixed format without `-`.
fn log(user_id: u64, conversation_id: u64) -> String {
    format!("{user_id}-{conversation_id}")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::from_turns([MockTurn::text("Hi Ada."), MockTurn::text("I do not know.")]);
    let agent = AgentBuilder::new(model.clone())
        .memory(MemoryStore::default())
        .build();

    agent.prompt("I am Ada.").conversation(log(1, 1)).await?;
    agent
        .prompt("What is my name?")
        .conversation(log(2, 1))
        .await?;

    let sent: Vec<_> = model
        .requests()
        .iter()
        .map(|r| r.chat_history.len())
        .collect();
    assert_eq!(sent, [1, 1], "the second user starts empty");
    Ok(())
}
```

- **Set the log on every run.** Without one, rig uses the agent's name, or `agent`, for everyone.
- **Take the user part of the log from the session, not from the request.** Otherwise a guessed id
  opens another user's conversation.
- **A log name is one path segment.** An empty name, `.`, `..`, `/` or `\` fails the run.
- **A run that fails saves nothing.** When only the save fails, the run ends in
  `PromptError::Memory`, and its `response` still holds the answer. Use it: running again would run
  the tools again.
- **Two runs on one log at the same time conflict.** The later save fails with
  `SessionError::Changed`. Handle one message per conversation at a time.
- **An explicit `.history(..)` turns the store off** for that run, even when it is empty.

`MemoryStore` lives in the process. `DirStore` writes files (`rig-memory` with its `fs` feature).
`rig::sqlite::SqliteSessionStore` and `rig::postgres::PostgresSessionStore` come with the `memory`
feature plus `sqlite` or `postgres`. For anything else implement `rig::memory::AsyncStore`.

## Long conversations

`.memory(..)` sends the whole log each time. To send only the newest messages, load and save it
yourself:

```rust,no_run
use rig::memory::recent::{TokenBudget, view};
use rig::memory::{AsyncStore, load_async, save_async};
use rig::prelude::*;

async fn ask(
    agent: &Agent, // built without `.memory(..)`
    store: &(impl AsyncStore + Sync),
    log: &str,
    prompt: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut conversation = load_async(store, log).await?;
    let recent = view(conversation.messages(), &TokenBudget::new(50_000));
    let response = agent.prompt(prompt).shared_history(recent).await?;
    let answer = response.output();
    conversation.extend(response.messages);
    // The tools have run, so a failed save must not lose the answer or lead to a second run.
    if let Err(error) = save_async(store, log, &mut conversation).await {
        eprintln!("conversation {log} was not saved: {error}");
    }
    Ok(answer)
}
```

`view` never separates a tool result from its call. `LastMessages(n)` counts messages instead of
tokens.

To keep the meaning of what you cut, replace the old part with a summary:

```rust,no_run
use rig::catalog::ModelSpec;
use rig::driver::DynModel;
use rig::memory::{
    AsyncStore, CompactionSettings, apply_summary, extract_summary, load_async, message_estimate,
    plan_compaction, save_async, summary_request,
};
use rig::operation::Completion;

/// Shortens the log when it is close to the model's context window. Run it between requests.
/// `spec` is `model.spec()`, which is `None` for a model the catalog does not list.
async fn compact(
    store: &(impl AsyncStore + Sync),
    log: &str,
    model: &DynModel<Completion>,
    spec: &ModelSpec,
) -> Result<bool, Box<dyn std::error::Error>> {
    let settings = CompactionSettings::default();
    let mut conversation = load_async(store, log).await?;
    let used: usize = conversation
        .messages()
        .iter()
        .map(|m| message_estimate(m))
        .sum();
    let Some(window) = spec.context_window else {
        return Ok(false);
    };
    if !settings.should_compact(used.try_into()?, window.into()) {
        return Ok(false);
    }
    let Some(cut) = plan_compaction(&conversation, settings.keep_recent_tokens) else {
        return Ok(false);
    };
    let previous = (cut.previous.as_deref(), "");
    let request = summary_request(&cut.messages, previous, spec, None, None)?;
    let summary = extract_summary(&model.call(request).await?)?;
    if apply_summary(&mut conversation, &cut.replaces, &summary).is_none() {
        return Ok(false);
    }
    save_async(store, log, &mut conversation).await?;
    Ok(true)
}
```

A window and a compaction change the messages before the kept ones, so a recent Claude model loses
its earlier thinking (see `hooks.md`).

Saved conversations are user data. Give them the deletion and export path you have for the rest.
