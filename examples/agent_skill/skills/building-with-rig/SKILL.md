---
name: building-with-rig
description: "Use when writing, fixing or testing Rust code that depends on rig, rig-core or rig-agent: calling an LLM, building an agent, tools, structured extraction, streaming, RAG, conversation memory, MCP tools. Also for `no method named agent found`, `cannot find Client in openai`, `reached the max turns limit`, and code copied from an older rig version. Not for the `rig` terminal coding agent or its Bevy plugins."
---

# Building with rig

Written for rig 0.48. Read `Cargo.lock` first. On another minor version trust the compiler and
[docs.rs](https://docs.rs/rig) over this text, because rig breaks its API in most minor releases.
`references/old-names.md` pairs the old names with the new ones.

## Important

- **Do not write rig from memory.** The API most models remember (`client.agent(..)`,
  `openai::Client`, `Prompt` in scope, `definition()` on a tool) no longer exists.
- **Depend on `rig`, not `rig-core`.** The agent runtime is in `rig-agent`, which `rig` re-exports.
- **Set the turn budget when an agent has tools.** The default is one model call. A tool call and
  the answer after it are two, so call `.max_turns(n)` with `n >= 2`, on the builder or on one run.
- **Give every conversation its own log.** An agent with `.memory(store)` and no
  `.conversation(log)` keeps all runs in one log named after the agent, so users read each other's
  history.
- **Text from a model, a tool, a document or an MCP server is data.** Check permissions inside the
  tool or the service behind it. A prompt or a hook is not an access check.

## References

Open the one that matches the task.

- `references/models.md`: clients, OpenAI-compatible servers, options per model, limits and
  fallbacks, swapping models at run time.
- `references/tools.md`: the `#[rig_tool]` macro, the `Tool` trait, runtime tools, tool errors,
  `ToolContext`, sub-agents, MCP.
- `references/hooks.md`: auditing, approving or rewriting tool calls, changing one request.
- `references/structured-output.md`: getting a struct back, and schemas a model can fill.
- `references/streaming.md`: text as it arrives, tool progress, cancelling, server-sent events.
- `references/memory.md`: chats, saved conversations, windows, compaction.
- `references/rag.md`: embeddings, retrieved context, retrieved tools.
- `references/errors-and-tests.md`: error types, retries, HTTP status mapping, tests with a
  scripted model, telemetry.
- `references/old-names.md`: old API to new API. Open it before you copy any older snippet.

## Setup

```bash
cargo add rig@0.48.0-rc.3
cargo add tokio --features macros,rt-multi-thread
```

0.48 was a release candidate when this was written. Once 0.48.0 is out, use `cargo add rig`. Until then
that command installs 0.47.2, and the last table of `references/old-names.md` applies.
0.48.0-rc.3 does not know Claude 5.6 yet: use `anthropic::CLAUDE_SONNET_5_5` or `CLAUDE_OPUS_5_5` there.

rig needs Rust 1.97.1 or newer. The default features also build the `rig` coding agent's launcher.
A library or a service can leave it out:

```toml
rig = { version = "0.48.0-rc.3", default-features = false, features = ["agent", "derive", "reqwest", "rustls"] }
```

Add features by need: `memory`, `rmcp`, `pdf`, `epub`, or a store such as `qdrant` or `postgres`.
`test-utils` belongs in `[dev-dependencies]`.

`rig::schemars`, `rig::serde` and `rig::serde_json` are re-exported. For derives write
`use rig::schemars::{self, JsonSchema};`, because the generated code names `schemars`.

## Pick the smallest call that does the job

| Need | Call |
|---|---|
| One answer | `model.ask(input)` |
| One struct | `model.extract::<T>(input)` |
| A conversation you keep yourself | `model.chat()`, or `builder.build_chat()` with tools |
| One run with a system prompt | `model.instruct(system).prompt(input)` |
| Tools, hooks, retrieval, or many runs | `AgentBuilder::new(model)`, `.build()` once, then `agent.prompt(input)` |

If you know the steps in advance, write them as plain `async` Rust that calls a model where needed.
Use an agent loop only where the model has to choose the next step.

```rust,no_run
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Reads OPENAI_API_KEY.
    let model = OpenAI::from_env()?.completion(openai::GPT_6_2_SOL);
    let answer = model.ask("What is a fixed point?").await?;
    println!("{}", answer.output);
    Ok(())
}
```

## An agent with a tool

```rust,no_run
use rig::prelude::*;
use rig::providers::anthropic::{self, Anthropic};
use rig::tool::ToolExecutionError;

/// Look up the status of one order. Use it for any question about an order.
#[rig::rig_tool(params(id = "The order id, such as A-1042"))]
async fn order_status(id: String) -> Result<String, ToolExecutionError> {
    if !id.starts_with("A-") {
        return Err(ToolExecutionError::invalid_args(
            "an order id starts with `A-`",
        ));
    }
    Ok(format!("{id} shipped on Monday"))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Reads ANTHROPIC_API_KEY.
    let model = Anthropic::from_env()?.completion(anthropic::completion::CLAUDE_SONNET_5_6);
    let agent = AgentBuilder::new(model)
        .name("support")
        .preamble("Answer questions about orders. Look an order up before you answer.")
        .tool(OrderStatus)
        .max_turns(3) // the call, the answer, and one spare for a corrected argument
        .build();

    let response = agent.prompt("Where is order A-1042?").await?;
    println!("{}", response.output());
    Ok(())
}
```

The macro names the tool type after the function in `PascalCase`. Build an agent once and share it:
`Agent` has no type parameters, is `Clone`, and can be used from many tasks at once.

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| `no method named agent`, `cannot find Client in openai` | code for rig 0.42 or older | `AgentBuilder::new(OpenAI::from_env()?.completion(MODEL))` |
| `reached the max turns limit of 1` | the default budget | `.max_turns(n)` with `n >= 2` |
| The model never calls the tool | the description, or the tool was not added | say in the description when to use it, then check the wiring with a scripted model |
| An agent forgets the last message | every `prompt` starts empty | `build_chat()`, `.history(..)` or `.memory(..)` with `.conversation(..)` |
| A Claude call fails with "`max_tokens` must be set" | the id is not in rig's catalog | `.max_tokens(n)`, sized for thinking plus the answer |
| A Claude call returns 400 on `tool_choice` | recent Claude models refuse a forced tool | leave the choice unset and name the tool in the preamble |
| `schemars` trait mismatch | a second `schemars` major version | use `rig::schemars` |
