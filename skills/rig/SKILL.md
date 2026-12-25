---
name: rig
description: Build Rust LLM apps with Rig (agents, providers, tools, RAG/vector stores, extractors) and run the rig coding agent. Use when adding Rig to a Cargo project, wiring AgentBuilder, providers, tools, embeddings, or typed extraction.
---

# Rig

Rig is a Rust library for LLM apps. The `rig` crate re-exports `rig-core` and
optional companions behind feature flags. Docs: [rig.rs](https://rig.rs),
[API](https://docs.rs/rig), examples under `examples/` in this repo.

## Install

```bash
cargo add rig anyhow
cargo add tokio --features macros,rt-multi-thread
```

Default features include `agent`, `derive`, `reqwest` (rustls), and on native
targets the `cli` launcher. Turn features on by companion name without the
`rig-` prefix, for example:

```bash
cargo add rig --features memory,fastembed,rmcp,lancedb
```

Need a provider key in the environment (for example `OPENAI_API_KEY`). Prefer
`Provider::from_env()` over hard-coding secrets.

## Minimal agent

```rust
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let model = OpenAI::from_env()?.completion(openai::GPT_6_2_SOL);
    let agent = AgentBuilder::new(model)
        .preamble("You are a comedian.")
        .build();
    let response = agent.prompt("Entertain me!").await?;
    println!("{}", response.output());
    Ok(())
}
```

`AgentBuilder` lives in the `agent` feature. Use `.erase()` on completion or
embedding models when you need one type across providers. Working samples:
`examples/agent`, `examples/agent_with_tools`, `examples/rag`,
`examples/extractor`.

## Providers and features

One client type per provider (OpenAI, Anthropic, Gemini, Ollama, Bedrock,
Vertex, …). Typical shape:

1. Construct the client (`from_env`, builder, or explicit credentials).
2. Call `.completion(model_id)` or `.embedding(model_id, dims)`.
3. Pass that model into `AgentBuilder`, `EmbeddingsBuilder`, or
   `ExtractorBuilder`.

Companion crates are facade features on `rig` (`bedrock`, `vertexai`,
`fastembed`, `memory`, vector stores such as `lancedb`, `qdrant`,
`postgres`, …). Check
[docs.rs features](https://docs.rs/crate/rig/latest/features) and this repo's
root `README.md` before inventing crate paths.

## Tools

Register runtime tools with `DynamicTool::new` and
`AgentBuilder::dynamic_tools`. Tool names go through `ToolName::new` (empty
names fail). Keep args typed with `serde` and return `ToolOutput`. Cap loops
with `.default_max_turns` / per-prompt `.max_turns`. See
`examples/agent_with_tools` and `examples/frozen_api/p4_tools.rs`. Derive
helpers live under the `derive` feature (`rig-derive` examples).

## RAG and vector stores

1. Derive `Embed` on documents; mark embedded fields with `#[embed]`.
2. Build embeddings with `EmbeddingsBuilder::new(embedding_model)`.
3. Store them (`InMemoryVectorStore` or a companion store) and take an index.
4. Attach with `AgentBuilder::dynamic_context(n, index)`.

In-memory path: `examples/rag`. For LanceDB, Qdrant, Postgres, SQLite, and
others, open the matching `crates/rig-*` README and example; use the store's
filter type and both scored and id-only search methods the trait requires.

## Extractors

Typed structured output via `rig::extractor::ExtractorBuilder` (agent
feature). The type needs `Serialize`, `Deserialize`, and `JsonSchema`:

```rust
use rig::extractor::ExtractorBuilder;
use rig::providers::openai::{self, OpenAI};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize, JsonSchema)]
struct Person {
    first_name: Option<String>,
    last_name: Option<String>,
}

let extractor = ExtractorBuilder::<Person>::new(
    OpenAI::from_env()?.completion(openai::GPT_4),
).build();
let person = extractor.extract("Jane Smith is a data scientist.").await?.output;
```

See `examples/extractor` and `examples/multi_extract`.

## Coding agent CLI

```bash
cargo install rig   # or from a checkout: cargo install --locked --force --path .
rig                 # first run builds the agent
```

Needs Rust 1.97.1+, Linux or macOS. `/login` or env keys, `/model`, `/help`.
One-shot: `rig -p "fix the failing test"`. Guide: `docs/agent.md`. Plugins
for the agent: use the `writing-rig-plugins` skill.

## Troubleshooting

- Missing API key: export the provider's env var or use `/login` in the agent.
- Feature not found: enable the facade feature that matches the companion crate.
- WASM: prefer `WasmSend`/`WasmSync` bounds from Rig; `rmcp` is native-only.
- Pre-1.0 breaks: read `CHANGELOG.md` and `MIGRATING.md` for the versions you
  cross; keep examples and model constants aligned with the crate you depend on.
- Prefer `examples/` and crate READMEs over inventing APIs.
