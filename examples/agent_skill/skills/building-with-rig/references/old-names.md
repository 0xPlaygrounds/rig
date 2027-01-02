# Old names

What older code, blog posts and most models still write, and what rig 0.48 has instead. The full
list for each published release is in
[MIGRATING.md](https://github.com/0xPlaygrounds/rig/blob/main/MIGRATING.md).

## Agents and clients

| Old | rig 0.48 |
|---|---|
| `rig-core` as the dependency of an application | `rig` |
| `openai::Client::from_env()`, `openai::Client::new(key)` | `openai::OpenAI::from_env()?`, `openai::OpenAI::new(key)` |
| `Client::builder().api_key(k).base_url(u).build()` | `OpenAIConfig::new(k).with_base_url(u).client()` |
| `client.agent(id)` | `AgentBuilder::new(client.completion(id))` |
| `client.extractor::<T>(id)`, `ExtractorBuilder::<T>::new(model)` | `AgentBuilder::new(model).extractor::<T>()` |
| `client.completion_model(id)`, `client.embedding_model(id)` | `client.completion(id)`, `client.embedding(id, None)` |
| `use rig::completion::{Prompt, Chat}` | nothing. `prompt` is a method of `Agent`. `ModelExt` from the prelude adds `ask`, `extract`, `chat` and `instruct` to models |
| `let text: String = agent.prompt(p).await?` | `agent.prompt(p).await?.output()` |
| `agent.chat(p, history)` with the history by value | `agent.chat(p, &mut history)`, or `builder.build_chat()` and `chat.prompt(p)` |
| `.multi_turn(n)`, `.default_max_turns(n)` | `.max_turns(n)`, on the builder or the run |
| `Agent<M>`, `impl CompletionModel` | `Agent`, and `impl Into<DynModel<Completion>>` |

## Tools

| Old | rig 0.48 |
|---|---|
| `async fn definition(&self, _: String) -> ToolDefinition` | `fn description(&self) -> String` and `fn parameters(&self) -> Value` |
| `async fn call(&self, args)` | `async fn call(&self, context: &mut ToolContext, args)` |
| `ToolError`, `ToolSetError` | `ToolExecutionError`, or your own error type |
| `#[tool_macro]` | `#[rig::rig_tool]` |
| `.dynamic_tools(n, index, toolset)` | `.retrieved_tools(n, index, toolset)` |
| `.dynamic_tool(t)`, `.dynamic_tools(vec)` | `.tool(t)`, `.tools(vec)` |
| `.tool(agent)` | `.tool(agent.into_tool()?)` |
| `.rmcp_tools(tools, peer)` | `McpConnection::tools()`, see `tools.md` |

## Streaming, hooks, output

| Old | rig 0.48 |
|---|---|
| `agent.stream_prompt(p)`, `agent.stream_chat(p, h)` | `agent.prompt(p).stream()`, with `.history(h)` first |
| `StreamedAssistantContent::Text(t)` | `Item::Event(StreamEvent::Text { text, .. })` |
| `PromptHook`, `on_tool_call`, `on_tool_result` | `AgentHook`, `on_dispatch`, `on_outcome` |
| `RunStartAction`, `CompletionCallAction`, `ModelTurnAction`, `ObservationAction` | `HookAction<T>` |
| `.extended_details()` | gone. Every run returns the details |
| `extractor.extract(t).await?` as `T` | `.await?.output` |

## Data and storage

| Old | rig 0.48 |
|---|---|
| `EmbeddingsBuilder::new(model).documents(d)?.build()` | `EmbeddingBatch::new(d)?.embed(model)`, or `.in_memory_index(model)` |
| `VectorSearchRequest::builder().query(q).samples(n).build()` | `VectorSearchRequest::new(q, n)` |
| `for (score, id, doc) in index.top_n(..)` | `for hit in ..`, with `hit.score`, `hit.id`, `hit.document` |
| `OneOrMany<T>` | `Vec<T>` |
| `InMemoryConversationMemory`, `ConversationMemory` | `rig::memory::MemoryStore`, `rig::memory::AsyncStore` |
| `rig-qdrant` and other store crates as dependencies | a feature of `rig`, such as `qdrant` |
| `PromptError::MaxTurnsError`, `PromptCancelled`, `CompletionError` | `PromptError::MaxTurns`, `Cancelled`, `Provider` |
| `MockCompletionModel` | `Model::text(..)`, `Model::from_turns(..)` |
| `rig::pipeline`, `rig::evals` | removed. Write the steps as `async` Rust |

## On rig 0.47

The latest release on crates.io when this was written is 0.47.2. It has much of the right-hand
column, but not:

| rig 0.48 | rig 0.47 |
|---|---|
| `ModelExt`: `model.ask`, `extract`, `chat`, `instruct` | build an agent, or send a `CompletionRequest` |
| `builder.build_chat()` | `agent.chat(p, &mut history)` |
| `builder.extractor::<T>()` | `ExtractorBuilder::<T>::new(model).build()` |
| `.max_turns(n)` on the builder | `.default_max_turns(n)` |
| `.tool(dynamic)`, `.tools(iter)` | `.dynamic_tool(t)`, `.dynamic_tools(vec)` |
| `DynamicTool::typed(..)` | `DynamicTool::new(name, description, schema, handler)` |
| `HookAction<T>` | one action type per event, such as `CompletionCallAction` |
| `.stream_text(..)` | `.stream()` |
| `EmbeddingBatch` | `EmbeddingsBuilder` |
| `VectorSearchRequest::new(q, n)` | `VectorSearchRequest::builder().query(q).samples(n).build()` |
| `.turn_retry(..)`, `RetryPolicy`, `Deadline`, `PermitPool`, `Fallback` | your own code |
