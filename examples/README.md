# Rig examples

Each example is its own package. Run most with:

```sh
cargo run -p <example-name>
```

Seven small agent demos are binaries of the `agent` package instead (marked
"bin of `agent`" below): run them with `cargo run -p agent --bin <name>`.

Most examples expect provider API keys in the environment (e.g. `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `COHERE_API_KEY`). See each example's source for specifics.

| Example | Description |
| --- | --- |
| `agent_autonomous` | Demonstrates an autonomous extractor loop that keeps feeding its own output back in. |
| `agent_evaluator_optimizer` | See source. |
| `agent_no_tokio` | Drives an agent on Bevy's task pool and polls its event feed from a synchronous loop, without a Tokio dependency in the example. |
| `agent_orchestrator` | See source. |
| `agent_parallelization` | See source. |
| `agent_prompt_chaining` (bin of `agent`) | Demonstrates prompt chaining with two agents in sequence. |
| `agent_routing` (bin of `agent`) | Demonstrates routing one prompt into different follow-up prompts. |
| `agent_run_stepping` | Drives the agent loop by hand with the sans-IO [`AgentRun`] state machine. |
| `agent_stream_chat` | Demonstrates a streamed run over prior conversation history (`prompt(..).history(..).stream()`). |
| `agent_tool_call_streaming` | Streams tool-call arguments as they arrive on a raw completion stream and an agent run: each call's start names its tool, fragments render through `parse_partial_arguments`, a hook can stop mid-call, and a summary checks the joined fragments against each call's end. Takes a provider argument. |
| `agent_with_agent_tool` | See source. |
| `agent_with_approval_policy` | Demonstrates a non-interactive, policy-based HITL gate: an `AgentHook` auto-approves an allow-list, denies the rest (fail-closed), and applies an arg-based rule (mirrors `needs_approval`/`interrupt_on` predicates). |
| `agent_with_context` (bin of `agent`) | Demonstrates adding small context documents directly to an agent. |
| `agent_with_default_max_turns` | Demonstrates extending the default agent loop budget for tool-heavy prompts. |
| `agent_with_durable_approval` | Demonstrates **durable** HITL: the hand-driven `AgentRun` is serialized while tool calls are pending and resumed from JSON (as another process would), so approval can happen out-of-process / later. |
| `agent_with_echochambers` | See source. |
| `agent_with_human_in_the_loop` | Demonstrates human-in-the-loop tool-call approval: an `AgentHook` pauses on each tool call so a human can approve/deny/edit/abort, mapped onto the dispatch-boundary `DispatchAction` (`Proceed`/`skip`/`rewrite_tool_args`/`stop`). |
| `agent_with_loaders` (bin of `agent`) | Demonstrates loading real example files into agent context. |
| `agent_with_memory` | Demonstrates Rig-managed conversation memory with an in-memory backend; `-- --stream` streams each prompt. |
| `agent_with_retry_hook` (bin of `agent`) | Shows a response-retry hook with corrective feedback and a per-run retry limit, within the run's model-call budget. |
| `agent_with_timotheia` | Read-only Rig tools for Timotheia (agent-to-agent settlement): signed proof of use, open paid tasks and agreement status. `cargo run -p agent_with_timotheia -- --demo` runs the tools without an API key. |
| `agent_with_tools_otel` | Agent multi-turn with tools, but with a tracing subscriber that sends all logs/traces to an OTel collector; `-- --stream` streams the answer. |
| `agent_with_tools` | Demonstrates registering runtime-defined tools on an agent. |
| `agent` | Demonstrates the smallest useful agent setup with OpenAI. |
| `calculator_chatbot` | See source. |
| `candle_local` | Streams a local GGUF model's reply and prints its token counts and generation timings. |
| `candle_pose` | Streams pose estimates for image frames using a local YOLOv8 model. |
| [`candle_wasm_chat`](candle_wasm_chat/README.md) | Runs a browser chat agent with SmolLM2 embedded in WebAssembly. Its README covers building and serving it. |
| `chain` | Demonstrates a retrieval-augmented pipeline with `parallel!` and `lookup`. |
| `cohere_image_embeddings` | Embeds an image with Cohere Embed v3; pass its path after `--`. |
| `complex_agentic_loop_claude` | See source. |
| `custom_vector_store` | Example: Implementing a custom vector store backend |
| `debate` | See source. |
| `enum_dispatch` (bin of `agent`) | See source. |
| [`example_plugins`](plugins/src/lib.rs) | Three small plugins for the rig agent, one per module, each with a test that runs whole turns on a scripted model: a gate that asks the user, a tool's result held and extended, and a replaced default. A library: `cargo test -p example_plugins`. |
| `extractor` | Demonstrates typed extraction and extraction with usage metadata. |
| `force_tool_first_turn` | Demonstrates a per-turn `RequestPatch` footgun and its fix: forcing `tool_choice = Required` on *every* turn loops until `max_turns`, so an `AgentHook` gates the patch on `ctx.turn() == 1` to force the tool only up front. |
| `frozen_api` | Checks public API usage with eight Cargo examples. Run one with `cargo run -p frozen_api --example p5_local_operation`. |
| `gemini_deep_research` | Runs Deep Research or Deep Research Max in the background, then streams it with resume or polls it, and prints the report's sources. |
| `gemini_default_api_recovery` | Demonstrates recovering from Gemini emitting a legacy `default_api` tool name. |
| `gemini_extractor_with_rag` | See source. |
| `gemini_nanobanana_image_generation` | Generates a sized image with Nano Banana 2, optionally from a reference image, and writes every image and text part. |
| `gemini_stream_kill_token_count` | Estimates token usage from partial output when a live Gemini stream is interrupted. |
| `gemini_text_to_speech` | Speaks a line in one voice, then a two-host script as PCM joined into one WAV file. |
| `gemini_video_understanding` | Demonstrates Gemini video understanding with provider-specific request parameters. |
| `http_middleware` | Adds an HTTP request header, logs request sizes, and reads response headers through `HttpMiddleware`. |
| [`litellm`](litellm/README.md) | Runs an agent through a LiteLLM proxy using its OpenAI-compatible Chat Completions API. Includes local proxy setup. |
| `live_voice` | Asks a live voice model a spoken question from a WAV file and writes its spoken answer to one. Over a WebSocket: the binaries `openai_realtime`, `grok_live`, `gpt_live`, `gpt_live_sideband`, `gpt_live_delegated_work`, and `gemini_live`. Over WebRTC: `openai_realtime_webrtc` and `gpt_live_webrtc`, and `openai_realtime_sideband`, which steers the call from a second socket. With `--features devices` the name `device` in a file's place is the default microphone or speaker. |
| `manual_tool_calls` | Demonstrates manual tool-call handling with an explicit raw `Model` request. |
| `multi_agent` | See source. |
| `multi_extract` | Demonstrates fan-out structured extraction with `try_parallel!`. |
| `multi_turn_agent` | See source. |
| `openai_agent_completions_api_otel` | This example shows how you can use OpenAI's Completions API. |
| `openai_responses_websocket` | Holds a two-turn conversation with OpenAI's Responses API over one WebSocket and closes it. |
| `openai_streaming_per_call_usage` | Shows how to inspect per-completion-call usage in an agent stream. |
| `pdf_agent` | See source. |
| `rag_dynamic_tools` | Retrieves the tools each prompt needs from a vector index, then answers a one-tool and a multi-turn prompt. |
| `rag` | Answers from documents found by vector search; `-- ollama` uses a local Ollama server. |
| `reasoning_loop` | See source. |
| `request_hook` (bin of `agent`) | Demonstrates observing prompt/response/tool lifecycle events by stacking two `AgentHook`s with `add_hook`. |
| `reqwest_middleware` | Demonstrates supplying a custom reqwest client with retry middleware. |
| `retry_transient_failures` | Sends a prompt again after a rate limit or server error, waiting as long as the provider asked. A hook cannot: `HookAction::repeat` only re-asks after a successful call. `OPENAI_BASE_URL` points it at a local stub. |
| `rmcp_example` | Connects agents to MCP servers: a local server's tools and resources, and with `--bin remote -- <url>` any hosted streamable HTTP server. |
| `sentiment_classifier` | Demonstrates the smallest typed extractor for classification. |
| `transcription` | See source. |
| `tool_result_outcomes` | Demonstrates structured disk (`Other`/`EIO`) and network (`Network`/`ENETUNREACH`) tool failures, a run-scoped scratchpad ledger, and ordered recorder/policy hooks that terminate fatal failures while returning recoverable feedback to the model. Run `cargo run -p tool_result_outcomes -- --help` for credential-free usage. |
| `typesafeai_chat` | Runs interactive Jev support decisions with conversation history; `-- --agent` adds replies from an OpenAI agent. |
| `typesafeai_triage` | Evaluates a support ticket's route, urgency and duplicate-charge evidence with typed Jev queries. |
| `vector_search_cohere` | Demonstrates vector search with separate Cohere document and query embeddings. |
| `vector_search` | Demonstrates embedding documents and querying an in-memory vector index with OpenAI, or with `-- ollama` a local Ollama server. |
