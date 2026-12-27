# Rig
Rig is a Rust library for building LLM-powered applications that focuses on ergonomics and modularity.

More information about this crate can be found in the [crate documentation](https://docs.rs/rig-core/latest/rig_core/).
## Table of contents

- [Rig](#rig)
  - [Table of contents](#table-of-contents)
  - [Features](#features)
  - [Installation](#installation)
  - [WASM target support](#wasm-target-support)
  - [Simple example:](#simple-example)
  - [Integrations](#integrations)
  - [Who is using Rig?](#who-is-using-rig)

## Features
- Portable contracts for agent runtimes, including completions, messages, conversations, and tools
- `tool::DynamicTool::typed` takes a runtime name, description and async callback. Its input type determines the parameter schema and decoder. `tool::RegisteredTool` binds a tool to its handler and dispatch key.
- `tool::Review`: accept one local decision before a deadline on the session clock. Cancellation and expiry are checked when someone answers, even if the waiter has not run.
- `conversation`: one conversation type with stable message ids, authors, asides, branches and a change log a store replays; `rig-memory` saves it
- Provider facts a host acts on: calls a provider cut off, prefill support, foreign reasoning
- `Model::check`: a dry run that lists the options a model would drop
- Full [GenAI Semantic Convention](https://opentelemetry.io/docs/specs/semconv/gen-ai/) compatibility
- 20+ model providers, all under one singular unified interface
- Built-in providers selectable as data: `Catalog::connect("anthropic/claude-opus-5-5")` builds a model from a `vendor/model` reference with the key from the environment, in the protocol family the model catalog names, and the model encodes and prices with that catalog's facts. `providers::registry` references name a model or carry a whole typed configuration, and both round-trip through serde without a credential. Model references discard embedded credentials and reject empty identifiers; a configuration's `id()` returns a catalog selection only when its dialect name is registered. Providers outside this catalog can use a `Model` and `ModelAdapter` directly.
- A model catalog an application can correct: lay a fetched copy of models.dev (`Catalog::from_models_dev`, which skips what it cannot read) and the user's override file (`Catalog::from_overrides`, which rejects a misspelt vendor, field or model id with a "did you mean" hint) over `Catalog::builtin()` with `with_models_dev` (which keeps rig's hand-reviewed facts) and `with_overrides`, and connect through the result.
- `catalog::Connector`: reach a catalog's models by `vendor/model`, with keys or a sign-in
- 10+ vector store integrations, all under one singular unified interface
- `EmbeddingBatch::new(documents)?.embed(model).await?` extracts text before choosing a model, then batches requests and restores document order.
- Full support for LLM completion and embedding workflows
- Support for transcription, audio generation and image generation model capabilities
- Live voice sessions with OpenAI Realtime, GPT Live and Gemini Live over a WebSocket, and with the first two over WebRTC: one request and event vocabulary (`live`), with audio in and out, a cut, and tool calls
- Integrate LLMs in your app with minimal boilerplate
- Builds for browser WASM (`wasm32-unknown-unknown`); WASI is not supported

## Installation
```bash
cargo add rig-core --features reqwest
```

The `reqwest` feature gives provider clients a default HTTP transport, so
`OpenAI::from_env()` needs no client of yours. Without it, pass a transport
with `OpenAIConfig::from_env()?.connect(http)`.

On native targets `tungstenite` enables `responses_websocket().connect()`
without requiring reqwest. It uses rustls by default. For native TLS alone,
disable defaults and enable `tungstenite,native-tls`. To supply your own
backend, use `connect_with` and a `rig_core::ws_client::WebSocketClientExt`
implementation, such as `rig_http::tungstenite::TungsteniteClient`.

`rig-core` no longer forces serde_json's `preserve_order` or
`float_roundtrip` features. Without them, JSON object keys sort by name,
including schema properties and JSON text embedded in prompts, embeddings
and tool results. Parsing floating-point numbers can change their low bits.
To restore the previous configuration, add this to your application's
`Cargo.toml` dependencies:

```toml
serde_json = { version = "1", features = ["preserve_order", "float_roundtrip"] }
```

Cargo unifies features across dependencies. `rig-cassette` with `traffic`
(and therefore the `traffic` feature of `rig-plugins`) still enables both features.
`rig-mcp-client` and the `mongodb` feature of `rig-vector-stores` (through BSON)
still enable `preserve_order`. These are
application-level serde_json choices; Rig has no forwarding feature.

Native calls with float arguments store a projection baseline beside their
provider item. Its floats pass through the same JSON parser as the arguments
on each load, so repeated float drift does not stale an unedited item. Integers
are encoded as text, with distinct markers for integers and strings, so a store
that rounds a large integer still invalidates the item. Saving preserves the
baseline and records edits before parsing can make adjacent floats equal. Calls
without floats need only the existing fingerprint. Older fingerprint-only
records keep their previous validation and can become stale when float parsing
changes their canonical values.

## WASM target support

`rig-core` supports the browser-oriented `wasm32-unknown-unknown` target. When
the `pdf` feature is enabled, the host must provide the Web Crypto API's
`Crypto.getRandomValues` implementation, as modern browsers, Web Workers, and
Node.js 19 or later do. WASI targets are not supported.

## Simple example
```rust
use rig_core::{
    completion::CompletionRequest,
    providers::openai::{self, OpenAI},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The client reads `OPENAI_API_KEY` and sends through the bundled reqwest
    // client (rig-core's `reqwest` feature). A config's `connect(http)` uses another.
    let model = OpenAI::from_env()?.completion(openai::GPT_5_2);

    let response = model
        .call(CompletionRequest::new("Who are you?").temperature(0.2))
        .await?;
    println!("{}", response.text());

    Ok(())
}
```
Note using `#[tokio::main]` requires you enable tokio's `macros` and `rt-multi-thread` features
or just `full` to enable all features (`cargo add tokio --features macros,rt-multi-thread`).

You can find more examples in the repository-level `examples/` directory.
Provider suites live under `crates/rig-cassette/tests/providers`, with live-only
suites under `tests/providers`. Many provider-specific examples are ignored
live integration tests in those suites. Run them with provider-specific targets
such as `cargo test -p rig-cassette --features http,agent --test integration openai:: -- --ignored --test-threads=1`
to avoid rate-limiting. More detailed walkthroughs are regularly published on
our Dev.to blog and added to Rig's official documentation at [rig.rs/docs](https://rig.rs/docs).

## Integrations
Rig supports the following LLM providers out of the box:

- Anthropic
- Azure OpenAI
- ChatGPT and GitHub Copilot auth-backed clients
- Cohere
- DeepSeek
- Doubleword
- Gemini
- Groq
- Hugging Face
- Hyperbolic
- llama.cpp (`llama-server`, and llamafile)
- MiniMax
- Mira
- Mistral
- Moonshot
- Ollama (native, OpenAI-compatible and Anthropic-compatible)
- OpenAI
- OpenCode Zen and Go
- OpenRouter
- Perplexity
- Together
- Venice
- Voyage AI
- xAI
- Xiaomi MiMo
- Z.ai

The built-in `rig_core::vector_store::in_memory_store::InMemoryVectorStore`
stores serializable documents without requiring `Eq` or `Default`. Its custom
ID callbacks accept closures that capture and mutate application state.
When the same model embeds documents and queries, use
`batch.in_memory_index(model).await?` for automatic IDs or
`batch.in_memory_index_with_id(model, |doc| doc.id.clone()).await?` for custom IDs.
Use `batch.in_memory_tool_index(model).await?` for `ToolSchema` documents so that
the returned IDs match tool names. For asymmetric encoders, build the store from `batch.embed(document_model).await?`
and call `store.index(query_model)`.

Backends that can share a query between full and ID-only searches can implement
`ProjectedIndex`. Select fields with `SearchProjection::WITH_DOCUMENT` and pass
the document decoder to `SearchProjection::project`. ID searches skip it.
Implement `VectorStoreIndex` directly if decoded documents must survive across
awaits. `ProjectedIndex` accepts even non-`Send` documents on native targets.

Pass `VectorSearchRequest::new("guide", 5)` to `top_n` or `top_n_ids`.
For several queries with the same filter, keep a
`VectorSearchRequest::template().with_samples(5).with_filter(filter)` and
call `template.clone().with_query(text)`. The index accepts only requests
with both the query and sample count supplied.

Vector stores are available as feature-gated modules on the root `rig` facade.
With `rig-core`, use the companion crates directly. For `rig-vector-stores`, select
the feature with the same name as the module, for example `qdrant`:

```sh
cargo add rig-vector-stores --features qdrant
```

- MongoDB: [`rig_vector_stores::mongodb`](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/mongodb.md)
- LanceDB: [`rig-lancedb`](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-lancedb)
- Neo4j: [`rig_vector_stores::neo4j`](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/neo4j.md)
- Qdrant: [`rig_vector_stores::qdrant`](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/qdrant.md)
- SQLite: [`rig-sqlite`](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-sqlite)
- SurrealDB: [`rig-surrealdb`](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-surrealdb)
- Milvus: [`rig_vector_stores::milvus`](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/milvus.md)
- ScyllaDB: [`rig_vector_stores::scylladb`](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/scylladb.md)
- AWS S3Vectors: [`rig_vector_stores::s3vectors`](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/s3vectors.md)
- HelixDB: [`rig_vector_stores::helixdb`](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/helixdb.md)
- Cloudflare Vectorize: [`rig_vector_stores::vectorize`](https://github.com/0xPlaygrounds/rig/blob/main/crates/rig-vector-stores/docs/vectorize.md)

The following providers are available as separate companion-crates:

- AWS Bedrock: [`rig-bedrock`](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-bedrock)
- Fastembed: [`rig-fastembed`](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-fastembed)
- Google Gemini gRPC: [`rig-gemini-grpc`](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-gemini-grpc)
- Google Vertex: [`rig-vertexai`](https://github.com/0xPlaygrounds/rig/tree/main/crates/rig-vertexai)

## Who is using Rig?
Companies, applications, libraries and articles built on Rig are listed in [awesome-rig](https://github.com/0xPlaygrounds/awesome-rig), a community-maintained list. Using Rig? Open a pull request there to add your project.

## Provider selection persistence

Registry references distinguish registered presets from explicit configurations.
Qualified `vendor/format:model` strings remain unambiguous when a vendor gains
another protocol family, but do not freeze preset defaults, endpoint availability,
or model names. Explicit configurations retain host, route, and typed options and
serialize as objects rather than lossy labels. References remove credentials;
standalone configurations may hold them at runtime. Deserialization requires a
self-describing format such as JSON.

Copilot presets accept already-exchanged session tokens and derive their endpoint
from those tokens. Explicit configurations keep their host and instruction
placement. Token exchange and asynchronous SDK setup belong to the host. The
catalog is not exhaustive: other models can use `ModelAdapter` directly.
Registry-qualified names do not replace the provider names used in telemetry.

## Provider implementation

A provider has a serializable configuration (`OpenAIConfig`) and a client
(`OpenAI`), the configuration on a transport. The client builds one `Model`
per capability: the capability's wire, which says what to send and how to
read the reply, on the client's transport. One driver runs every model.
Chat-compatible dialects use the shared `Chat` wire and decoder with
`Dialect` data and `BodyRewrite` hooks rather than duplicating request conversion.
This keeps normalization, retry classification, and telemetry consistent.
`Streamed::finish_with_omitted_retry_delay` pairs the original error with the
retry delay when waiting would reach or exceed the total deadline.
`Streamed::partial()` exposes the latest cumulative usage report published
to the stream. A model keeps usage private until it commits to an attempt,
even if only one attempt is running. The terminal response takes precedence.
A relay should send `Relayed::Origin` before usage or content. Forwarding a
fresh relay waits for that first frame rather than guessing its source.

An operation (`wire::Operation`) names its request, event and response types,
which event ends a reply, and the fold one reply's events pass through; it is
written once, and every provider of it is interchangeable behind a `DynModel`.
A crate outside Rig adds an operation and serves it with its own wire and
decoder over HTTP, or with `driver::Local` and a transport of its own for an
in-process runtime.

Each wire encodes requests without transport access and creates a fresh `Reader`
for each reply: its decoder, and the document that decoder's classified events
rebuild. Buffered and streaming replies use the
same classifier and event mapping. A buffered response with a distinct shape
is another classified event, not a separate normalization path. The driver owns framing and asynchronous I/O;
decoders can be exercised directly with frames without opening a connection.
An HTTP transport returns a `Response<ResponseBody>` for every HTTP status.
Use `ResponseBody::Complete(bytes)` for a single chunk and
`ResponseBody::stream(source)` for a lazy source. A bounded read returns its
prefix with a `BodyEnd` that distinguishes completion, truncation and failure.

Credentials stored in configuration use `Secret`, whose serialized redaction
must be replaced with a credential when the host reloads the configuration.
A custom `TokenStore` uses `providers::auth::StoreError` on native and WASM.
Wrap backend errors with `StoreError::new`. Keep secrets out of their messages:
`Debug` omits the source but `Display` includes the backend message.

Construct normalized completion responses through their builders so finish
reasons reconcile with tool output. Preserve unknown terminal reasons in `Other`,
use the selected descriptor's provider name, and retain the decoded provider
payload in `raw` for typed inspection without a second request. Preserve error
bodies through `ProviderError::from_http_response` for failed HTTP responses and
`ProviderError::from_provider_body` for error envelopes on successful HTTP
responses.
Credentials require redacted debug output. Provider changes need coverage for
supported streaming, usage, tool and multimodal content, with examples and facade
exposure matching the configured capabilities.

Request serialization must use stable map ordering. Randomized `HashMap`
iteration can change request bytes and serialized schemas embedded in prompts,
reducing prefix-cache reuse. Compare raw serialized bytes when testing this;
canonicalized cassette JSON can hide ordering differences. The JSON helpers sort
map keys and recursively sort rendered values regardless of serde_json's
`preserve_order` feature.

## Anthropic prompt caching

Manual caching marks the system prompt, final tool definition, and final message
block. Automatic caching delegates the moving conversation breakpoint to the
provider. Combined mode retains static-prefix markers within the four-marker
budget, including any markers already supplied on provider-specific tools.
The final request is validated after raw parameter overrides are merged, so
custom system, message, and tool markers cannot bypass the budget or TTL checks.

A longer TTL can keep shared tools and instructions cached across conversations
without paying the longer storage lifetime for every conversation tail. Set
`with_static_prefix_cache_ttl(CacheTtl::OneHour)` with automatic five-minute
caching for this arrangement. One-hour markers must precede five-minute markers;
request encoding rejects the inverse ordering. Cache-write prices differ by TTL,
so choose a lifetime based on actual reuse.

Native Anthropic Messages response estimates use the reported five-minute and
one-hour creation-token breakdown. Five-minute writes use the catalog write
rate; one-hour writes use twice the catalog input rate, following
[Anthropic's standard API pricing](https://platform.claude.com/docs/en/about-claude/pricing).
A missing or inconsistent breakdown for nonzero writes leaves the write-cost
estimate incomplete. Provider-reported costs take precedence, and other
providers keep their configured pricing behavior. These are API list-price
estimates, not subscription charges or custom-endpoint invoices; service-tier,
long-context and hosted-tool fees may differ. Previously recorded estimates
are not retroactively recomputed.

Caching is skipped when the prefix through a marker is below the model's minimum:

| Model | Minimum tokens |
| --- | ---: |
| `claude-opus-4-7`, `claude-opus-4-6`, `claude-opus-4-5` | 4096 |
| `claude-sonnet-4-6` | 2048 |
| `claude-sonnet-4-5`, `claude-opus-4-1`, `claude-opus-4`, `claude-sonnet-4` | 1024 |
| `claude-haiku-4-5` | 4096 |

## Gemini explicit caching

Explicit caching uploads reusable content and returns a `cachedContents` handle.
Requests can reuse it immediately, including across conversations. Storage is
billed per token-hour until deletion or expiry, in addition to cached-input
charges. Implicit prefix caching is automatic and best-effort; it does not
provide a handle or guarantee a warm first request.

A request using an explicit cache cannot also send `systemInstruction`, `tools`,
or `toolConfig`. Rig rejects these conflicts before sending. Agents therefore
need no preamble, advertised tools, or configured tool choice on those turns.
An empty `RequestPatch::active_tools` allow-list suppresses tool advertisements,
but does not make cached function declarations executable by the agent. Agent
advertisement and dispatch share a registry snapshot. To execute functions
specified in a cache, drive `GenerateContent` directly and append matching
function responses yourself. Provider-hosted tools such as `codeExecution`
need no caller-side dispatch.

Native structured output and context documents can accompany a cache because
neither adds those conflicting fields. `OutputMode::Tool` adds a synthetic tool
and extends the preamble; `OutputMode::Prompted` adds schema instructions to the
preamble. Neither can accompany a cache. Extractors select tool output mode.

Cache resource paths accept a bare id or a `cachedContents/` handle. Validation
rejects path separators, query delimiters, fragments, and traversal segments
rather than escaping them, so lookup, expiry updates, and deletion cannot be
retargeted by an invalid handle. A 403 or 404 on an existing handle maps to
`ProviderError::CacheExpired`, preserving the provider's reply because 403 can
also indicate credential or quota problems. Cache creation does not apply this
mapping, so authorization failures do not become recreation loops.

## Media requests

`AudioGenerationRequest::new(text, voice)`, `ImageGenerationRequest::new(prompt)`
and `TranscriptionRequest::from_file(path)?` return the requests directly.
Chain options on those values and pass them to `model.call` without `build()`.

## Decisions and original answers

OpenAI Decisions and TypeSafe Jev return a read-only `CheckedAnswers` batch.
`call` and `wire::decode_reply` check the same question contract. On GPT Live,
`decision.answers.is_matched()` distinguishes a result checked against the
questions of a tracked delegation from one checked only for intrinsic bounds.

Original JSON retention is off by default. Set `DecisionRequest::source_limit`
for a call or offline replay, or use `model.evaluate_with_sources(state, query,
limit)` for typed evaluation. The limit covers the whole reply frame in bytes.
An oversized reply is still decoded, without sources. On GPT Live,
`with_decision_source_limit` instead limits the sum of the original answer
tokens per event and excludes the surrounding frame.

`response.answers.sources()` and `evaluation.sources()` expose retained data.
`read::<T>(i)` deserializes the original answer at question index `i` even if
named answers were reordered or a query mapped them to a single value. For
unsolicited Live results the index is in provider order. `answer(i)` borrows
the exact JSON token and `document()` borrows the HTTP or replay frame. The
source can include sensitive fields. A projection is not provider validation.
The byte limit does not bound normalized values or temporary parsing memory.

OpenAI interprets `distribution`. A provider-specific `probabilities` array,
row labels and unknown usage counters remain readable in the retained JSON.
Jev interprets its own `probabilities` and `legend` fields. To inspect a
refusal, use `call`: a typed leaf rejects it rather than inventing an answer.

## Live voice

`rig_core::live` is the vocabulary of a live voice session: an app sends
`LiveInput` (`LiveMedia` for microphone/track audio and `LiveControl` for
text, cuts, tool results, and close via
`LinkSession::media` / `LinkSession::control`) and reads `LiveEvent` (what was
heard and said, a reply's audio as `AudioChunk`s placed in their reply, tool
calls, command receipts, how each reply ended, the provider's errors). Each
provider is one `LiveMachine` (`LiveMachine<Link = LiveSocket>` for event-carried audio):
`providers::openai::realtime::Realtime`, `providers::openai::gpt_live::GptLive`
and `providers::gemini::live::GeminiLive`. A `LinkSession` runs a machine on a
link; `link::socket::Sockets` opens one over a WebSocket backend, and the
provider's configuration builds the handshake request.

Answer `LiveEvent::ToolCall { reply, call, .. }` with
`LiveControl::ToolResult { reply, call, output }` using both original ids.
A mismatched pair is refused with `LiveError::UnknownCall`.
Track the pair until `LiveEvent::ToolCallEnded`, not
`ReplyEnded`. `CallEnd::Queued` means the outgoing queue took the result,
not that the provider accepted it. `CallEnd::Closed { why }` means the
machine stopped waiting for one. Drain events even on the final turn or an
error. Dropping the session cannot deliver events. If you need the machine
back, `session.into_machine_and_events()` returns it with the unread events
in order. `into_machine()` discards them. An identifiable terminal decision
may already be in the replay window even if you have not yet read it.

A result that comes while the person speaks is often lost, and a model that
was not told of its change makes it again. `calls::Calls` keeps what became of
each call and says when a tool may run and when the model can hear of it.
Hand it every event and call, carry out each `calls::Act`, and pass its
`Act::Tell` to `LinkSession::tell`. A machine sends a result as it is given and holds
none back.

```rust,no_run
use rig_core::link::socket::Sockets;
use rig_core::live::{LiveControl, LiveEvent, LiveSetup};
use rig_core::providers::openai::{OpenAIConfig, realtime::Realtime};
use rig_core::session::{Clock, LinkSession};

# async fn talk(backend: impl rig_core::ws_client::WebSocketClientExt) -> Result<(), Box<dyn std::error::Error>> {
let (config, model) = (OpenAIConfig::from_env()?, "gpt-realtime-mini");
let setup = LiveSetup { model: model.into(), instructions: "Be brief.".into(), ..LiveSetup::default() };
let clock = web_time::Instant::now();
let mut session = LinkSession::open(Realtime::new(setup), &Sockets::new(backend), config.realtime_socket(model)?);
loop {
    let turn = session.turn(&clock).await;
    let active = turn.as_ref().is_ok_and(|flow| flow.is_continue());
    while let Some(event) = session.event() {
        match event {
            // A request before `Ready` is refused, all but a close and a
            // call's track frame: the setup is the first frame.
            LiveEvent::Ready { .. } if active => {
                drop(session.control(clock.now(), LiveControl::Text("Say hello.".into()))?);
            }
            LiveEvent::Said { text, .. } => print!("{text}"),
            LiveEvent::ReplyEnded { .. } if active => {
                drop(session.control(clock.now(), LiveControl::Close)?);
            }
            _ => {}
        }
    }
    if turn?.is_break() { break; }
}
# Ok(())
# }
```

A reply's audio can arrive faster than it plays: Realtime and Gemini Live
send it ahead, GPT Live at the pace of speech. When the person speaks over a
reply, the app drops what its player has queued and sends `LiveControl::Cut`
with how much was heard: the machine emits no more audio of that reply and
announces no new tool call of it, and where the provider keeps what was said
(Realtime) it is truncated there, item by item. Cutting an open reply retires
its calls except GPT Live backend tools, which still need a result.
A cut after the reply's end changes none of
its calls: those the end left waiting still wait, and those it retired take
no result. Only the provider's cancelling retires them, on Realtime. No end of
a turn does on Gemini Live or GPT Live. A session that ends in the middle of a
reply ends the reply too, as `Cut` by `ReplyEndReason::Session`. A transcript that comes for a cut
reply before its end is still told as `Said`. GPT Live and Gemini Live
interrupt their own reply and take no cut from the client; the event is
`NotTruncated`. A reply owns its audio and its tool calls: audio and a tool
call that come for a reply that was cut or ended are dropped, a tool result
for a call that does not wait is `LiveError::UnknownCall`, and a session that
would have to forget a reply in progress fails instead. Of eight replies that all
wait for a result, the next one closes the oldest one's calls, as
`CallClosed::Evicted`. Those that ended as `ReplyStatus::Other` go first, so an
application may leave their calls without a result.
The same names differ in reach by provider: GPT Live takes text only with a
Responses backend, names no tool in its call, and reports no start of
speech; Gemini Live reports the person only when it interrupts a reply. The
examples in `examples/live_voice` speak a WAV file and write the answer to one.

[GPT Live](https://developers.openai.com/api/reference/resources/live/primary-websocket)
uses `event_id` on commands and `client_event_id` on acknowledgments and errors.
Use distinct command prefixes or disjoint id ranges for every attachment to the
same session, including reconnects. Responses and Decisions settings nest under
`delegation.responses` and `delegation.decisions`. Backend updates are sparse.
Live rejects null `tools` and `tool_choice`. Use `Patch::Set(vec![])` to remove
tools or `Patch::Set(ToolChoice::Auto)` to allow automatic selection.
The voice and frontend instructions are immutable after startup. Use
`ContextChannel::Instructions` to append instructions instead.

`Text`, `GptLiveControl::BackendItem` and backend tool results use
[`response.item.create`](https://developers.openai.com/api/docs/guides/live-delegation/#run-a-custom-function-and-return-its-result).
There is no success acknowledgment. Do not wait for `Accepted` or a timeout,
or infer acceptance from silence. A matching error can still emit `Refused`.
The machine tracks up to 256 unrefused item ids separately from commands
waiting for acknowledgments. Older errors remain visible as session events.
Client delegation tool results still use acknowledged commentary.

Use `GptLive::with_legacy_wire()` only for custom routes that require flat
settings, mutable frontend patches, outgoing `client_event_id` and item receipts.

### Over WebRTC

Realtime and GPT Live also run over a peer connection: the events on its
data channel, the audio on its tracks. The machine is the same one, built
for that wire, and what differs is where three things travel.

```rust,ignore
// Before: a WebSocket. The machine sends the setup and carries the audio.
let machine = Realtime::new(setup);
let session = LinkSession::open(machine, &sockets, config.realtime_socket(model)?);

// After: a call. The offer carries the setup, and the tracks carry the audio.
let (machine, offered) = Realtime::for_call(setup, AudioFormat::PCM_8K)?;
let exchange = async |offer| config.realtime_offer(&offered, offer)?.post(&http).await;
let connection = rig_webrtc::WebRtc::new(socket, clock).label("oai-events").dial(exchange).await?;
let session = LinkSession::new(machine, connection.channel.opening());
```

- **The setup** goes with the offer (`OpenAIConfig::realtime_offer`,
  `OpenAIConfig::live_offer`, posted with `live::Offer::post`), so the
  machine sends none on the channel.
- **The microphone** is the track the app sends on. `LiveMedia::Audio` is
  refused on this wire.
- **A reply's audio** is the track the app reads. A track names no reply,
  so the app hands each decoded frame to the machine as
  `LiveMedia::Track` and the machine places it by its own rule. Realtime
  places it in the reply the provider said it plays (from its
  `output_audio_buffer.started` until its stop, its clearing or the reply's
  end), and holds back and counts (`held()`) a frame handed over outside any. GPT Live
  places it in the reply whose sound it is: sound after silence begins a
  reply, as a transcript or a delegation does, and silence between replies
  is no reply's and is not counted. The events and the track are two
  orderings with nothing between them: a frame still on its way when the
  next reply begins may be placed in that one, so stop the lane the track
  is read on when a reply is cut.

On a Realtime call a reply ends at the provider's `response.done`. Where the
provider still plays it at a `response.done` that does not cancel it, it
ends when that playing stops, is cleared or gives way to the next reply's. A
tool result goes at that end. A cut of the reply the provider plays has it
drop the rest (`output_audio_buffer.clear`); the cut's `played` is not sent: the
provider knows what it played, so it truncates its own record, and where it
did is told as `Truncated` for a reply that was cut. A reply whose audio the
provider cleared before it ended is cut from then: it ends as `Cut` whatever
status the provider then reports, and its tool calls take no result.

A server can attach a second connection to a Realtime call by the id of the
offer's answer: `LinkSession::open(Realtime::sideband(setup), &sockets,
config.realtime_sideband(call_id)?)`. That machine sets the fields its setup
holds and leaves the rest as the call has them, reads the call's events, and
takes `Text`, `ToolResult` and `Close`. It hears and plays nothing: once it
is ready, `Audio`, `Track`, `EndOfSpeech` and `Cut` are
`LiveError::Unsupported` there, and `NotReady` before. A tool
result one connection gave settles the call on the other, where a second
result is `LiveError::UnknownCall`. The `*_webrtc` and `*_sideband` binaries
of `examples/live_voice` run each.
