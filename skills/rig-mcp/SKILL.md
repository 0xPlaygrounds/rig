---
name: rig-mcp
description: Connect Rig agents to MCP (Model Context Protocol) servers with rig-rmcp. Use when adding MCP tools or resources to a Rig agent, enabling the rmcp feature, or wiring McpConnection / McpClientHandler.
---

# Rig MCP client

Rig's first-party MCP **client** is `rig-rmcp`, re-exported as `rig::tool::rmcp`
behind the `rmcp` feature. It depends on `rig-core` and the [`rmcp`](https://docs.rs/rmcp)
SDK. There is no first-party MCP **server** package in this repo for agents to
advertise; do not add a root `.mcp.json` for Rig itself.

Native-only: building `rmcp` for `wasm32` fails on purpose.

## Enable

```bash
cargo add rig --features rmcp
```

Read `crates/rig-rmcp/README.md` and run `examples/rmcp` (`cargo run -p rmcp_example`).

## Owned connection (list tools once)

```rust
use rig::{
    prelude::*,
    providers::openai::{self, OpenAI},
    tool::{
        DynamicTool,
        rmcp::{McpConnection, client_config},
    },
};
use rmcp::transport::StreamableHttpClientTransport;

let transport = StreamableHttpClientTransport::from_uri("http://localhost:8080");
let connection = McpConnection::new(
    client_config("my-app", env!("CARGO_PKG_VERSION"))
        .serve(transport)
        .await?,
);
let tools = connection
    .tools()
    .await?
    .into_iter()
    .map(DynamicTool::try_from)
    .collect::<Result<Vec<_>, _>>()?;

let agent = AgentBuilder::new(OpenAI::from_env()?.completion(openai::GPT_5_4_MINI))
    .preamble("Use the MCP tools and any resources you are given.")
    .dynamic_tools(tools)
    .dynamic_context_handler(1, connection.resource_context(["memo://launch"]))
    .build();
```

Notes:

- `client_config(name, version)` negotiates a protocol version servers accept.
- `McpTool` keeps the connection alive; dropping all tools (or `close()`) ends it.
- `McpTool::with_name` renames what the model sees; the wire name stays the MCP name.
- Servers that declared no tools or resources yield empty lists instead of a
  request they would refuse.

## Managed tools (list_changed)

When the server can change its tool list, sync into a `ToolServer`:

```rust
use rig::tool::{
    rmcp::{McpClientHandler, client_config},
    server::ToolServer,
};

let tool_server = ToolServer::new().run();
let connection = McpClientHandler::new(
    client_config("my-app", env!("CARGO_PKG_VERSION")),
    tool_server.clone(),
)
.connect(transport)
.await?;

let agent = AgentBuilder::new(model)
    .tool_server_handle(tool_server)
    .build();
// Keep `connection` for as long as those tools should work.
```

`ToolServerHandle` implements `ManagedToolSink`. Hold the `McpConnection`
`connect` returns while the tools should stay live.

## Coding agent MCP plugin

The terminal `rig` agent can load MCP servers through the optional
`rig-mcp-client` plugin and `$RIG_HOME/mcp.json` (see `docs/agent.md`). That is
separate from embedding `rig-rmcp` in your own Rust app.

## Troubleshooting

- Handshake rejected: use `client_config`, not a raw rmcp default that may speak
  an unreleased draft.
- Empty tools: check the server's declared capabilities.
- Transport: streamable HTTP and stdio are shown in `examples/rmcp`; match the
  server you are calling.
- WASM builds: leave `rmcp` off for wasm targets.
