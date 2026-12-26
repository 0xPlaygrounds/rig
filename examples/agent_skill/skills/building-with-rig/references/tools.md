# Tools

Exposing Rust functions to a model.

## The macro

```rust
use rig::tool::ToolExecutionError;

/// Divide `x` by `y`.
#[rig::rig_tool(params(x = "The dividend", y = "The divisor, not zero"))]
fn divide(x: i64, y: i64) -> Result<i64, ToolExecutionError> {
    x.checked_div(y)
        .ok_or_else(|| ToolExecutionError::invalid_args("y must not be zero"))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use rig::serve::adapters::ToolAdapter;

    // Run a tool as an agent would, without an agent.
    let args = rig::serde_json::json!({ "x": 9, "y": 3 });
    let output = ToolAdapter::new(Divide).run(args).await?;
    assert_eq!(output.as_json(), Some(&rig::serde_json::json!(3)));
    Ok(())
}
```

- The function may be `async` or not. It returns `Result<T, E>`, where `T` is serializable.
- The doc comment is the description the model reads. `description = ".."` overrides it.
- An `Option<T>` argument is optional. Every other argument is required.
- `name = ".."` sets a name of up to 64 ASCII letters, digits, `_` and `-`. It starts with a letter or
  `_`.

## The trait

Implement `Tool` when the tool holds state, such as a database pool.

```rust,no_run
use std::sync::Arc;

use rig::schemars::{self, JsonSchema, schema_for};
use rig::serde_json::{Value, json};
use rig::tool::{Tool, ToolContext, ToolExecutionError};
use serde::Deserialize;

struct Orders; // stands in for a repository

impl Orders {
    async fn status(&self, _id: &str) -> Result<Option<String>, std::io::Error> {
        Ok(None)
    }
}

#[derive(Deserialize, JsonSchema)]
struct OrderArgs {
    /// The order id, such as A-1042.
    id: String,
}

struct OrderStatus {
    orders: Arc<Orders>,
}

impl Tool for OrderStatus {
    const NAME: &'static str = "order_status";
    type Args = OrderArgs;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Look up the status of one order. Use it for any question about an order.".into()
    }

    fn parameters(&self) -> Value {
        json!(schema_for!(OrderArgs))
    }

    async fn call(&self, _: &mut ToolContext, args: OrderArgs) -> Result<String, Self::Error> {
        self.orders
            .status(&args.id)
            .await
            .map_err(ToolExecutionError::from_error)?
            .ok_or_else(|| ToolExecutionError::not_found(format!("no order {}", args.id)))
    }
}
```

There is no `definition()` method and no `ToolError` type.

For a tool whose name is known only at run time, use
`DynamicTool::typed(name, description, |args: Args| async move { .. })?`. `.tool(..)` takes a typed
tool or a `DynamicTool`, and `.tools(iter)` takes many of one type.

## Errors go to the model

A tool that returns `Err` does not end the run. rig sends the error back as the tool result and the
model can try again.

- Write the message for the model. `invalid_args("the date must be YYYY-MM-DD")` lets it recover.
- `invalid_args`, `not_found`, `timeout` and the other named constructors show their message to the
  model. `from_error(e)` hides it and sends a general text, so use it for database and HTTP errors.
- A correction costs a model call. Leave room for it in `max_turns`.
- rig sets no time limit on your code. Wrap slow calls in `tokio::time::timeout`.

## Values the model must not see

Pass the user, the tenant or a token through `ToolContext`, never through the prompt. The model
cannot read it or change it.

```rust
use rig::prelude::*;
use rig::test_utils::MockTurn;
use rig::tool::{ContextValue, ToolContext, ToolExecutionError};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, ContextValue)]
#[context(key = "app.user_id")]
struct UserId(String);

/// List the orders of the signed-in user.
#[rig::rig_tool]
async fn my_orders(
    #[rig(context)] context: &mut ToolContext,
) -> Result<String, ToolExecutionError> {
    let user = context
        .require::<UserId>()
        .map_err(ToolExecutionError::from_error)?;
    Ok(format!("orders of {}", user.0))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Model::from_turns([
        MockTurn::tool_call("call_1", "my_orders", rig::serde_json::json!({})),
        MockTurn::text("You have one order."),
    ]);
    let agent = AgentBuilder::new(model.clone())
        .tool(MyOrders)
        .max_turns(2)
        .build();

    let mut context = ToolContext::new();
    context.insert(UserId("u-42".into()))?;
    agent
        .prompt("What did I order?")
        .tool_context(context)
        .await?;

    let requests = model.requests();
    let result = format!("{:?}", requests.last().and_then(|r| r.chat_history.last()));
    assert!(result.contains("orders of u-42"));
    Ok(())
}
```

Context values are serialized, so they carry data. Keep live handles in the tool struct.

## Several calls in one turn

Calls of one turn run one after another. `.tool_concurrency(n)` on a run allows `n` at once. The
history keeps the order of the calls, but side effects can interleave.

## An agent as a tool

```rust,no_run
use rig::message::EmptyToolName;
use rig::operation::Completion;
use rig::prelude::*;

fn team(
    manager: DynModel<Completion>,
    worker: DynModel<Completion>,
    lookup: impl Tool + 'static,
) -> Result<Agent, EmptyToolName> {
    let orders = AgentBuilder::new(worker)
        .name("orders") // the tool name the manager sees
        .description("Answers one question about an order.")
        .preamble("Look the order up, then report its status.")
        .tool(lookup)
        .max_turns(3) // the manager's budget does not reach the worker
        .build();
    Ok(AgentBuilder::new(manager)
        .tool(orders.into_tool()?)
        .max_turns(3)
        .build())
}
```

- A worker without `.name(..)` is called `agent_tool`.
- The tool description contains the worker's system prompt. Keep secrets out of it.
- The worker gets the caller's `ToolContext`. Do not give it `.memory(..)`: every caller would
  share its one log.

## MCP servers

Needs the `rmcp` feature of `rig`, and the `rmcp` crate in the major version rig uses, 3. For the HTTP
transport below enable its features `client` and `transport-streamable-http-client-reqwest`.

```rust,no_run
use rig::prelude::*;
use rig::providers::openai::{self, OpenAI};
use rig::tool::DynamicTool;
use rig::tool::rmcp::{McpConnection, client_config};
use rmcp::ServiceExt;
use rmcp::transport::StreamableHttpClientTransport;

async fn connect(url: &str) -> Result<Agent, Box<dyn std::error::Error>> {
    let transport = StreamableHttpClientTransport::from_uri(url);
    let config = client_config(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
    let connection = McpConnection::new(config.serve(transport).await?);
    let tools = connection
        .tools()
        .await?
        .into_iter()
        .map(DynamicTool::try_from)
        .collect::<Result<Vec<_>, _>>()?;

    let model = OpenAI::from_env()?.completion(openai::GPT_6_2_SOL);
    Ok(AgentBuilder::new(model).tools(tools).max_turns(5).build())
}
```

Start from `client_config`, not rmcp's own default: that one can offer a protocol version some
servers accept and then refuse. The tools keep the connection open. For a server whose tool list
changes, see `McpClientHandler` with a `ToolServer`.

An MCP server writes its own tool descriptions, and they enter the prompt before the user says
anything. Check the names and descriptions you expect, also after a reconnect.

## Tools a model can use

- Say what the tool does, when to use it, and when not to.
- Describe every parameter. Prefer a few plain fields to nested objects, and an enum to free text.
- Return little. The output is input of the next request.
- Offer few tools per request. For a large set, see retrieved tools in `rag.md`.
