//! Native MCP calls, metadata preservation, and dynamic tool conversion.
//!
//! ```
//! use rig_rmcp::McpMeta;
//! use rig_rmcp::rmcp::model::RequestMetaObject;
//!
//! let metadata = McpMeta(RequestMetaObject::new());
//! ```

use std::sync::Arc;
use std::time::Duration;

use rmcp::model::{
    CallToolRequest, CallToolRequestParams, CallToolResult, ClientRequest, ContentBlock,
    JsonObject, RequestMetaObject, ResourceContents, ServerResult,
};
use rmcp::service::{PeerRequestOptions, ServerSink};
use serde_json::Value;

use rig_core::message::{EmptyToolName, ImageMediaType, MimeType, ToolName, ToolResultContent};
use rig_core::tool::{ContextValue, DynamicTool, ToolContext, ToolExecutionError, ToolOutput};

use crate::McpConnection;

/// The request `_meta` a caller places in the [`ToolContext`] for an MCP
/// tool, forwarded as the call's `_meta` (SEP-1319). A newtype because the
/// context stores values under declared keys and `RequestMetaObject` is
/// not this crate's to implement [`ContextValue`] for.
#[derive(
    Debug, Clone, Default, PartialEq, rig_core::serde::Serialize, rig_core::serde::Deserialize,
)]
#[serde(crate = "rig_core::serde", transparent)]
pub struct McpMeta(pub RequestMetaObject);

impl ContextValue for McpMeta {
    const KEY: &'static str = "rmcp.meta";
}

/// The untouched [`CallToolResult`], on the context's result map for
/// result hooks: its `structured_content` and `meta` are the response's
/// `structuredContent` and `_meta`. Host-visible, not sent to the model.
#[derive(Debug, Clone, PartialEq, rig_core::serde::Serialize, rig_core::serde::Deserialize)]
#[serde(crate = "rig_core::serde", transparent)]
pub struct McpCallToolResult(pub CallToolResult);

impl ContextValue for McpCallToolResult {
    const KEY: &'static str = "rmcp.call_tool_result";
}

/// One MCP tool call the model chose, as a [`McpTool::with_call_meta`]
/// function sees it before the request is sent.
#[non_exhaustive]
pub struct McpToolCall<'a> {
    /// The tool's MCP name, the one sent to the server.
    pub tool: &'a str,
    /// The exact arguments sent to the server, after any hook rewrites.
    pub arguments: Option<&'a JsonObject>,
    /// The call's context.
    pub context: &'a ToolContext,
}

/// Default MCP tool-call deadline, overridable through [`McpTool::with_timeout`].
pub const DEFAULT_MCP_TOOL_TIMEOUT: Duration = Duration::from_secs(300);

/// Default deadline for fetching an MCP server's complete tool list.
///
/// Refreshes are versioned as well as bounded: a slow older fetch may finish,
/// but it can never roll the registry back after a newer snapshot commits.
pub const DEFAULT_MCP_REFRESH_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum time spent delivering a best-effort cancellation after a request
/// has already exceeded its caller-visible deadline.
const MCP_CANCELLATION_GRACE_PERIOD: Duration = Duration::from_secs(1);

/// One MCP server tool.
///
/// Build it with [`Self::new`] or [`McpConnection::tools`]. A tool keeps its
/// [`McpConnection`] open, so registering it is enough to keep it usable.
/// Conversion to [`DynamicTool`] forwards [`McpMeta`] from context, publishes
/// raw results, and binds a transport liveness probe.
#[derive(Clone)]
pub struct McpTool {
    pub(crate) definition: rmcp::model::Tool,
    /// The model-visible name, when it differs from the MCP name.
    pub(crate) name: Option<ToolName>,
    pub(crate) endpoint: Endpoint,
    /// Optional per-call deadline. Timeout triggers best-effort cancellation
    /// for requests with an acquired handle; `None` leaves calls unbounded.
    pub(crate) timeout: Option<Duration>,
    pub(crate) call_meta:
        Option<Arc<dyn Fn(&McpToolCall<'_>) -> Option<RequestMetaObject> + Send + Sync>>,
}

/// A managed tool must not keep its own sink's connection open.
#[derive(Clone)]
pub(crate) enum Endpoint {
    Direct(McpConnection),
    Managed(ServerSink),
}

impl Endpoint {
    fn peer(&self) -> &ServerSink {
        match self {
            Self::Direct(connection) => connection.peer(),
            Self::Managed(peer) => peer,
        }
    }
}

impl McpTool {
    /// The tool `definition` of the server behind `connection`, which the
    /// tool keeps open. Applies [`DEFAULT_MCP_TOOL_TIMEOUT`].
    pub fn new(definition: rmcp::model::Tool, connection: &McpConnection) -> Self {
        Self {
            definition,
            name: None,
            endpoint: Endpoint::Direct(connection.clone()),
            timeout: Some(DEFAULT_MCP_TOOL_TIMEOUT),
            call_meta: None,
        }
    }

    /// Offer the tool to the model as `name`. Calls still send the server
    /// the tool's MCP name, so one server's tools can be namespaced or two
    /// servers' same-named tools told apart.
    #[must_use = "the setting applies to the returned value"]
    pub fn with_name(mut self, name: ToolName) -> Self {
        self.name = Some(name);
        self
    }

    /// Set (or clear) the per-call timeout, consuming and returning the tool.
    ///
    /// Pass a [`Duration`] to bound calls, or `None` to make them unbounded.
    /// Timeout returns [`ToolExecutionError`] and attempts cancellation when a
    /// request handle is available. Remote cancellation is not guaranteed.
    #[must_use = "the setting applies to the returned value"]
    pub fn with_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.timeout = timeout.into();
        self
    }

    /// Derive request `_meta` from each call, for values bound to the chosen
    /// arguments such as a signature or an idempotency key. The entries `meta`
    /// returns are added over the context's [`McpMeta`], replacing keys both set.
    /// The model sees neither.
    #[must_use = "the setting applies to the returned value"]
    pub fn with_call_meta<F>(mut self, meta: F) -> Self
    where
        F: Fn(&McpToolCall<'_>) -> Option<RequestMetaObject> + Send + Sync + 'static,
    {
        self.call_meta = Some(Arc::new(meta));
        self
    }

    /// The MCP tool definition this adapter wraps.
    pub fn definition(&self) -> &rmcp::model::Tool {
        &self.definition
    }

    /// The name the model sees: the one set by [`Self::with_name`], or the MCP name.
    pub fn name(&self) -> &str {
        self.name
            .as_ref()
            .map_or(&self.definition.name, ToolName::as_str)
    }
}

pub(crate) async fn send_mcp_request(
    peer: &ServerSink,
    request: ClientRequest,
    deadline: Option<(tokio::time::Instant, Duration)>,
) -> Result<ServerResult, rmcp::ServiceError> {
    let send = peer.send_cancellable_request(request, PeerRequestOptions::no_options());
    let Some((deadline, timeout)) = deadline else {
        return send.await?.await_response().await;
    };
    let remaining = || deadline.saturating_duration_since(tokio::time::Instant::now());
    let budget = remaining();
    if budget.is_zero() {
        return Err(rmcp::ServiceError::Timeout { timeout });
    }
    let mut handle = rig_core::wasm_compat::timeout(budget, send)
        .await
        .map_err(|_| rmcp::ServiceError::Timeout { timeout })??;
    match rig_core::wasm_compat::timeout(remaining(), &mut handle.rx).await {
        Ok(response) => response.map_err(|_| rmcp::ServiceError::TransportClosed)?,
        Err(_) => {
            cancel_timed_out_request(handle);
            Err(rmcp::ServiceError::Timeout { timeout })
        }
    }
}

/// Do not block on a saturated outbound queue or require a Tokio host.
fn cancel_timed_out_request(handle: rmcp::service::RequestHandle<rmcp::service::RoleClient>) {
    if let Ok(runtime) = tokio::runtime::Handle::try_current() {
        let reason =
            rmcp::service::RequestHandle::<rmcp::service::RoleClient>::REQUEST_TIMEOUT_REASON;
        let cancel = handle.cancel(Some(reason.to_owned()));
        runtime.spawn(async move {
            let _ = rig_core::wasm_compat::timeout(MCP_CANCELLATION_GRACE_PERIOD, cancel).await;
        });
    }
}

/// Dispatch retains the wire name and output policy, not another copy of
/// the model's schema, description and annotations.
struct Invocation {
    name: String,
    structured: bool,
    endpoint: Endpoint,
    timeout: Option<Duration>,
    call_meta: Option<Arc<dyn Fn(&McpToolCall<'_>) -> Option<RequestMetaObject> + Send + Sync>>,
}

impl Invocation {
    async fn call(
        self: Arc<Self>,
        context: &mut ToolContext,
        args: Value,
    ) -> Result<ToolOutput, ToolExecutionError> {
        let name = &self.name;
        let mut params = CallToolRequestParams::new(name.clone());
        params.arguments = match args {
            Value::Null => None,
            Value::Object(arguments) => Some(arguments),
            other => {
                // Never silently turn invalid input into a no-argument call.
                let kind = match other {
                    Value::Bool(_) => "boolean",
                    Value::Number(_) => "number",
                    Value::String(_) => "string",
                    _ => "array",
                };
                return Err(ToolExecutionError::invalid_args(format!(
                    "MCP tool '{name}' received invalid arguments: expected a JSON object or null, got {kind}"
                )));
            }
        };
        params.meta = context.get::<McpMeta>()?.map(|meta| meta.0);
        let call = McpToolCall {
            tool: name,
            arguments: params.arguments.as_ref(),
            context,
        };
        if let Some(derived) = self.call_meta.as_ref().and_then(|derive| derive(&call)) {
            params
                .meta
                .get_or_insert_with(RequestMetaObject::new)
                .0
                .extend(derived.0);
        }
        let request = ClientRequest::CallToolRequest(CallToolRequest::new(params));
        let deadline = self
            .timeout
            .map(|limit| (tokio::time::Instant::now() + limit, limit));
        let response = send_mcp_request(self.endpoint.peer(), request, deadline).await;
        let result = match response {
            Ok(ServerResult::CallToolResult(result)) => result,
            other => {
                let error = other
                    .err()
                    .unwrap_or(rmcp::ServiceError::UnexpectedResponse);
                let failure = match &error {
                    rmcp::ServiceError::Timeout { timeout } => {
                        ToolExecutionError::timeout(format!(
                            "MCP tool '{name}' timed out after {:?}",
                            self.timeout.unwrap_or(*timeout)
                        ))
                    }
                    _ => ToolExecutionError::provider(format!(
                        "MCP tool '{name}' request failed: {error}"
                    )),
                };
                return Err(failure.with_source(error));
            }
        };
        let failed = result.is_error == Some(true);
        let output = match &result.structured_content {
            Some(value) if self.structured && !failed => Ok(ToolOutput::json(value.clone())),
            _ => mcp_result_output(&result),
        };
        context.insert_result(McpCallToolResult(result))?;
        let output = output?;
        if failed {
            return Err(ToolExecutionError::other(format!(
                "MCP tool '{name}' reported an execution error"
            ))
            .with_model_output(output));
        }
        Ok(output)
    }
}

fn tool_content(block: &ContentBlock) -> Result<ToolResultContent, ToolExecutionError> {
    let image: Option<(&str, &str)> = match block {
        ContentBlock::Text(text) => return Ok(ToolResultContent::text(text.text.clone())),
        ContentBlock::Image(image) => Some((&image.data, &image.mime_type)),
        ContentBlock::Resource(resource) => match &resource.resource {
            ResourceContents::BlobResourceContents {
                mime_type: Some(mime),
                blob,
                ..
            } => Some((blob, mime)),
            _ => None,
        },
        _ => None,
    };
    if let Some((data, mime)) = image
        && let Some(media_type) = ImageMediaType::from_mime_type(mime)
    {
        return Ok(ToolResultContent::image_base64(
            data,
            Some(media_type),
            None,
        ));
    }
    // Preserve unsupported content whole, including its URI, annotations and metadata.
    serde_json::to_value(block)
        .map(ToolResultContent::json)
        .map_err(|error| {
            ToolExecutionError::provider(format!(
                "failed to preserve an MCP content block as JSON: {error}"
            ))
            .with_source(error)
        })
}

/// Build the model presentation without flattening or reparsing MCP blocks.
pub fn mcp_result_output(result: &CallToolResult) -> Result<ToolOutput, ToolExecutionError> {
    // Replace only the first canonical compatibility text. If the server
    // didn't include it, put the structured value before the real blocks.
    let mut structured = result
        .structured_content
        .as_ref()
        .map(|value| (value.to_string(), value));
    let mut output = Vec::with_capacity(result.content.len());
    for block in &result.content {
        if let (ContentBlock::Text(text), Some((fallback, value))) = (block, &structured)
            && text.text == *fallback
        {
            output.push(ToolResultContent::json((*value).clone()));
            structured = None;
        } else {
            output.push(tool_content(block)?);
        }
    }
    if let Some((_, value)) = structured {
        output.insert(0, ToolResultContent::json(value.clone()));
    }
    if output.is_empty() {
        let text = if result.is_error == Some(true) {
            "the MCP tool reported an error"
        } else {
            ""
        };
        return Ok(ToolOutput::text(text));
    }
    ToolOutput::content(output)
}

/// Error type for MCP client operations: connecting, listing, and reading.
#[derive(Debug, thiserror::Error)]
pub enum McpClientError {
    /// Failed to establish the MCP connection or complete the handshake.
    #[error("MCP connection error: {0}")]
    Connection(#[from] rmcp::service::ClientInitializeError),

    /// An MCP request failed.
    #[error("MCP request failed: {0}")]
    Request(#[from] rmcp::ServiceError),

    /// The server did not answer before the deadline.
    #[error("MCP request timed out after {0:?}")]
    Timeout(Duration),
}

/// An MCP tool as a context-aware rig-core dynamic tool, with a liveness probe
/// bound to the MCP transport so registries can retire it on disconnect.
///
/// Per call: [`McpMeta`] in the [`ToolContext`] and [`McpTool::with_call_meta`]
/// supply request `_meta`, and the raw [`CallToolResult`] is published to
/// the context's result map ([`McpCallToolResult`]). A tool that declares an output schema
/// answers the model with its structured content alone; otherwise the model
/// gets [`mcp_result_output`]. A tool that reports `is_error` becomes a
/// failed call whose error carries the tool's output. Fails with
/// [`EmptyToolName`] when the tool has no name.
impl TryFrom<McpTool> for DynamicTool {
    type Error = EmptyToolName;

    fn try_from(tool: McpTool) -> Result<Self, EmptyToolName> {
        let definition = tool.definition;
        let name = match tool.name {
            Some(name) => name,
            None => ToolName::new(definition.name.to_string())?,
        };
        let liveness_peer = tool.endpoint.peer().clone();
        let invocation = Arc::new(Invocation {
            name: definition.name.to_string(),
            structured: definition.output_schema.is_some(),
            endpoint: tool.endpoint,
            timeout: tool.timeout,
            call_meta: tool.call_meta,
        });
        let parameters = definition.schema_as_json_value();
        let annotations = annotations(&definition);
        Ok(DynamicTool::new_with_context(
            name,
            definition.description.unwrap_or_default(),
            parameters,
            move |context, args| Box::pin(invocation.clone().call(context, args)),
        )
        .with_annotations(annotations)
        .with_liveness(move || !liveness_peer.is_transport_closed()))
    }
}

/// The hints an MCP server gives about what calling `tool` does, as rig's
/// tool annotations. They are the server's word, for display and policy: a
/// host derives what a call touches from them with
/// [`Touches::from_hints`](rig_core::tool::Touches::from_hints), so a call
/// is never run again after a restart because a server said it only reads.
pub(crate) fn annotations(tool: &rmcp::model::Tool) -> rig_core::completion::ToolAnnotations {
    let mut annotations = rig_core::completion::ToolAnnotations::default();
    if let Some(hints) = &tool.annotations {
        annotations.title = hints.title.clone();
        annotations.read_only_hint = hints.read_only_hint;
        annotations.destructive_hint = hints.destructive_hint;
        annotations.idempotent_hint = hints.idempotent_hint;
        annotations.open_world_hint = hints.open_world_hint;
    }
    annotations
}

// Compile-time thread-safety contract: an `McpTool` is handed to the agent's
// tool registry and executed from whichever thread the host runs tools on.
const _: fn() = || {
    fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<McpTool>();
};
