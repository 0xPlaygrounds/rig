//! Synchronizes managed tool registrations with an MCP server's tool list.
//!
//! ```
//! use rig_core::tool::ManagedToolSink;
//! use rig_rmcp::McpClientHandler;
//!
//! fn handler<S: ManagedToolSink + Send + Sync + 'static>(sink: S) -> McpClientHandler<S> {
//!     McpClientHandler::new(rig_rmcp::client_config("my-app", "1.0"), sink)
//! }
//! ```

use std::collections::HashMap;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::Duration;

use rmcp::ServiceExt;
use rmcp::model::RequestMetaObject;
use tokio::sync::Mutex;

use rig_core::tool::{DynamicTool, ManagedToolSink, ManagedToolToken};

use crate::connection::list_tools;
use crate::native::Endpoint;
use crate::{
    DEFAULT_MCP_REFRESH_TIMEOUT, DEFAULT_MCP_TOOL_TIMEOUT, McpClientError, McpConnection, McpTool,
    McpToolCall,
};

#[derive(Default)]
pub(crate) struct ManagedToolsState {
    pub(crate) registrations: HashMap<String, ManagedToolToken>,
    pub(crate) committed_refresh: u64,
}

#[derive(Default)]
pub(crate) struct RefreshActivity {
    pub(crate) active: usize,
    pub(crate) dirty: bool,
}

pub(crate) const MAX_CONCURRENT_REFRESHES: usize = 2;

/// Registers MCP tools in a [`ManagedToolSink`] and refreshes them on list changes.
/// Refreshes replace or remove only registrations still owned by this handler,
/// preserving newer same-name registrations. [`Self::connect`] performs the
/// initial fetch and returns the connection. The sink owns the registered
/// tools, so they do not keep the connection open: hold the connection for
/// as long as they should stay usable.
pub struct McpClientHandler<S> {
    client_config: rmcp::model::ClientConfig,
    sink: S,
    /// Per-call timeout for registered tools, initially [`DEFAULT_MCP_TOOL_TIMEOUT`].
    timeout: Option<Duration>,
    call_meta: Option<Arc<dyn Fn(&McpToolCall<'_>) -> Option<RequestMetaObject> + Send + Sync>>,
    /// Deadline for initial and list-changed tool-list fetches.
    refresh_timeout: Duration,
    /// Tracks the exact registry generation installed for each tool. Refreshes
    /// only mutate a name while this generation remains current, so a newer
    /// local or peer-handler registration cannot be deleted or overwritten.
    pub(crate) managed_tools: Arc<Mutex<ManagedToolsState>>,
    /// Bounds notification-driven list fetches and coalesces excess signals.
    pub(crate) refresh_activity: Mutex<RefreshActivity>,
    /// Monotonic identity assigned when each tool-list fetch begins.
    next_refresh: AtomicU64,
}

impl<S> McpClientHandler<S>
where
    S: ManagedToolSink + Send + Sync + 'static,
{
    /// Create a new handler with the given client info and tool sink.
    ///
    /// With rig-agent, pass a clone of the agent's `ToolServerHandle` so tool
    /// updates are reflected in agent requests. Registered tools get
    /// [`DEFAULT_MCP_TOOL_TIMEOUT`]; change it with [`McpClientHandler::with_timeout`].
    pub fn new(client_config: rmcp::model::ClientConfig, sink: S) -> Self {
        Self {
            client_config,
            sink,
            timeout: Some(DEFAULT_MCP_TOOL_TIMEOUT),
            call_meta: None,
            refresh_timeout: DEFAULT_MCP_REFRESH_TIMEOUT,
            managed_tools: Arc::default(),
            refresh_activity: Mutex::default(),
            next_refresh: AtomicU64::new(0),
        }
    }

    /// The timeout for each registered tool call, or `None` for no deadline.
    /// This is independent of [`Self::with_refresh_timeout`].
    pub const fn timeout(&self) -> Option<Duration> {
        self.timeout
    }

    /// Set (or clear) the per-call timeout applied to every MCP tool this handler
    /// registers. Pass a [`Duration`] to bound calls, or `None` to disable.
    ///
    /// This applies the same setting to every tool managed by the handler.
    #[must_use = "the setting applies to the returned value"]
    pub fn with_timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.timeout = timeout.into();
        self
    }

    /// Derive request `_meta` from each call of every tool this handler
    /// registers, as [`McpTool::with_call_meta`] does for one tool.
    #[must_use = "the setting applies to the returned value"]
    pub fn with_call_meta<F>(mut self, meta: F) -> Self
    where
        F: Fn(&McpToolCall<'_>) -> Option<RequestMetaObject> + Send + Sync + 'static,
    {
        self.call_meta = Some(Arc::new(meta));
        self
    }

    /// Set the deadline for initial and list-changed tool-list fetches.
    #[must_use = "the setting applies to the returned value"]
    pub fn with_refresh_timeout(mut self, timeout: Duration) -> Self {
        self.refresh_timeout = timeout;
        self
    }

    async fn refresh(
        &self,
        peer: &rmcp::service::ServerSink,
        initial: bool,
    ) -> Result<(), McpClientError> {
        // Reserve the generation before I/O, outside the ownership lock. A
        // list change may overtake even the first fetch during connect.
        let refresh = self.next_refresh.fetch_add(1, Ordering::SeqCst) + 1;
        let definitions = list_tools(peer, self.refresh_timeout).await?;
        let mut tools = Vec::with_capacity(definitions.len());
        for definition in definitions {
            let tool = McpTool {
                definition,
                name: None,
                endpoint: Endpoint::Managed(peer.clone()),
                timeout: self.timeout,
                call_meta: self.call_meta.clone(),
            };
            match DynamicTool::try_from(tool) {
                Ok(tool) => tools.push(tool),
                Err(error) => {
                    tracing::warn!(%error, "skipping an MCP tool the server listed without a name")
                }
            }
        }
        let mut managed = self.managed_tools.lock().await;
        if refresh <= managed.committed_refresh {
            tracing::debug!(refresh, "discarding stale MCP tool-list response");
            return Ok(());
        }
        managed.registrations = if initial {
            self.sink.add_managed_tools(tools)
        } else {
            self.sink
                .reconcile_managed_tools(std::mem::take(&mut managed.registrations), tools)
        };
        managed.committed_refresh = refresh;
        if !initial {
            tracing::info!(
                tool_count = managed.registrations.len(),
                "MCP tool list refreshed successfully"
            );
        }
        Ok(())
    }

    pub(crate) async fn try_start_refresh(&self) -> bool {
        let mut activity = self.refresh_activity.lock().await;
        if activity.active >= MAX_CONCURRENT_REFRESHES {
            activity.dirty = true;
            false
        } else {
            activity.active += 1;
            true
        }
    }

    pub(crate) async fn finish_or_restart_refresh(&self) -> bool {
        let mut activity = self.refresh_activity.lock().await;
        if activity.dirty {
            activity.dirty = false;
            true
        } else {
            activity.active -= 1;
            false
        }
    }

    /// Connect to an MCP server, fetch the initial tool list, and register
    /// all tools with the sink.
    ///
    /// The connection stays open while the returned [`McpConnection`] or a
    /// clone of it is held. When the server sends
    /// `notifications/tools/list_changed`, this handler re-fetches and
    /// re-registers tools into the sink. A server whose handshake declared no
    /// tools connects with none.
    ///
    /// # Errors
    ///
    /// Returns [`McpClientError`] if the connection or initial tool fetch fails.
    #[must_use = "dropping the connection closes it and retires its tools"]
    pub async fn connect<T, E, A>(self, transport: T) -> Result<McpConnection, McpClientError>
    where
        T: rmcp::transport::IntoTransport<rmcp::service::RoleClient, E, A>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let service = ServiceExt::serve(self, transport).await?;

        service.service().refresh(service.peer(), true).await?;
        Ok(McpConnection::new(service))
    }
}

impl<S> rmcp::handler::client::ClientHandler for McpClientHandler<S>
where
    S: ManagedToolSink + Send + Sync + 'static,
{
    fn get_info(&self) -> rmcp::model::ClientConfig {
        self.client_config.clone()
    }

    async fn on_tool_list_changed(
        &self,
        context: rmcp::service::NotificationContext<rmcp::service::RoleClient>,
    ) {
        if !self.try_start_refresh().await {
            return;
        }

        loop {
            if let Err(error) = self.refresh(&context.peer, false).await {
                tracing::error!("Failed to re-fetch MCP tool list: {error}");
            }
            if !self.finish_or_restart_refresh().await {
                break;
            }
        }
    }
}
