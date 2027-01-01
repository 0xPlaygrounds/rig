//! A tool bound to a handler and its dispatch key.

use crate::serve::adapters::ToolAdapter;
use crate::serve::{ErasedHandler, Serve};
use crate::{
    completion::ToolDefinition,
    effect::{EffectKind, Family, FamilyDescriptor, Key, ToolCallRequest, ToolEmbeddingDescriptor},
    error::{ErrorKind, ErrorReport},
    message::ToolName,
    tool::{
        DynamicTool, Tool, ToolContext, ToolEmbedding, ToolLiveness, ToolResult, tool_definition,
    },
};
use std::sync::Arc;

/// One registration: the tool's serde description, the key it is (or will
/// be) served under, and the erased handler a table takes. Cloning shares the
/// handler.
#[derive(Clone)]
pub struct RegisteredTool {
    definition: Arc<ToolDefinition>,
    embedding: Option<Arc<ToolEmbeddingDescriptor>>,
    key: Key<ToolCallRequest>,
    generated_key: bool,
    handler: ErasedHandler,
    liveness: ToolLiveness,
}

impl std::fmt::Debug for RegisteredTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredTool")
            .field("name", &self.definition.name)
            .field("key", &self.key)
            .field("retrievable", &self.embedding.is_some())
            .finish_non_exhaustive()
    }
}

impl<T: Tool + 'static> From<T> for RegisteredTool {
    fn from(tool: T) -> Self {
        Self::from_adapter(ToolAdapter::new(tool))
    }
}

impl RegisteredTool {
    /// Register a retrievable tool with embedding context in its descriptor.
    /// Returns an error if the context cannot be serialized.
    pub fn from_retrievable<T>(tool: T) -> Result<Self, serde_json::Error>
    where
        T: ToolEmbedding + 'static,
    {
        Ok(Self::from_adapter(ToolAdapter::retrievable(tool)?))
    }

    fn from_adapter<T: Tool + 'static>(adapter: ToolAdapter<T>) -> Self {
        Self::from_parts(
            tool_definition(adapter.tool()),
            adapter.embedding.clone(),
            ErasedHandler::new(adapter),
            ToolLiveness::default(),
        )
    }

    /// Register a handler under its descriptor's key.
    /// Returns `HandlerUnavailable` if the descriptor is not tool-family.
    pub fn from_handler(handler: impl Serve + 'static) -> Result<Self, ErrorReport> {
        let descriptor = handler.descriptor();
        let key = descriptor.key;
        let FamilyDescriptor::Tool {
            name,
            description,
            parameters,
            embedding,
        } = descriptor.family
        else {
            return Err(ErrorReport::new(
                ErrorKind::HandlerUnavailable,
                format!(
                    "handler `{key}` serves the {} family, not tool_call",
                    descriptor.family.family()
                ),
            ));
        };
        let name = ToolName::new(name).map_err(|_| {
            ErrorReport::new(
                ErrorKind::HandlerUnavailable,
                format!("handler `{key}` serves a tool with an empty name"),
            )
        })?;
        Ok(Self {
            definition: Arc::new(ToolDefinition::new(name, description, parameters)),
            embedding: embedding.map(Arc::new),
            key: Key::new_unchecked(key),
            generated_key: false,
            handler: ErasedHandler::new(handler),
            liveness: ToolLiveness::default(),
        })
    }

    fn from_parts(
        definition: ToolDefinition,
        embedding: Option<Arc<ToolEmbeddingDescriptor>>,
        handler: ErasedHandler,
        liveness: ToolLiveness,
    ) -> Self {
        Self {
            definition: Arc::new(definition),
            embedding,
            key: Key::new_unchecked(handler.key().clone()),
            generated_key: false,
            handler,
            liveness,
        }
    }

    /// Serve this registration under `key` instead of the default
    /// `tool:<name>`.
    pub fn with_key(mut self, key: Key<ToolCallRequest>) -> Self {
        self.key = key;
        self.generated_key = false;
        self
    }

    /// Serve this registration under a `key` that a registry generated.
    /// A registry that receives a copy generates a new key.
    pub fn with_generated_key(mut self, key: Key<ToolCallRequest>) -> Self {
        self.key = key;
        self.generated_key = true;
        self
    }

    /// Whether a registry generated the key.
    pub fn has_generated_key(&self) -> bool {
        self.generated_key
    }

    /// The tool's name.
    pub fn name(&self) -> String {
        self.definition.name.to_string()
    }

    /// The key the handler is served under: a tool key, proven at
    /// construction (the descriptor was checked to be tool-family).
    pub fn key(&self) -> &Key<ToolCallRequest> {
        &self.key
    }

    /// The erased handler.
    pub fn handler(&self) -> &ErasedHandler {
        &self.handler
    }

    /// Borrow the shared definition advertised to the model.
    pub fn definition(&self) -> &Arc<ToolDefinition> {
        &self.definition
    }

    /// The embedding context, for retrievable tools.
    pub fn embedding(&self) -> Option<&ToolEmbeddingDescriptor> {
        self.embedding.as_deref()
    }

    /// Whether the tool's owner still serves it (`true` without a probe).
    pub fn is_live(&self) -> bool {
        self.liveness.is_live()
    }

    /// Execute inline on a dispatch snapshot of inbound context. On completion,
    /// replace result metadata with what the tool published, or an empty result
    /// map if nothing was published. Inbound values remain unchanged; dropping
    /// the future mid-call leaves the caller's entire context unchanged.
    /// Handler errors and wrong-family outcomes become failed tool results.
    pub async fn execute(&self, args: String, context: &mut ToolContext) -> ToolResult {
        let name = self.name();
        // Context travels outside the serializable effect payload.
        let published = crate::tool::PublishedContext::new();
        let outcome = crate::serve::serve_inline_with(
            &self.handler,
            EffectKind::ToolCall { name, args },
            vec![Arc::new(context.for_dispatch()), published.clone()],
        )
        .await;
        // What the tool published is this call's result metadata; a handler
        // that published nothing (or never ran) leaves an empty result map.
        context.accept_dispatch_result(published.take().unwrap_or_default());
        outcome
            .and_then(ToolCallRequest::unwrap)
            .unwrap_or_else(|report| ToolResult::failed(report.into()))
    }
}

impl From<DynamicTool> for RegisteredTool {
    fn from(tool: DynamicTool) -> Self {
        let (definition, handler, liveness) = tool.into_parts();
        Self::from_parts(definition, None, handler, liveness)
    }
}
