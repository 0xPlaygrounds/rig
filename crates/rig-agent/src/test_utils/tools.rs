//! Tool helpers for deterministic tests.

use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::json;

use rig_core::{
    message::{ImageMediaType, ToolResultContent},
    vector_store::{
        VectorSearchIdResult, VectorSearchRequest, VectorSearchResult, VectorStoreError,
        VectorStoreIndex, request::Filter,
    },
    wasm_compat::WasmCompatSend,
};

use crate::tool::{Tool, ToolContext, ToolErrorKind, ToolExecutionError, ToolOutput, ToolSet};

/// Shared error type for mock tools.
#[derive(Debug, thiserror::Error)]
#[error("Mock tool error")]
pub struct MockToolError;

/// Arguments for arithmetic mock tools.
#[derive(Deserialize)]
pub struct MockOperationArgs {
    x: i32,
    y: i32,
}

macro_rules! mock_tool {
    (
        $ty:ty, name: $name:expr, desc: $desc:expr,
        $(err: $err:ty,)? $(args: $args:ty,)? output: $out:ty,
        $(params: $params:expr,)?
        call: |$this:pat_param, $ctx:pat_param, $arg:pat_param| $body:block
        $(, map_error: |$mthis:pat_param, $merr:pat_param| $mbody:block)?
    ) => {
        impl Tool for $ty {
            const NAME: &'static str = $name;
            type Error = mock_tool!(@or $($err)? ; MockToolError);
            type Args = mock_tool!(@or $($args)? ; serde_json::Value);
            type Output = $out;
            fn description(&self) -> String { $desc.to_string() }
            fn parameters(&self) -> serde_json::Value {
                mock_tool!(@params $($params)?)
            }
            async fn call(
                &self,
                context: &mut ToolContext,
                args: Self::Args,
            ) -> Result<Self::Output, Self::Error> {
                let ($this, $ctx, $arg) = (self, context, args);
                $body
            }
            $(
                fn map_error(&self, error: Self::Error) -> ToolExecutionError {
                    let ($mthis, $merr) = (self, error);
                    $mbody
                }
            )?
        }
    };
    (@or $t:ty ; $default:ty) => { $t };
    (@or ; $default:ty) => { $default };
    (@params $p:expr) => { $p };
    (@params) => { json!({ "type": "object", "properties": {} }) };
}

fn binary_op_params(x_desc: &str, y_desc: &str) -> serde_json::Value {
    json!({
        "type": "object",
        "properties": {
            "x": { "type": "number", "description": x_desc },
            "y": { "type": "number", "description": y_desc }
        },
        "required": ["x", "y"],
    })
}

/// A mock tool that adds `x` and `y`.
#[derive(Deserialize, Serialize)]
pub struct MockAddTool;

mock_tool!(
    MockAddTool, name: "add", desc: "Add x and y together",
    args: MockOperationArgs, output: i32,
    params: binary_op_params("The first number to add", "The second number to add"),
    call: |_, _, args| { Ok(args.x + args.y) }
);

/// A caller-injected context value, like a session id or auth token carried in
/// a [`ToolContext`](crate::tool::ToolContext).
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct SessionId(pub String);

impl rig_core::tool::ContextValue for SessionId {
    const KEY: &'static str = "test.session_id";
}

/// A mock tool that records whatever it observed in its per-call
/// [`ToolContext`], so tests can assert the context reached tool execution.
///
/// The single `call` method records `session:<id>` (or `no-session`).
#[derive(Clone, Default)]
pub struct MockContextProbeTool {
    /// One entry per call, in call order — lets tests assert across multiple
    /// tool-call rounds, not just the most recent.
    seen: Arc<Mutex<Vec<String>>>,
}

impl MockContextProbeTool {
    /// What the tool observed on its most recent call, if it has been called.
    pub fn observed(&self) -> Option<String> {
        crate::lock(&self.seen).last().cloned()
    }

    /// Everything the tool observed, one entry per call in call order.
    pub fn observations(&self) -> Vec<String> {
        crate::lock(&self.seen).clone()
    }
}

mock_tool!(
    MockContextProbeTool, name: "context_probe",
    desc: "Records the SessionId observed in its call context",
    err: ToolExecutionError, output: String,
    call: |this, context, _| {
        let observed = match context.get::<SessionId>()? {
            Some(session) => format!("session:{}", session.0),
            None => "no-session".to_string(),
        };
        crate::lock(&this.seen).push(observed.clone());
        Ok(observed)
    }
);

/// A mock tool that subtracts `y` from `x`.
#[derive(Deserialize, Serialize)]
pub struct MockSubtractTool;

mock_tool!(
    MockSubtractTool, name: "subtract", desc: "Subtract y from x",
    args: MockOperationArgs, output: i32,
    params: binary_op_params("The number to subtract from", "The number to subtract"),
    call: |_, _, args| { Ok(args.x - args.y) }
);

/// Create a [`ToolSet`] containing [`MockAddTool`] and [`MockSubtractTool`].
pub fn mock_math_toolset() -> ToolSet {
    let mut toolset = ToolSet::default();
    toolset.add_tool(MockAddTool);
    toolset.add_tool(MockSubtractTool);
    toolset
}

/// A mock tool named `generate_test_image` that returns a 1x1 red PNG image payload.
#[derive(Debug, Deserialize, Serialize)]
pub struct MockImageGeneratorTool;

mock_tool!(
    MockImageGeneratorTool, name: "generate_test_image",
    desc: "Generates a small test image (a 1x1 red pixel). Call this tool when asked to generate or show an image.",
    output: ToolOutput,
    params: json!({ "type": "object", "properties": {}, "required": [] }),
    call: |_, _, _| {
        Ok(ToolOutput::one(ToolResultContent::image_base64(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==",
            Some(ImageMediaType::PNG),
            None,
        )))
    }
);

/// A mock tool that returns a JSON object.
#[derive(Deserialize, Serialize)]
pub struct MockObjectOutputTool;

mock_tool!(
    MockObjectOutputTool, name: "object_output", desc: "Returns an object",
    output: serde_json::Value,
    call: |_, _, _| { Ok(json!({ "status": "ok", "count": 42 })) }
);

/// A mock tool named `example_tool` that returns `"Example answer"`.
pub struct MockExampleTool;

mock_tool!(
    MockExampleTool, name: "example_tool", desc: "A tool that returns some example text.",
    args: (), output: String,
    params: json!({ "type": "object", "properties": {}, "required": [] }),
    call: |_, _, _| { Ok("Example answer".to_string()) }
);

/// A vector index that returns a predefined list of tool IDs from `top_n_ids`.
pub struct MockToolIndex {
    tool_ids: Vec<String>,
}

impl MockToolIndex {
    /// Create a tool index that returns the given IDs in order.
    pub fn new(tool_ids: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            tool_ids: tool_ids.into_iter().map(Into::into).collect(),
        }
    }
}

impl VectorStoreIndex for MockToolIndex {
    type Filter = Filter<serde_json::Value>;

    async fn top_n<T: for<'a> Deserialize<'a> + WasmCompatSend>(
        &self,
        _req: VectorSearchRequest,
    ) -> Result<Vec<VectorSearchResult<T>>, VectorStoreError> {
        Ok(vec![])
    }

    async fn top_n_ids(
        &self,
        _req: VectorSearchRequest,
    ) -> Result<Vec<VectorSearchIdResult>, VectorStoreError> {
        Ok(self
            .tool_ids
            .iter()
            .enumerate()
            .map(|(i, id)| VectorSearchIdResult {
                score: 1.0 - (i as f64 * 0.1),
                id: id.clone(),
            })
            .collect())
    }
}

/// Error type for [`MockFailingTool`], carrying a fixed message.
#[derive(Debug, thiserror::Error)]
#[error("mock tool call failed")]
pub struct MockFailure;

/// A tool that always fails with a configured [`ToolErrorKind`]. Used to exercise structured
/// tool-failure surfacing (timeout, not-found, rate-limited, …) without a live
/// provider. Registered under the name `flaky_tool`.
#[derive(Clone)]
pub struct MockFailingTool {
    kind: ToolErrorKind,
}

impl MockFailingTool {
    /// A tool that fails with the given classification every call.
    pub fn new(kind: ToolErrorKind) -> Self {
        Self { kind }
    }
}

mock_tool!(
    MockFailingTool, name: "flaky_tool", desc: "A tool that always fails",
    err: MockFailure, output: String,
    call: |_, _, _| { Err(MockFailure) },
    map_error: |this, error| {
        let error = ToolExecutionError::new(this.kind, error.to_string()).with_source(error);
        match this.kind {
            ToolErrorKind::NotFound => error.with_http_status(404),
            ToolErrorKind::RateLimited => error.with_http_status(429),
            _ => error,
        }
    }
);

/// A tool failure with separate operator and model-visible feedback.
#[derive(Clone)]
pub struct MockHandledFailureTool;

mock_tool!(
    MockHandledFailureTool, name: "lookup", desc: "Looks up a record", output: String,
    call: |_, _, _| { Err(MockToolError) },
    map_error: |_, error| {
        ToolExecutionError::not_found("record id 42 is missing")
            .with_http_status(404)
            .with_model_feedback("no record found for id 42; try a different id")
            .with_source(error)
    }
);

/// A tool that refuses execution, distinct from a framework policy skip.
#[derive(Clone)]
pub struct MockDeniedTool;

mock_tool!(
    MockDeniedTool, name: "guarded", desc: "A tool with an internal authorization check",
    output: String,
    call: |_, _, _| { Err(MockToolError) },
    map_error: |_, error| {
        ToolExecutionError::refused("operator authorization policy rejected the request")
            .with_model_feedback("access to this resource is not permitted")
            .with_source(error)
    }
);

/// Cloneable metadata a [`MockMetadataTool`] attaches to its result, used to
/// verify that result metadata reaches hooks without being sent to the model.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MockRequestId(pub String);

impl rig_core::tool::ContextValue for MockRequestId {
    const KEY: &'static str = "test.mock_request_id";
}

/// A tool whose success carries a [`MockRequestId`] in its result metadata.
/// Registered under the name `with_meta`.
#[derive(Clone)]
pub struct MockMetadataTool;

mock_tool!(
    MockMetadataTool, name: "with_meta", desc: "Succeeds and attaches request metadata",
    output: String,
    call: |_, context, _| {
        context
            .insert_result(MockRequestId("req-7".to_string()))
            .map_err(|_| MockToolError)?;
        Ok("done".to_string())
    }
);

/// Wraps a tool and counts how many times its body runs.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct Counted<T>(pub T, pub Arc<std::sync::atomic::AtomicU32>);

#[cfg(test)]
impl<T: Tool> Tool for Counted<T> {
    const NAME: &'static str = T::NAME;
    type Error = T::Error;
    type Args = T::Args;
    type Output = T::Output;

    fn description(&self) -> String {
        self.0.description()
    }

    fn parameters(&self) -> serde_json::Value {
        self.0.parameters()
    }

    async fn call(
        &self,
        context: &mut crate::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        self.1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.0.call(context, args).await
    }
}
