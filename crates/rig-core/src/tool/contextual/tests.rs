use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::{
    effect::{Answered, EffectId, EffectKind},
    message::ToolName,
    serve::{Dispatch, ErasedHandler},
    tool::{ContextValue, DynamicTool, PublishedContext, ToolContext, ToolOutput},
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Tag(String);

impl ContextValue for Tag {
    const KEY: &'static str = "test.tag";
}

#[tokio::test]
async fn dynamic_tool_borrows_context_across_await_and_is_send_sync() {
    #[cfg(not(target_family = "wasm"))]
    {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DynamicTool>();
    }

    let tool = DynamicTool::new_with_context(
        ToolName::new("borrow_ctx").expect("valid name"),
        "Reads and writes dispatch context across an await point",
        serde_json::json!({"type": "object"}),
        |context: &mut ToolContext, args| {
            Box::pin(async move {
                let prefix = context
                    .get::<Tag>()
                    .expect("decodes tag")
                    .map(|tag| tag.0)
                    .unwrap_or_else(|| "none".to_owned());
                tokio::task::yield_now().await;
                context
                    .insert_result(Tag(format!("seen:{prefix}")))
                    .expect("inserts result tag");
                Ok(ToolOutput::text(format!("{prefix}:{args}")))
            })
        },
    );

    let mut inbound = ToolContext::new();
    inbound.insert(Tag("ok".to_owned())).expect("inserts tag");
    let published = Arc::new(PublishedContext::default());
    let dispatch = Dispatch::new(EffectId::from_raw(1), false)
        .with_scope(Arc::new(inbound))
        .with_scope(published.clone());

    let outcome = ErasedHandler::new(tool)
        .handle(
            EffectKind::ToolCall {
                name: "borrow_ctx".to_owned(),
                args: r#"{"n":1}"#.to_owned(),
            },
            dispatch,
        )
        .await
        .into_outcome()
        .await
        .expect("tool succeeds");

    let Answered::ToolResult { result } = outcome else {
        panic!("expected tool answer, got {outcome:?}");
    };
    assert_eq!(result.output(), &ToolOutput::text(r#"ok:{"n":1}"#));
    assert_eq!(
        published
            .take()
            .expect("tool published context")
            .result::<Tag>()
            .expect("decodes published"),
        Some(Tag("seen:ok".to_owned()))
    );
}
