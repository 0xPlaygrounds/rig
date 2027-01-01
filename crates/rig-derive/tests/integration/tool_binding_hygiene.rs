use rig_core::tool::{Tool, ToolContext, ToolExecutionError};
use rig_derive::rig_tool;

#[rig_tool]
fn args(value: String) -> Result<String, ToolExecutionError> {
    Ok(value)
}

#[rig_tool]
async fn _context(
    _state: &mut rig_core::tool::ToolContext,
    value: String,
) -> Result<String, ToolExecutionError> {
    Ok(value)
}

#[tokio::test]
async fn function_named_args_is_not_shadowed() {
    let result = Tool::call(
        &Args,
        &mut ToolContext::new(),
        ArgsParameters {
            value: "portable".into(),
        },
    )
    .await;
    assert_eq!(result.ok().as_deref(), Some("portable"));
}

#[tokio::test]
async fn function_named_context_is_not_shadowed() {
    let result = Tool::call(
        &Context,
        &mut ToolContext::new(),
        ContextParameters {
            value: "contextual".into(),
        },
    )
    .await;
    assert_eq!(result.ok().as_deref(), Some("contextual"));
}

#[tokio::test]
async fn nested_free_function_keeps_lexical_resolution() {
    #[rig_tool]
    fn args(value: u32) -> Result<u32, ToolExecutionError> {
        Ok(value + 1)
    }

    assert_eq!(
        Tool::call(&Args, &mut ToolContext::new(), ArgsParameters { value: 41 })
            .await
            .ok(),
        Some(42)
    );
}

#[tokio::test]
async fn raw_identifiers_produce_unprefixed_tool_and_parameter_names() {
    #[rig_tool]
    fn r#move(r#type: String) -> Result<String, ToolExecutionError> {
        Ok(r#type)
    }

    assert_eq!(Move::NAME, "move");
    assert_eq!(
        MOVE.parameters()
            .pointer("/properties/type/description")
            .and_then(serde_json::Value::as_str),
        Some("Parameter type")
    );
    let result = MOVE
        .call(
            &mut ToolContext::new(),
            MoveParameters {
                r#type: "slide".into(),
            },
        )
        .await;
    assert_eq!(result.ok().as_deref(), Some("slide"));
}

#[test]
fn raw_function_name_respects_explicit_tool_name() {
    #[rig_tool(name = "find-match")]
    fn r#match() -> Result<(), ToolExecutionError> {
        Ok(())
    }

    assert_eq!(Match::NAME, "find-match");
}
