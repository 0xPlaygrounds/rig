use rig_agent::tool::{Tool, ToolContext, tool_definition};
use rig_core::tool::ToolExecutionError;
use rig_derive::rig_tool;

/// Move a file.
#[rig_tool]
fn r#move(from: String, to: String) -> Result<String, ToolExecutionError> {
    Ok(format!("{from} -> {to}"))
}

/// Echo a value.
#[rig_tool]
fn echo_raw_param(r#type: String) -> Result<String, ToolExecutionError> {
    Ok(r#type)
}

#[rig_tool(params(r#type = "Kind to match"))]
async fn r#match(r#type: String) -> Result<String, ToolExecutionError> {
    Ok(format!("matched:{}", r#type))
}

#[tokio::test]
async fn raw_ident_fn_name_strips_prefix() {
    let tool = &MOVE;
    let definition = tool_definition(tool);

    assert_eq!(Move::NAME, "move");
    assert_eq!(definition.name, "move");

    let mut ctx = ToolContext::default();
    let out = tool
        .call(
            &mut ctx,
            MoveParameters {
                from: "a".to_string(),
                to: "b".to_string(),
            },
        )
        .await
        .unwrap();
    assert_eq!(out, "a -> b");
}

#[tokio::test]
async fn raw_ident_param_default_description_strips_prefix() {
    let schema = EchoRawParam.parameters();
    let desc = schema["properties"]["type"]["description"]
        .as_str()
        .expect("type description");
    assert_eq!(desc, "Parameter type");
}

#[tokio::test]
async fn raw_ident_async_fn_and_explicit_param_description() {
    let tool = &MATCH;
    assert_eq!(Match::NAME, "match");

    let schema = tool.parameters();
    let desc = schema["properties"]["type"]["description"]
        .as_str()
        .expect("type description");
    assert_eq!(desc, "Kind to match");

    let mut ctx = ToolContext::default();
    let out = tool
        .call(
            &mut ctx,
            MatchParameters {
                r#type: "glob".to_string(),
            },
        )
        .await
        .unwrap();
    assert_eq!(out, "matched:glob");
}
