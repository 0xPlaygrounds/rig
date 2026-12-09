use serde_json::json;

use super::*;

/// The wire shape the worker bootstrap reads and writes.
#[test]
fn messages_are_json_tagged_by_type_as_the_worker_reads_them() {
    let exec = HostToWorker::Exec {
        code: "return 1".to_owned(),
        tools: vec!["read".to_owned()],
        timeout_ms: 5,
    };
    let reply = HostToWorker::ToolReply {
        id: 2,
        result: ToolReply::Error {
            message: "no".to_owned(),
        },
    };
    let sent =
        [exec, reply, HostToWorker::Terminate].map(|message| serde_json::to_value(message).ok());
    assert_eq!(
        sent,
        [
            Some(json!({ "type": "exec", "code": "return 1", "tools": ["read"], "timeout_ms": 5 })),
            Some(
                json!({ "type": "tool_reply", "id": 2, "result": { "status": "error", "message": "no" } })
            ),
            Some(json!({ "type": "terminate" })),
        ]
    );
    let call = r#"{"type":"call_tool","id":1,"name":"read","args":{"path":"a"}}"#;
    let call: Result<WorkerToHost, _> = serde_json::from_str(call);
    let expected = WorkerToHost::CallTool {
        id: 1,
        name: "read".to_owned(),
        args: json!({ "path": "a" }),
    };
    assert_eq!(call.ok(), Some(expected));
}

#[test]
fn a_message_with_an_unknown_type_or_field_is_refused() {
    for raw in [
        r#"{"type":"spawn"}"#,
        r#"{"type":"log","text":"a","extra":1}"#,
        r#"{"type":"call_tool","id":-1,"name":"read","args":{}}"#,
        r#"{"id":1}"#,
    ] {
        assert!(serde_json::from_str::<WorkerToHost>(raw).is_err(), "{raw}");
    }
}
