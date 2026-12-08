use serde_json::json;
use tokio::io::AsyncWriteExt;

use super::{RpcError, Transport, parse_response};

#[tokio::test]
async fn a_line_that_is_not_utf_8_is_passed_over_and_the_next_is_read() {
    let (mut theirs, ours) = tokio::io::duplex(1 << 10);
    let sent = theirs.write_all(b"\xff\xfe\n{\"id\":1,\"result\":{}}\r\n{\"id\":2}");
    assert!(sent.await.is_ok());
    drop(theirs);
    let (reader, writer) = tokio::io::split(ours);
    let mut transport = Transport::new(reader, writer);

    let first = transport.next_object().await.ok();
    assert_eq!(first, Some(json!({ "id": 1, "result": {} })));
    // The last line needs no ending, and the end is the program's exit.
    assert_eq!(transport.next_object().await.ok(), Some(json!({ "id": 2 })));
    assert_eq!(transport.next_object().await.ok(), None);
}

#[test]
fn a_response_is_its_result_or_how_the_program_refused() {
    assert_eq!(parse_response(&json!({ "id": 1 })), Ok(json!(null)));
    assert_eq!(
        parse_response(&json!({ "id": 1, "result": { "a": 1 } })),
        Ok(json!({ "a": 1 }))
    );
    assert_eq!(
        parse_response(&json!({ "id": 1, "result": 2, "error": null })),
        Ok(json!(2))
    );
    let refused = parse_response(&json!({ "id": 1, "error": { "code": -32000, "message": "no" } }));
    let expected = RpcError::Refused {
        code: -32000,
        message: "no".to_owned(),
    };
    assert_eq!(refused, Err(expected));
    assert_eq!(
        parse_response(&json!({ "id": 1, "error": {} })).map_err(String::from),
        Err("the request failed (0)".to_owned())
    );
}
