use super::*;

#[tokio::test]
async fn only_the_watched_desktops_pointer_is_reported() -> io::Result<()> {
    let (mut server, mut client) = tokio::io::duplex(4096);
    let pointer = |sub: u64, desktop: &str, x: u32| {
        json!({"type":"pointer","sub":sub,"desktop":desktop,"x":x,"y":2,"buttons":1,
            "presses":3,"from_a_later_server":true})
    };
    for msg in [
        pointer(1, "d", 9),
        json!({"type":"desktops","desktops":[{"agent":"a","id":"d"},{"agent":"b","id":"e"}]}),
        pointer(0, "d", 9),
        pointer(1, "e", 9),
        pointer(1, "d", 5),
        json!({"type":"some_later_message","sub":1}),
        json!({"type":"closed","sub":1,"desktop":"d"}),
        pointer(1, "d", 7),
    ] {
        write(&mut server, msg).await?;
    }
    server.shutdown().await?;
    let seen = std::cell::RefCell::new(Vec::new());
    let observe = |update| {
        seen.borrow_mut().push(match update {
            Update::Pointer(at) => Some(at),
            _ => None,
        })
    };
    let ended = follow(&mut client, "a", "png", &observe, &Notify::new()).await;
    if !ended.is_err_and(|e| e.kind() == io::ErrorKind::UnexpectedEof) {
        return Err(io::Error::other(
            "a pointer or unknown message ended the stream",
        ));
    }
    let at = Pointer {
        x: 5,
        y: 2,
        pressed: true,
        presses: 3,
    };
    // The clear on subscribing, the one pointer of its subscription, then its close.
    if seen.into_inner() != [None, Some(at), None] {
        return Err(io::Error::other("wrong pointers reported"));
    }
    Ok(())
}

#[tokio::test]
async fn capture_failure_does_not_end_desktop_discovery() -> io::Result<()> {
    let (mut server, mut client) = tokio::io::duplex(4096);
    let listing = |id: &str| json!({"type":"desktops","desktops":[{"agent":"a","id":id}]});
    for msg in [
        listing("old"),
        json!({"type":"error","sub":1,"message":"capture ended"}),
        listing("new"),
        json!({"type":"error","sub":1,"message":"late error"}),
        json!({"type":"error","sub":null,"message":"connection ended"}),
    ] {
        write(&mut server, msg).await?;
    }
    server.shutdown().await?;
    let errors = std::cell::RefCell::new(Vec::new());
    let observe = |update| {
        if let Update::Error(reason) = update {
            errors.borrow_mut().push(reason);
        }
    };
    let result = follow(&mut client, "a", "raw", &observe, &Notify::new()).await;
    if errors.into_inner() != ["capture ended"] {
        return Err(io::Error::other("wrong subscription errors reported"));
    }
    if !result.is_err_and(|e| e.to_string() == "connection ended") {
        return Err(io::Error::other("discovery ended before connection error"));
    }
    drop(client);
    for expected in ["old", "new"] {
        let n = server.read_u32_le().await?;
        if server.read_u32_le().await? != 0 {
            return Err(io::Error::other("unexpected subscription payload"));
        }
        let mut bytes = vec![0; n as usize];
        server.read_exact(&mut bytes).await?;
        let msg: Value = serde_json::from_slice(&bytes)?;
        if msg.get("desktop").and_then(Value::as_str) != Some(expected) {
            return Err(io::Error::other(format!(
                "expected subscription to {expected}"
            )));
        }
    }
    Ok(())
}
