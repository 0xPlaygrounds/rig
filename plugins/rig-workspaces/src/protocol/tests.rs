use super::*;

#[test]
fn decodes_frames_across_arbitrary_chunk_boundaries() {
    let mut stream = Vec::new();
    // Output frame 1: "hello"
    stream.push(TAG_DATA);
    stream.extend_from_slice(&5u32.to_le_bytes());
    stream.extend_from_slice(b"hello");
    // Empty output frame
    stream.push(TAG_DATA);
    stream.extend_from_slice(&0u32.to_le_bytes());
    // Output frame 2: UTF-8 payload
    let utf8 = "café 🦀".as_bytes();
    stream.push(TAG_DATA);
    stream.extend_from_slice(&u32::try_from(utf8.len()).unwrap_or(0).to_le_bytes());
    stream.extend_from_slice(utf8);
    // Exit frame with negative exit code
    stream.push(TAG_EXIT);
    stream.extend_from_slice(&(-15i32).to_le_bytes());

    let expected = vec![
        ServerFrame::Output(b"hello".to_vec()),
        ServerFrame::Output(Vec::new()),
        ServerFrame::Output(utf8.to_vec()),
        ServerFrame::Exit(-15),
    ];

    for chunk_size in [1usize, 2, 3, 4, 5, 7, 13, stream.len()] {
        let mut decoder = FrameDecoder::new();
        let mut got = Vec::new();
        for chunk in stream.chunks(chunk_size) {
            decoder.push(chunk);
            loop {
                let decoded = decoder.next_frame();
                assert!(decoded.is_ok(), "chunk_size={chunk_size}: {decoded:?}");
                match decoded {
                    Ok(Some(frame)) => got.push(frame),
                    Ok(None) | Err(_) => break,
                }
            }
        }
        assert_eq!(got, expected, "chunk_size={chunk_size}");
    }
}

#[test]
fn rejects_unknown_tag_and_oversized_frame() {
    let mut bad_tag = FrameDecoder::new();
    bad_tag.push(&[0x7f, 0, 0, 0, 0]);
    assert_eq!(bad_tag.next_frame(), Err(DecodeError::UnknownTag(0x7f)));

    let mut huge = FrameDecoder::new();
    huge.push(&[TAG_DATA]);
    let over = u32::try_from(MAX_FRAME_LEN + 1).unwrap_or(u32::MAX);
    huge.push(&over.to_le_bytes());
    assert_eq!(
        huge.next_frame(),
        Err(DecodeError::FrameTooLarge(MAX_FRAME_LEN + 1))
    );
}

#[test]
fn encodes_input_and_resize_frames() {
    assert_eq!(encode_resize(120, 40), [TAG_RESIZE, 120, 0, 40, 0]);
    assert_eq!(encode_resize(300, 100), [TAG_RESIZE, 44, 1, 100, 0]);
    assert_eq!(
        encode_input(b"abc"),
        vec![TAG_DATA, 3, 0, 0, 0, b'a', b'b', b'c']
    );
    assert!(encode_input(b"").is_empty());
}

#[test]
fn parses_targets_and_rejects_invalid_ones() {
    assert_eq!("main".parse(), Ok(WorkspaceTarget::local("main")));
    assert_eq!(
        "box2:dev".parse(),
        Ok(WorkspaceTarget::remote("box2", "dev"))
    );
    for invalid in [
        "", "   ", ":dev", "box2:", "a:b:c", "../evil", "box2/x:y", "a b",
    ] {
        assert!(
            invalid.parse::<WorkspaceTarget>().is_err(),
            "expected `{invalid}` to fail"
        );
    }
    assert_eq!(parse_local_socket_name("term-main.sock"), Some("main"));
    assert_eq!(parse_local_socket_name("other.sock"), None);
    assert_eq!(parse_local_socket_name("term-.sock"), None);
    assert_eq!(parse_remote_service_name("term-main"), Some("main"));
    assert_eq!(parse_remote_service_name("agents"), None);
}

#[test]
fn json_line_preserves_trailing_binary_frame_bytes() {
    let mut buf = b"{\"ok\":true,\"direct\":true}\n\x00\x02\x00\x00\x00hi".to_vec();
    let line = take_json_line(&mut buf);
    assert_eq!(line, Ok(Some("{\"ok\":true,\"direct\":true}".to_owned())));
    assert_eq!(
        parse_open_reply("{\"ok\":true,\"direct\":true}"),
        Ok(OpenReply::Ok { direct: true })
    );
    assert_eq!(
        parse_open_reply("{\"error\":\"no such peer\"}"),
        Ok(OpenReply::Error("no such peer".to_owned()))
    );

    let mut decoder = FrameDecoder::with_initial(buf);
    assert_eq!(
        decoder.next_frame(),
        Ok(Some(ServerFrame::Output(b"hi".to_vec())))
    );
}
