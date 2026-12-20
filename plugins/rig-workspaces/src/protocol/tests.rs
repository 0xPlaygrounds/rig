use super::*;

#[test]
fn decodes_frames_across_arbitrary_chunk_boundaries() {
    let mut stream = Vec::new();
    let mut expected = Vec::new();
    for bytes in [b"hello".as_slice(), b"", "café 🦀".as_bytes()] {
        stream.push(TAG_DATA);
        stream.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        stream.extend_from_slice(bytes);
        expected.push(ServerFrame::Output(bytes.to_vec()));
    }
    stream.push(TAG_EXIT);
    stream.extend_from_slice(&(-15i32).to_le_bytes());
    expected.push(ServerFrame::Exit(-15));

    for chunk_size in [1usize, 2, 3, 4, 5, 7, 13, stream.len()] {
        let mut decoder = FrameDecoder::new();
        let mut got = Vec::new();
        for chunk in stream.chunks(chunk_size) {
            decoder.push(chunk);
            while let Ok(Some(frame)) = decoder.next_server_frame() {
                got.push(frame);
            }
        }
        assert_eq!(got, expected, "chunk_size={chunk_size}");
        assert!(!decoder.has_buffered_bytes());
    }
}

#[test]
fn rejects_unknown_tag_and_oversized_frame() {
    assert_eq!(MAX_FRAME_LEN, 1024 * 1024);

    let mut bad_tag = FrameDecoder::new();
    bad_tag.push(&[0x7f, 0, 0, 0, 0]);
    assert_eq!(
        bad_tag.next_server_frame(),
        Err(DecodeError::UnknownTag(0x7f))
    );

    let mut decoder = FrameDecoder::new();
    decoder.push(&[TAG_DATA, 0, 0, 16, 0]); // 1 MiB, little endian
    let payload = vec![b'a'; MAX_FRAME_LEN];
    decoder.push(&payload);
    assert_eq!(
        decoder.next_server_frame(),
        Ok(Some(ServerFrame::Output(payload)))
    );
    decoder.push(&[TAG_DATA, 1, 0, 16, 0]);
    assert_eq!(
        decoder.next_server_frame(),
        Err(DecodeError::FrameTooLarge(MAX_FRAME_LEN + 1))
    );
}

#[test]
fn encode_input_chunks_at_one_mib() {
    let input = vec![b'z'; MAX_FRAME_LEN + 17];
    let encoded = encode_input(&input);
    let (first, second) = encoded.split_at(5 + MAX_FRAME_LEN);
    assert!(first.starts_with(&[TAG_DATA, 0, 0, 16, 0]));
    assert!(second.starts_with(&[TAG_DATA, 17, 0, 0, 0]));
    assert_eq!(second.len(), 5 + 17);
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
fn terminal_names_use_holder_grammar_not_peer_alias_grammar() {
    let max = "x".repeat(rig_hold::MAX_NAME_LEN);
    for name in ["-", "Build", "a.b", "é", &max, &format!("{max}x")] {
        let valid = rig_hold::validate_name(name).is_ok();
        let expected = valid.then_some(name);
        assert_eq!(name.parse::<WorkspaceTarget>().is_ok(), valid);
        assert_eq!(
            format!("Host_A.test:{name}")
                .parse::<WorkspaceTarget>()
                .is_ok(),
            valid
        );
        assert_eq!(
            parse_local_socket_name(&format!("term-{name}.sock")),
            expected
        );
        assert_eq!(parse_remote_service_name(&format!("term-{name}")), expected);
    }
}

#[test]
fn peers_sort_by_alias_and_require_unique_aliases_and_ids() {
    use serde_json::json;

    let line = r#"{"peers":[{"alias":"z","id":"p1"},{"alias":"a","id":"p2"}]}"#;
    assert!(matches!(
        parse_peers_reply(line).as_deref(),
        Ok([a, z]) if a.alias == "a" && a.id == "p2" && z.alias == "z" && z.id == "p1"
    ));
    for other in [
        json!({"alias":"a","id":"p2"}),
        json!({"alias":"b","id":"p1"}),
        json!({"alias":"b","id":""}),
        json!({"alias":"b"}),
    ] {
        let line = json!({"peers":[{"alias":"a","id":"p1"},other]}).to_string();
        assert!(parse_peers_reply(&line).is_err(), "{line}");
    }
}

#[test]
fn only_matching_services_can_replace_stale_path_metadata() {
    let mut peer = PeerInfo {
        alias: "box2".into(),
        id: "p1".into(),
        connected: true,
        direct: true,
    };
    let original = peer.clone();
    for line in [
        r#"{"services":["term-main"],"direct":false}"#,
        r#"{"services":["term-main"],"direct":false,"id":"p2"}"#,
    ] {
        assert!(parse_services_reply(line, &mut peer).is_err(), "{line}");
        assert_eq!(peer, original);
    }
    let line = r#"{"services":["term-main"],"direct":false,"id":"p1"}"#;
    assert_eq!(
        parse_services_reply(line, &mut peer),
        Ok(vec!["term-main".into()])
    );
    assert_eq!(
        peer,
        PeerInfo {
            direct: false,
            ..original
        }
    );
}

#[test]
fn open_reply_distinguishes_success_and_refusal() {
    assert_eq!(
        parse_open_reply("{\"ok\":true,\"direct\":true,\"id\":\"p1\"}"),
        Ok(OpenReply::Ok {
            direct: true,
            id: "p1".into()
        })
    );
    assert_eq!(
        parse_open_reply("{\"error\":\"no such peer\"}"),
        Ok(OpenReply::Error("no such peer".to_owned()))
    );
}
