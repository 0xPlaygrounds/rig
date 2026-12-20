use std::io::ErrorKind;

use super::{
    ClientFrame, FrameDecoder, MAX_FRAME_LEN, ProtocolError, ServerFrame, TAG_DATA, TAG_EXIT,
    TAG_RESIZE, encode_client_frame, encode_server_frame, read_server_frame, write_server_frame,
};

#[test]
fn client_frames_round_trip_byte_by_byte() {
    let frames = vec![
        ClientFrame::Resize { cols: 80, rows: 24 },
        ClientFrame::Input(b"hello\r\n".to_vec()),
        ClientFrame::Input(Vec::new()),
        ClientFrame::Resize {
            cols: 200,
            rows: 55,
        },
    ];
    let mut wire = Vec::new();
    for frame in &frames {
        encode_client_frame(frame, &mut wire);
    }

    let mut decoder = FrameDecoder::new();
    let mut decoded = Vec::new();
    for byte in &wire {
        decoder.push(&[*byte]);
        while let Ok(Some(frame)) = decoder.next_client_frame() {
            decoded.push(frame);
        }
    }
    assert_eq!(decoded, frames);
    assert!(!decoder.has_buffered_bytes());
}

#[test]
fn server_frames_round_trip_streaming_and_blocking() {
    let frames = vec![
        ServerFrame::Output(b"\x1b[2Jhello".to_vec()),
        ServerFrame::Output(Vec::new()),
        ServerFrame::Exit(42),
        ServerFrame::Exit(-1),
    ];
    let mut wire = Vec::new();
    for frame in &frames {
        assert!(write_server_frame(&mut wire, frame).is_ok());
    }

    let mut reader = wire.as_slice();
    for frame in &frames {
        assert_eq!(
            read_server_frame(&mut reader).ok().flatten().as_ref(),
            Some(frame)
        );
    }
    assert!(matches!(read_server_frame(&mut reader), Ok(None)));
    for split in 0..=wire.len() {
        let mut decoder = FrameDecoder::new();
        let mut decoded = Vec::new();
        let (first, second) = wire.split_at(split);
        for chunk in [first, second] {
            decoder.push(chunk);
            while let Ok(Some(frame)) = decoder.next_server_frame() {
                decoded.push(frame);
            }
        }
        assert_eq!(decoded, frames, "split {split}");
        assert!(!decoder.has_buffered_bytes());
    }
}

#[test]
fn wire_layout_matches_contract_bytes() {
    let mut buf = Vec::new();
    let resize = ClientFrame::Resize {
        cols: 0x0102,
        rows: 0x0304,
    };
    encode_client_frame(&resize, &mut buf);
    assert_eq!(buf, vec![TAG_RESIZE, 0x02, 0x01, 0x04, 0x03]);

    buf.clear();
    encode_client_frame(&ClientFrame::Input(b"ab".to_vec()), &mut buf);
    assert_eq!(buf, vec![TAG_DATA, 2, 0, 0, 0, b'a', b'b']);

    buf.clear();
    encode_server_frame(&ServerFrame::Exit(130), &mut buf);
    assert_eq!(buf, vec![TAG_EXIT, 130, 0, 0, 0]);
}

#[test]
fn rejects_bad_headers_before_reading_a_payload() {
    use ProtocolError::{FrameTooLarge, UnknownTag};
    let mut decoder = FrameDecoder::new();
    decoder.push(&[TAG_EXIT]);
    assert_eq!(decoder.next_client_frame(), Err(UnknownTag(TAG_EXIT)));
    decoder.push(&[255; 4]);
    assert_eq!(decoder.next_server_frame(), Ok(Some(ServerFrame::Exit(-1))));

    for (wire, expected) in [
        (&[0x99][..], UnknownTag(0x99)),
        (&[TAG_RESIZE], UnknownTag(TAG_RESIZE)),
        (&[TAG_DATA, 1, 0, 16, 0], FrameTooLarge(MAX_FRAME_LEN + 1)),
    ] {
        let mut decoder = FrameDecoder::new();
        decoder.push(wire);
        assert_eq!(decoder.next_server_frame().err().as_ref(), Some(&expected));
        if wire != [TAG_RESIZE] {
            assert_eq!(decoder.next_client_frame(), Err(expected));
        }
        assert!(read_server_frame(&mut &*wire).is_err_and(|e| e.kind() == ErrorKind::InvalidData));
    }
}

#[test]
fn incomplete_frames_wait_on_streams_but_fail_at_eof() {
    let wire = [TAG_DATA, 2, 0, 0, 0, 7, 8];
    for end in 1..wire.len() {
        let (mut prefix, _) = wire.split_at(end);
        let mut decoder = FrameDecoder::new();
        decoder.push(prefix);
        assert_eq!(decoder.next_server_frame(), Ok(None));
        assert_eq!(decoder.buf, prefix);
        assert!(
            read_server_frame(&mut prefix).is_err_and(|e| e.kind() == ErrorKind::UnexpectedEof)
        );
    }
}

#[test]
fn a_maximum_payload_leaves_the_next_partial_header_intact() {
    let mut decoder = FrameDecoder::new();
    let frame = ServerFrame::Output(vec![42; MAX_FRAME_LEN]);
    let mut wire = Vec::new();
    encode_server_frame(&frame, &mut wire);
    decoder.push(&wire);
    decoder.push(&[TAG_EXIT, 1]);
    assert_eq!(decoder.next_server_frame(), Ok(Some(frame)));
    assert_eq!(decoder.buf, [TAG_EXIT, 1]);
    assert_eq!(decoder.next_server_frame(), Ok(None));
    decoder.push(&[0; 3]);
    assert_eq!(decoder.next_server_frame(), Ok(Some(ServerFrame::Exit(1))));
    assert!(decoder.buf.is_empty());
    assert!(!decoder.has_buffered_bytes());
}

#[test]
fn a_wrapped_frame_commits_only_when_complete() {
    let wire = [TAG_DATA, 3, 0, 0, 0, 7, 8, 9];
    for split in 1..wire.len() {
        let mut decoder = FrameDecoder::new();
        decoder.buf.reserve(wire.len());
        let pad = decoder.buf.capacity() - split;
        decoder.buf.resize(pad, 0);
        let (first, rest) = wire.split_at(split);
        decoder.push(first);
        decoder.buf.drain(..pad);
        assert_eq!(decoder.next_server_frame(), Ok(None));
        decoder.push(rest);
        assert!(!decoder.buf.as_slices().1.is_empty());
        assert_eq!(
            decoder.next_server_frame(),
            Ok(Some(ServerFrame::Output(vec![7, 8, 9])))
        );
        assert!(!decoder.has_buffered_bytes());
    }
}

#[test]
fn data_frames_preserve_empty_input_and_exact_chunk_boundaries() {
    for len in [
        0,
        1,
        MAX_FRAME_LEN - 1,
        MAX_FRAME_LEN,
        MAX_FRAME_LEN + 1,
        2 * MAX_FRAME_LEN,
        2 * MAX_FRAME_LEN + 1,
    ] {
        let input: Vec<_> = (0..=250u8).cycle().take(len).collect();
        let mut wire = Vec::new();
        encode_client_frame(&ClientFrame::Resize { cols: 1, rows: 2 }, &mut wire);
        super::encode_data_frame(&input, &mut wire);
        let mut decoder = FrameDecoder::new();
        decoder.push(&wire);
        assert_eq!(
            decoder.next_client_frame(),
            Ok(Some(ClientFrame::Resize { cols: 1, rows: 2 }))
        );
        let mut rest = input.as_slice();
        loop {
            let (chunk, tail) = rest.split_at(rest.len().min(MAX_FRAME_LEN));
            assert!(
                matches!(decoder.next_client_frame(), Ok(Some(ClientFrame::Input(bytes))) if bytes == chunk)
            );
            if tail.is_empty() {
                break;
            }
            rest = tail;
        }
        assert!(!decoder.has_buffered_bytes());
    }
}
