use std::io::Cursor;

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

    let mut cursor = Cursor::new(&wire);
    let mut blocking_decoded = Vec::new();
    while let Ok(Some(frame)) = read_server_frame(&mut cursor) {
        blocking_decoded.push(frame);
    }
    assert_eq!(blocking_decoded, frames);

    let mut decoder = FrameDecoder::new();
    let mut stream_decoded = Vec::new();
    for chunk in wire.chunks(3) {
        decoder.push(chunk);
        while let Ok(Some(frame)) = decoder.next_server_frame() {
            stream_decoded.push(frame);
        }
    }
    assert_eq!(stream_decoded, frames);
}

#[test]
fn wire_layout_matches_contract_bytes() {
    let mut buf = Vec::new();
    encode_client_frame(
        &ClientFrame::Resize {
            cols: 0x0102,
            rows: 0x0304,
        },
        &mut buf,
    );
    assert_eq!(buf, vec![TAG_RESIZE, 0x02, 0x01, 0x04, 0x03]);

    buf.clear();
    encode_client_frame(&ClientFrame::Input(b"ab".to_vec()), &mut buf);
    assert_eq!(buf, vec![TAG_DATA, 2, 0, 0, 0, b'a', b'b']);

    buf.clear();
    encode_server_frame(&ServerFrame::Exit(130), &mut buf);
    assert_eq!(buf, vec![TAG_EXIT, 130, 0, 0, 0]);
}

#[test]
fn rejects_unknown_tags_and_oversized_frames() {
    let mut decoder = FrameDecoder::new();
    decoder.push(&[0x99]);
    assert_eq!(
        decoder.next_client_frame(),
        Err(ProtocolError::UnknownTag(0x99))
    );

    let mut big = FrameDecoder::new();
    let over = u32::try_from(MAX_FRAME_LEN + 1).unwrap_or(u32::MAX);
    big.push(&[TAG_DATA]);
    big.push(&over.to_le_bytes());
    assert_eq!(
        big.next_client_frame(),
        Err(ProtocolError::FrameTooLarge(MAX_FRAME_LEN + 1))
    );
}
