//! Audio inside messages, a text message carried as binary, a link whose
//! stream just ends after this side closed, and what a refused pass leaves
//! of its links.

use super::*;
use base64::Engine;
use base64::engine::general_purpose::STANDARD;

const HEARD: Like = Like {
    pointer: "/ready",
    values: &[],
};

/// A made-up voice wire. A `sound` holds audio at `/audio` and in each of
/// `/parts`, and a `words` is kept whole. The stream may end with no close.
const VOICE: LinkRules = LinkRules {
    before_send: |_| true,
    classify: |_, message| match message {
        Message::Json(json) => match json.get("type").and_then(Value::as_str) {
            Some("sound") => Some(Layout::Fields(&[
                ("/type", Kind::String),
                ("/audio", Kind::Media),
                ("/said", Kind::String),
                ("/parts/*/data", Kind::Media),
            ])),
            Some("words") => Some(Layout::Whole),
            _ if HEARD.is(json) => Some(Layout::Whole),
            _ => None,
        },
        Message::Close(_) | Message::End => Some(Layout::Whole),
        Message::Text(_) => None,
    },
    causes: &[],
    needs: &[],
};

fn sound(audio: &[u8]) -> String {
    json!({"type": "sound", "audio": STANDARD.encode(audio)}).to_string()
}

fn held(dir: Dir, frame: &Frame) -> std::result::Result<Option<Entry>, &'static str> {
    let sends = Mutex::default();
    let sends = (dir == Up).then_some(&sends);
    let what = capture(&VOICE, (&Mutex::default(), sends), dir, frame);
    what.map(|what| what.map(|what| Entry { dir, us: 0, what }))
        .map_err(Rule::name)
}

/// The text, the media and the mark of a text entry.
fn message(entry: &mut Entry) -> (&mut String, &mut Vec<media::Media>, &mut bool) {
    match &mut entry.what {
        What::Text {
            text,
            media,
            binary,
        } => (text, media, binary),
        _ => panic!("the entry is no text"),
    }
}

#[test]
fn a_media_field_is_held_as_its_descriptor_and_a_payload_nobody_declared_is_refused() {
    let (loud, quiet) = (vec![7_u8; 4_801], vec![0_u8; 960]);
    let parts = json!({"type": "sound", "parts": [{"data": STANDARD.encode(&loud)}, {"data": STANDARD.encode(&quiet)}]});
    let mut entry = held(Up, &text(parts.to_string()))
        .expect("kept")
        .expect("an entry");
    let (left, media, _) = message(&mut entry);
    let facts = media.iter();
    let facts = facts.map(|item| (item.at.as_str(), item.bytes, item.zero));
    let facts: Vec<_> = facts.collect();
    assert_eq!(
        facts,
        [
            ("/parts/0/data", 4_801, false),
            ("/parts/1/data", 960, true)
        ]
    );
    let left: Option<Value> = serde_json::from_str(left).ok();
    let emptied = json!({"type": "sound", "parts": [{"data": ""}, {"data": ""}]});
    assert_eq!(
        left,
        Some(emptied),
        "nothing of a payload is left in the text"
    );

    // The same bytes in a kind kept whole, or beside the declared field, are a payload.
    let payload = STANDARD.encode(&loud);
    let whole = json!({"type": "words", "said": payload}).to_string();
    assert_eq!(held(Down, &text(whole)).err(), Some("payload"));
    let beside = json!({"type": "sound", "audio": "", "extra": payload}).to_string();
    assert_eq!(held(Down, &text(beside)).err(), Some("layout"));
    let nested = json!({"ready": {"deep": [payload]}}).to_string();
    assert_eq!(held(Down, &text(nested)).err(), Some("payload"));
    // So are they in a field a layout keeps as a string, as a key, inside a
    // longer string, wrapped into lines, and in text that is not JSON.
    let wrapped: Vec<_> = payload.as_bytes().chunks(76).collect();
    let wrapped = String::from_utf8_lossy(&wrapped.join(&b"\r\n"[..])).into_owned();
    let echoed = format!("invalid audio: {payload}");
    for hidden in [
        json!({"type": "sound", "said": payload}),
        json!({"type": "words", "said": {payload.as_str(): 1}}),
        json!({"type": "words", "said": echoed}),
        json!({"type": "words", "said": format!("data:audio/pcm;base64,{payload}")}),
        json!({"type": "words", "said": wrapped}),
    ] {
        let refused = held(Down, &text(hidden.to_string())).err();
        assert_eq!(refused, Some("payload"), "{hidden}");
    }
    let plain = super::entry(&(Down, 0, &echoed));
    assert!(
        plain.check_text().is_err(),
        "a committed text is read the same way"
    );
    let short =
        json!({"type": "words", "said": format!("{} {}", "A".repeat(511), "B".repeat(511))});
    assert!(
        held(Down, &text(short.to_string())).is_ok(),
        "two shorter runs are none"
    );
    // A media field holds base64, of at most the ceiling.
    let not_audio = json!({"type": "sound", "audio": "not base64!"}).to_string();
    assert_eq!(held(Up, &text(not_audio)).err(), Some("media"));
    let huge = sound(&vec![1; media::MAX_MEDIA + 1]);
    assert_eq!(held(Up, &text(huge)).err(), Some("media too large"));
}

/// A send that holds media is held by the link's own scrubber, as replay
/// holds it: a value the peer named a secret stays in it, to refuse the recording.
#[test]
fn a_send_that_holds_media_is_held_by_the_links_own_scrubber() {
    let (session, sends) = (Mutex::default(), Mutex::default());
    let told = text(r#"{"ready":true,"password":"quiet-canary-9"}"#);
    assert!(capture(&VOICE, (&session, None), Down, &told).is_ok());
    let sent =
        json!({"type": "sound", "audio": STANDARD.encode([7_u8; 960]), "said": "quiet-canary-9"});
    let (both, sent) = ((&session, Some(&sends)), text(sent.to_string()));
    let entry = capture(&VOICE, both, Up, &sent);
    assert!(
        matches!(entry, Ok(Some(What::Text { text, media, .. })) if media.len() == 1 && text.contains("quiet-canary-9"))
    );
}

#[test]
fn a_descriptor_is_rebuilt_to_its_length_and_its_silence() {
    for bytes in [0, 1, 2, 3, 4, 959, 960, 4_800, 4_801] {
        for zero in [true, false] {
            let audio = vec![if zero { 0 } else { 9 }; bytes];
            let mut entry = held(Down, &text(sound(&audio)))
                .expect("kept")
                .expect("an entry");
            let (text, media, _) = message(&mut entry);
            let rebuilt = media::rebuild(text, media).expect("it rebuilds");
            let rebuilt: Value = serde_json::from_str(&rebuilt).expect("JSON");
            let field = rebuilt
                .get("audio")
                .and_then(Value::as_str)
                .expect("the field");
            let decoded = STANDARD.decode(field).expect("base64");
            assert_eq!(decoded.len(), bytes, "the recorded length");
            let silent = decoded.iter().all(|byte| *byte == 0);
            assert_eq!(
                silent,
                zero || bytes == 0,
                "the recorded class, {bytes} bytes"
            );
        }
    }
}

fn link(tape: &[Entry]) -> Link {
    Link {
        v: FORMAT,
        dial: Dial::Accepted {
            tape: tape.to_vec(),
        },
    }
}

#[test]
fn a_reader_refuses_media_that_does_not_fit_and_an_end_out_of_place() {
    let entry = |dir, what: &str| super::entry(&(dir, 0, what));
    let end = |dir| Entry {
        dir,
        us: 0,
        what: What::End { end: Open {} },
    };
    let heard = held(Down, &text(sound(&[5; 30])))
        .expect("kept")
        .expect("an entry");
    let whole = [
        entry(Down, "open"),
        heard.clone(),
        entry(Up, "close"),
        end(Down),
    ];
    link(&whole).check().expect("a whole tape");

    let refused = |tape: &[Entry], why: &str| {
        let checked = link(tape).check();
        assert!(
            checked
                .as_ref()
                .is_err_and(|error| error.to_string().contains(why)),
            "{checked:?} / {why}"
        );
    };
    // An end is this side's close answered by the stream's end, and nothing else.
    refused(&[entry(Down, "open"), end(Down)], "after this side's close");
    refused(
        &[entry(Down, "open"), entry(Up, "close"), end(Up)],
        "after this side's close",
    );
    let twice = [
        entry(Down, "open"),
        entry(Up, "close"),
        entry(Down, "close"),
        end(Down),
    ];
    refused(&twice, "after the peer's close");
    let then = [entry(Down, "open"), entry(Up, "close"), end(Down)];
    let said = entry(Up, &sound(&[]));
    refused(
        &[&then[..], &[said][..]].concat(),
        "after this side's close",
    );
    // The peer's close is the last thing it sent.
    let after = [entry(Down, "open"), entry(Down, "close"), heard.clone()];
    refused(&after, "after the peer's close");
    // A descriptor names an empty field of its own message.
    let mut moved = heard.clone();
    let places = message(&mut moved).1.iter_mut();
    places.for_each(|item| item.at = "/type".to_owned());
    refused(
        &[entry(Down, "open"), moved, entry(Down, "close")],
        "media descriptor",
    );
    let mut twice = heard.clone();
    let again = message(&mut twice).1.clone();
    message(&mut twice).1.extend(again);
    refused(
        &[entry(Down, "open"), twice, entry(Down, "close")],
        "two media descriptors",
    );
    let mut kept = heard.clone();
    *message(&mut kept).0 = sound(&[5; 30]);
    refused(
        &[entry(Down, "open"), kept, entry(Down, "close")],
        "media descriptor",
    );
    // A payload in a committed text, and a mark on the wrong kind of entry.
    let payload = entry(
        Down,
        &json!({"type": "words", "said": "A".repeat(512)}).to_string(),
    );
    refused(
        &[entry(Down, "open"), payload, entry(Down, "close")],
        "payload",
    );
    let mut binary = entry(Up, &sound(&[]));
    *message(&mut binary).2 = true;
    refused(
        &[entry(Down, "open"), binary, entry(Down, "close")],
        "binary",
    );
    // No bytes that are not silence is nothing a recorder writes.
    let mut empty = entry(Down, &sound(&[]));
    let (at, bytes, zero) = ("/audio".to_owned(), 0, false);
    *message(&mut empty).1 = vec![media::Media { at, bytes, zero }];
    refused(
        &[entry(Down, "open"), empty, entry(Down, "close")],
        "media descriptor",
    );
    // A document the decode refuses is no plain text, whatever its escapes hide.
    let escaped = format!(r#"{{"a":"x","a":"{}"}}"#, r"\u0041".repeat(512));
    refused(
        &[
            entry(Down, "open"),
            entry(Down, &escaped),
            entry(Down, "close"),
        ],
        "duplicate key",
    );
    // A close reason holds no payload either, as text or inside a document.
    for reason in ["A".repeat(512), json!({"why": "A".repeat(512)}).to_string()] {
        let close = entry(Down, &format!("close:1000:{reason}"));
        refused(&[entry(Down, "open"), close], "payload");
    }
    let said = entry(Down, "close:1000:{\"why\": \"done\"}");
    link(&[entry(Down, "open"), said])
        .check()
        .expect("a close reason with no payload");

    assert!(HEARD.is(&json!({"ready": {}})) && !HEARD.is(&json!({"type": "ready"})));
}

/// Dial on `links`, send `sends`, and read to the stream's end.
async fn speak(links: Links, sends: Vec<Frame>) -> (Vec<bool>, Vec<Frame>) {
    let (sent, read, _) = talk(links, sends).await;
    (sent, read)
}

#[tokio::test]
async fn the_peers_binary_text_that_is_not_json_passes_its_own_check_and_replays() {
    let plain = Frame::Binary("plain hello".into());
    let (cell, live) = Cell::recording(vec![Ok(plain.clone()), Ok(Frame::Close(None))]).await;
    let links = cell.cassette.links(super::RULES, live);
    links.drive(speak(links.clone(), vec![])).await;
    let Cell { dir, cassette, .. } = cell;
    cassette.try_finish().await.expect("its own check passes");
    let yaml = std::fs::read_to_string(dir.path().join("links.yaml")).expect("fixture");
    assert!(yaml.contains("binary: true"), "{yaml}");
    let recorded = try_parse_cassette_interactions(dir.path(), &yaml).expect("it parses");
    let cell = Cell::replaying(&recorded).await;
    let links = cell.cassette.links(super::RULES, Live::default());
    let (_, read) = links.drive(speak(links.clone(), vec![])).await;
    assert_eq!(read.first(), Some(&plain));
}

#[tokio::test]
async fn a_voice_link_records_no_audio_and_replays_its_lengths_its_binary_and_its_end() {
    let (said, heard) = (vec![3_u8; 4_800], vec![4_u8; 9_600]);
    let peer = vec![
        Ok(Frame::Binary(json!({"ready": {}}).to_string().into())),
        Ok(Frame::Binary(sound(&heard).into())),
        Ok(text(sound(&[0; 480]))),
    ];
    let sends = |audio: &[u8]| vec![text(sound(audio)), Frame::Close(None)];
    let (cell, live) = Cell::recording(peer).await;
    let links = cell.cassette.links(VOICE, live);
    let (sent, read) = links.drive(speak(links.clone(), sends(&said))).await;
    assert_eq!((sent, read.len()), (vec![true; 2], 3));
    let Cell { dir, cassette, .. } = cell;
    cassette
        .try_finish()
        .await
        .expect("a stream's end after this side's close is a whole tape");

    let yaml = std::fs::read_to_string(dir.path().join("links.yaml")).expect("fixture");
    for audio in [&said, &heard] {
        assert!(!yaml.contains(&STANDARD.encode(audio)), "{yaml}");
    }
    assert!(
        yaml.contains("binary: true") && yaml.contains("end: {}"),
        "{yaml}"
    );
    let recorded = try_parse_cassette_interactions(dir.path(), &yaml).expect("it parses");

    // The same session replays: what it reads has the recorded lengths, kinds and silence.
    let cell = Cell::replaying(&recorded).await;
    let links = cell.cassette.links(VOICE, Live::default());
    let (sent, read) = links.drive(speak(links.clone(), sends(&said))).await;
    assert_eq!(sent, vec![true; 2]);
    let audio = |frame: &Frame| {
        let (Frame::Text(text), binary) = (
            match frame {
                Frame::Binary(bytes) => Frame::Text(String::from_utf8_lossy(bytes).into_owned()),
                other => other.clone(),
            },
            matches!(frame, Frame::Binary(_)),
        ) else {
            return None;
        };
        let message: Value = serde_json::from_str(&text).ok()?;
        let decoded = STANDARD.decode(message.get("audio")?.as_str()?).ok()?;
        Some((binary, decoded.len(), decoded.iter().all(|byte| *byte == 0)))
    };
    let read: Vec<_> = read.iter().map(audio).collect();
    assert_eq!(
        read,
        [None, Some((true, 9_600, false)), Some((false, 480, true))]
    );
    cell.cassette
        .try_finish()
        .await
        .expect("every entry was played");

    // Rules that keep no `end` do not replay a tape that ends with one, and record none.
    let cell = Cell::replaying(&recorded).await;
    let links = cell.cassette.links(super::RULES, Live::default());
    let dialled = links.drive(async { dial(&links).await.is_ok() }).await;
    assert!(!dialled, "the dial fails");
    let missed = cell.cassette.try_finish().await;
    assert!(missed.is_err(), "and is the session's miss");
    let (cell, live) = Cell::recording(vec![]).await;
    let links = cell.cassette.links(super::RULES, live);
    let sends = vec![text(ask(1)), Frame::Close(None)];
    links.drive(speak(links.clone(), sends)).await;
    let Cell { dir, cassette, .. } = cell;
    assert!(cassette.try_finish().await.is_err());
    let kept = written(dir.path());
    assert!(kept.contains("down end refused by classify"), "{kept}");

    // A send is compared by its length and its silence, never by its samples:
    // other sound of the same length is the recorded send.
    for (audio, same) in [
        (vec![8_u8; 4_800], true),
        (vec![8; 4_798], false),
        (vec![0; 4_800], false),
    ] {
        let cell = Cell::replaying(&recorded).await;
        let links = cell.cassette.links(VOICE, Live::default());
        let said = async {
            let mut socket = dial(&links).await.expect("the dial is accepted");
            socket.sink.send(text(sound(&audio))).await.is_ok()
        };
        assert_eq!(links.drive(said).await, same, "{} bytes", audio.len());
        let fault = cell.cassette.try_finish().await;
        let differs = matches!(&fault, Err(CassetteError::Link { fault: LinkFault::Mismatch { pointer, .. }, .. }) if pointer == "/media");
        assert_eq!(differs, !same, "{fault:?}");
    }
}

#[tokio::test]
async fn a_send_with_its_media_fields_in_another_order_is_the_recorded_send() {
    let (first, parts) = (
        STANDARD.encode([1; 30]),
        json!([{"data": STANDARD.encode([2; 60])}]),
    );
    let recorded = json!({"type": "sound", "audio": first, "parts": parts});
    let replayed = json!({"parts": parts, "audio": first, "type": "sound"});
    let sends = |message: &Value| vec![text(message.to_string()), Frame::Close(None)];
    let (cell, live) = Cell::recording(vec![]).await;
    let links = cell.cassette.links(VOICE, live);
    links.drive(speak(links.clone(), sends(&recorded))).await;
    let Cell { dir, cassette, .. } = cell;
    cassette.try_finish().await.expect("a whole tape");
    let yaml = std::fs::read_to_string(dir.path().join("links.yaml")).expect("fixture");
    let tape = try_parse_cassette_interactions(dir.path(), &yaml).expect("it parses");
    let cell = Cell::replaying(&tape).await;
    let links = cell.cassette.links(VOICE, Live::default());
    let (sent, _) = links.drive(speak(links.clone(), sends(&replayed))).await;
    assert_eq!(sent, [true; 2]);
    cell.cassette
        .try_finish()
        .await
        .expect("every entry was played");
}

#[tokio::test]
async fn once_a_link_is_refused_the_attempt_holds_no_payload_of_any_link() {
    let whole = vec![
        Ok(text(
            json!({"type": "words", "said": "first-link-marker"}).to_string(),
        )),
        Ok(Frame::Close(None)),
    ];
    let (cell, live) = Cell::recording(whole).await;
    let links = cell.cassette.links(VOICE, live.clone());
    let body = async {
        let first = speak(links.clone(), vec![Frame::Close(None)]).await;
        // The second link's peer says something no layout keeps.
        *lock(&live.frames) = vec![
            Ok(text(
                json!({"type": "unheard-of", "said": "second-link-marker"}).to_string(),
            )),
            Ok(Frame::Close(None)),
        ];
        (first, speak(links.clone(), vec![Frame::Close(None)]).await)
    };
    links.drive(body).await;
    let Cell { dir, cassette, .. } = cell;
    let refused = cassette.try_finish().await;
    assert!(
        matches!(refused, Err(CassetteError::RecordingRefused { .. })),
        "{refused:?}"
    );
    let kept = written(dir.path());
    assert!(!kept.contains("marker"), "{kept}");
    assert!(
        kept.contains("exchange 1 entry 2: down text\n")
            && kept.contains("exchange 2 entry 2: down text refused by classify"),
        "{kept}"
    );
}

#[tokio::test]
async fn a_stream_read_again_after_it_ended_holds_one_end() {
    let (cell, live) = Cell::recording(vec![]).await;
    let links = cell.cassette.links(VOICE, live);
    let ended = links.drive(async {
        let mut socket = dial(&links).await.expect("the dial is accepted");
        let closed = socket.sink.send(Frame::Close(None)).await.is_ok();
        let read = (socket.stream.next().await, socket.stream.next().await);
        closed && matches!(read, (None, None))
    });
    assert!(ended.await);
    let kept = cell.cassette.try_finish().await;
    kept.expect("one `end` is a whole tape");
}

#[test]
fn a_rebuild_that_leaves_a_field_off_its_descriptors_length_is_refused() {
    let at = |bytes| Media {
        at: "/audio".to_owned(),
        bytes,
        zero: false,
    };
    let text = r#"{"type":"sound","audio":""}"#;
    assert!(media::rebuild(text, &[at(960)]).is_ok());
    // Two descriptors of one place: the field cannot be both lengths.
    let why = media::rebuild(text, &[at(960), at(961)]).expect_err("a length is off");
    assert!(
        why.to_string().contains("`/audio`") && !why.to_string().contains("AQEB"),
        "{why}"
    );
}
