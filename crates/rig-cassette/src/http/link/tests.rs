//! Every replay rule and every refusal of the recorder, on tapes built by
//! hand and a scripted backend: no upstream, and no socket but the
//! cassette's own loopback listener.

use super::*;
use crate::http::{
    CassetteMode, CassetteRequest, CassetteSpec, FileStep, ProviderCassette, RecordVia,
    cassette_safety_failures, serialize_cassette_interactions, try_parse_cassette_interactions,
};
use futures::{SinkExt, StreamExt};
use rig_core::session::Clock;
use serde_json::json;

use Dir::{Down, Up};

mod voice;

const ASK: Like = Like {
    pointer: "/type",
    values: &["ask"],
};
const DONE: Like = Like {
    pointer: "/type",
    values: &["done", "failed"],
};

/// A made-up wire. An `ask` causes what follows it and needs the last `done`
/// or `failed`. A `note`, a `told` and the text `plain` gate nothing. A
/// `strict` keeps listed fields only, and a close of code 1001 no reason.
const RULES: LinkRules = LinkRules {
    before_send: |message| match message {
        Message::Json(ask) if ASK.is(ask) => ask.get("keep") == Some(&Value::Bool(false)),
        Message::Close(Some((4000, _))) => false,
        _ => true,
    },
    classify: |dir, message| match message {
        Message::Json(json) => match json.get("type").and_then(Value::as_str) {
            Some("ask" | "note" | "told" | "done") => Some(Layout::Whole),
            Some("strict") => Some(Layout::Fields(&[
                ("/type", Kind::String),
                ("/list/*/n", Kind::Number),
            ])),
            _ => None,
        },
        Message::Text(text) if text.starts_with("plain") => Some(Layout::Whole),
        Message::Text(_) => None,
        Message::Close(Some((_, reason))) if reason.contains("refuse") => None,
        Message::Close(Some((1001, _))) => Some(Layout::Fields(&[])),
        Message::Close(_) if dir == Up => Some(Layout::Whole),
        Message::Close(_) => Some(Layout::Fields(&[])),
        Message::End => None,
    },
    causes: &[ASK],
    needs: &[(ASK, DONE)],
};

fn ask(n: u32) -> String {
    json!({"type": "ask", "n": n, "keep": false}).to_string()
}

fn message(kind: &str) -> String {
    json!({"type": kind}).to_string()
}

/// A tape entry: `open`, `close`, `close:<code>:<reason>`, or a text message.
fn entry((dir, us, what): &(Dir, u64, &str)) -> Entry {
    let what = match what.splitn(3, ':').collect::<Vec<_>>().as_slice() {
        ["open"] => What::Open { open: Open {} },
        ["close"] => What::Close {
            close: Closed::Bare {},
        },
        ["close", code, reason] => {
            let (code, reason) = (code.parse().expect("a code"), (*reason).to_owned());
            let close = Closed::Status { code, reason };
            What::Close { close }
        }
        _ => What::Text {
            text: (*what).to_owned(),
            media: Vec::new(),
            binary: false,
        },
    };
    let (dir, us) = (*dir, *us);
    Entry { dir, us, what }
}

/// The tape of an accepted link.
fn entries(link: &Link) -> &[Entry] {
    match &link.dial {
        Dial::Accepted { tape } => tape,
        Dial::Rejected { .. } => &[],
    }
}

/// The text an entry holds: a message, or a close's reason.
fn said(entry: &Entry) -> Option<String> {
    match &entry.what {
        What::Text { text, .. }
        | What::Close {
            close: Closed::Status { reason: text, .. },
        } => Some(text.clone()),
        _ => None,
    }
}

fn dialled(link: Option<Link>, status: u16, body: Option<&str>) -> CassetteInteraction {
    let when = CassetteRequest {
        path: "/v1/socket".into(),
        method: "GET".into(),
        query_param: Vec::new(),
        header: Vec::new(),
        body: None,
        body_encoding: Default::default(),
        withheld: None,
    };
    let then = CassetteResponse {
        link,
        ..recorded_response(
            status,
            [("x-request-id", "req_1")],
            body.unwrap_or_default().as_bytes(),
        )
    };
    CassetteInteraction { when, then }
}

/// One cassette session in a scratch directory.
struct Cell {
    dir: assert_fs::TempDir,
    cassette: ProviderCassette,
    links: Links,
}

impl Cell {
    async fn start(
        dir: assert_fs::TempDir,
        mode: CassetteMode,
        live: Live,
    ) -> std::result::Result<Self, CassetteError> {
        Self::start_as(dir, mode, live, CassetteSpec::new("links")).await
    }

    async fn start_as(
        dir: assert_fs::TempDir,
        mode: CassetteMode,
        live: Live,
        spec: CassetteSpec,
    ) -> std::result::Result<Self, CassetteError> {
        let (fixture, attempts) = (dir.path().join("links.yaml"), dir.path().join("attempts"));
        let upstream = "https://upstream.invalid/v1";
        let mut cassette = ProviderCassette::try_start_with_attempts(
            RecordVia::Direct,
            "example",
            spec,
            upstream,
            mode,
            fixture,
            attempts,
        )
        .await?;
        cassette.set_replays_links(true);
        let links = cassette.links(RULES, live);
        Ok(Self {
            dir,
            cassette,
            links,
        })
    }

    /// Replay a fixture of these interactions.
    async fn replaying(interactions: &[CassetteInteraction]) -> Self {
        Self::replaying_as(interactions, CassetteSpec::new("links")).await
    }

    async fn replaying_as(interactions: &[CassetteInteraction], spec: CassetteSpec) -> Self {
        let dir = assert_fs::TempDir::new().expect("scratch directory");
        let yaml = serialize_cassette_interactions(interactions);
        std::fs::write(dir.path().join("links.yaml"), yaml).expect("write fixture");
        Self::start_as(dir, CassetteMode::Replay, Live::default(), spec)
            .await
            .expect("replay starts")
    }

    /// Replay one accepted dial with this tape.
    async fn tape(entries: &[(Dir, u64, &str)]) -> Self {
        let tape = entries.iter().map(entry).collect();
        let link = Link {
            v: FORMAT,
            dial: Dial::Accepted { tape },
        };
        Self::replaying(&[dialled(Some(link), 101, None)]).await
    }

    /// Record against a peer that sends `frames` and then ends its stream.
    async fn recording(frames: Vec<Result<Frame, Error>>) -> (Self, Live) {
        let dir = assert_fs::TempDir::new().expect("scratch directory");
        let live = Live {
            frames: Arc::new(Mutex::new(frames)),
            ..Live::default()
        };
        let cell = Self::start(dir, CassetteMode::Record, live.clone()).await;
        (cell.expect("recording starts"), live)
    }
}

/// Every file under `root`, as text.
fn written(root: &std::path::Path) -> String {
    let mut text = String::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir).expect("directory").flatten() {
            match entry.path() {
                path if path.is_dir() => dirs.push(path),
                path => text.push_str(&std::fs::read_to_string(path).expect("text")),
            }
        }
    }
    text
}

/// A scripted backend: what the peer sends, what reached it, and whether it
/// rejects the dial, never answers it, or fails every write.
#[derive(Clone, Default)]
struct Live {
    frames: Arc<Mutex<Vec<Result<Frame, Error>>>>,
    forwarded: Arc<Mutex<Vec<Frame>>>,
    dialled: Arc<Mutex<Vec<String>>>,
    rejects: bool,
    /// How long it holds a rejection back.
    slow: Duration,
    hangs: bool,
    broken: bool,
    /// A header of the reply.
    cookie: Option<http::HeaderValue>,
    /// The body of a rejection, when it is not `no`.
    said: Option<String>,
    /// The media type of the reply, when it has one.
    media: Option<&'static str>,
}

impl WebSocketClientExt for Live {
    async fn connect(
        &self,
        request: Request<NoBody>,
        _options: ConnectOptions,
    ) -> Result<WebSocket, Error> {
        lock(&self.dialled).push(request.uri().to_string());
        let mut headers = http::HeaderMap::new();
        headers.insert("x-request-id", http::HeaderValue::from_static("req_live"));
        headers.insert(
            "sec-websocket-accept",
            http::HeaderValue::from_static("accepted"),
        );
        headers.extend(
            self.cookie
                .clone()
                .map(|cookie| (http::header::SET_COOKIE, cookie)),
        );
        let media = self.media.map(http::HeaderValue::from_static);
        headers.extend(media.map(|media| (http::header::CONTENT_TYPE, media)));
        if self.hangs {
            return std::future::pending().await;
        }
        if self.rejects {
            tokio::time::sleep(self.slow).await;
            let refused = http::StatusCode::UNAUTHORIZED;
            let said = self.said.clone().unwrap_or_else(|| "no".to_owned());
            headers.insert(http::header::CONTENT_LENGTH, said.len().into());
            return Err(Error::non_success_with_details(refused, headers, said));
        }
        let forwarded = self.forwarded.clone();
        let sink = futures::sink::unfold(forwarded, |forwarded, frame| async move {
            lock(&forwarded).push(frame);
            Ok(forwarded)
        });
        // A sender whose receiver is gone fails its readiness and its hand-over.
        let (gone, _) = futures::channel::mpsc::channel(0);
        let gone = gone.sink_map_err(|error| Error::transient(std::io::Error::other(error)));
        let sink: Pin<Box<dyn Sink<Frame, Error = Error> + Send>> = match self.broken {
            true => Box::pin(gone),
            false => Box::pin(sink),
        };
        let frames = std::mem::take(&mut *lock(&self.frames));
        let (status, stream) = (
            http::StatusCode::SWITCHING_PROTOCOLS,
            futures::stream::iter(frames),
        );
        Ok(WebSocket {
            status,
            headers,
            sink,
            stream: Box::pin(stream),
        })
    }
}

const CANARY: &str = "canary-of-no-known-key-shape-0123456789";

async fn dial(links: &Links) -> Result<WebSocket, Error> {
    dial_within(links, None).await
}

async fn dial_within(links: &Links, timeout: Option<Duration>) -> Result<WebSocket, Error> {
    let request = Request::get("ws://replay.invalid/v1/socket")
        .header("authorization", format!("Bearer {CANARY}"));
    links
        .connect(
            request.body(NoBody).expect("request"),
            ConnectOptions::new().with_timeout(timeout),
        )
        .await
}

fn text(text: impl Into<String>) -> Frame {
    Frame::Text(text.into())
}

/// Dial, send each of `sends` in turn, then read to the stream's end or its
/// first error. Returns how each send went, what was read, and the clock at each read.
async fn talk(links: Links, sends: Vec<Frame>) -> (Vec<bool>, Vec<Frame>, Vec<u64>) {
    let clock = links.clone();
    let mut socket = dial(&links).await.expect("the dial is accepted");
    let mut sent = Vec::new();
    for frame in sends {
        sent.push(socket.sink.send(frame).await.is_ok());
    }
    let (mut read, mut times) = (Vec::new(), Vec::new());
    while let Some(Ok(frame)) = socket.stream.next().await {
        read.push(frame);
        times.push(u64::try_from(clock.now().as_micros()).expect("microseconds"));
    }
    (sent, read, times)
}

const WHOLE: &[(Dir, u64, &str)] = &[
    (Down, 800, "open"),
    (Up, 900, r#"{"type":"ask","n":1,"keep":false}"#),
    (Down, 1_500, r#"{"type":"told"}"#),
    (Down, 2_500, r#"{"type":"done"}"#),
    (Up, 2_600, "close"),
    (Down, 3_000, "close:1000:bye"),
];

#[tokio::test]
async fn a_tape_replays_its_events_in_order_at_their_recorded_times_and_finishes_whole() {
    let cell = Cell::tape(WHOLE).await;
    let links = cell.links.clone();
    let reordered = text(r#"{"keep": false, "n": 1, "type": "ask"}"#);
    // The close goes out before any event is read: only its place among the sends is checked.
    let (sent, read, times) = cell
        .links
        .drive(talk(links, vec![reordered, Frame::Close(None)]))
        .await;
    assert_eq!(sent, [true, true]);
    let closed = Frame::Close(Some(CloseFrame {
        code: 1000,
        reason: "bye".to_owned(),
    }));
    assert_eq!(read, [text(message("told")), text(message("done")), closed]);
    assert_eq!(times, [1_500, 2_500, 3_000], "virtual time is the tape's");
    assert!(cell.cassette.try_finish().await.is_ok());
}

/// How a session went that reads `reads` events before each of `sends`,
/// stops at the first send that fails and otherwise reads to the end or the
/// first error: how each send went, and what the replay failed with.
async fn fault(
    tape: &[(Dir, u64, &str)],
    sends: Vec<(usize, Frame)>,
) -> (Vec<bool>, CassetteError) {
    let cell = Cell::tape(tape).await;
    let links = cell.links.clone();
    let sent = cell.links.try_drive(async move {
        let mut socket = dial(&links).await.expect("the dial is accepted");
        let mut sent = Vec::new();
        for (reads, frame) in sends {
            for _ in 0..reads {
                assert!(socket.stream.next().await.is_some_and(|read| read.is_ok()));
            }
            sent.push(socket.sink.send(frame).await.is_ok());
            if sent.last() == Some(&false) {
                return sent;
            }
        }
        while let Some(Ok(_)) = socket.stream.next().await {}
        sent
    });
    let sent = sent.await;
    let finished = cell.cassette.try_finish().await;
    match (sent, finished) {
        (Err(stalled), Err(_)) => (Vec::new(), stalled),
        (Ok(sent), Err(fault)) => (sent, fault),
        (sent, Ok(())) => panic!("replay passed: {sent:?}"),
    }
}

#[tokio::test]
async fn a_send_that_differs_from_its_entry_is_a_mismatch_naming_the_pointer() {
    // The pointer's steps are the recording's keys, and the report holds no value
    // and no key of what was sent: nothing vouches for either.
    let extra = format!(r#""{CANARY}-key":"Bearer {CANARY}""#);
    for (changed, differs) in [
        (
            format!(r#"{{"type":"ask","n":"{CANARY}","keep":false,{extra}}}"#),
            "/n",
        ),
        (
            format!(r#"{{"type":"ask","n":1,"keep":false,{extra}}}"#),
            "",
        ),
        // serde_json's private marker key is not read as the JSON its string holds.
        (
            r#"{"$serde_json::private::RawValue":"{\"type\":\"ask\",\"n\":1,\"keep\":false}"}"#
                .to_owned(),
            "",
        ),
    ] {
        let (sent, fault) = fault(WHOLE, vec![(0, text(changed))]).await;
        assert_eq!(sent, [false]);
        assert!(!fault.to_string().contains(CANARY), "{fault}");
        let CassetteError::Link {
            fault: LinkFault::Mismatch { at, pointer, .. },
            ..
        } = fault
        else {
            panic!("{fault}")
        };
        assert_eq!((at.entry, at.dir, at.kind), (1, "up", "text"));
        assert_eq!(pointer, differs);
    }

    // A duplicate key is never compared, whichever value a lenient parser would read.
    let twice = text(r#"{"type":"ask","n":1,"keep":true,"keep":false}"#);
    let (_, fault) = super::tests::fault(WHOLE, vec![(0, twice)]).await;
    assert!(
        matches!(
            fault,
            CassetteError::Link {
                fault: LinkFault::Mismatch { .. },
                ..
            }
        ),
        "{fault}"
    );

    let status = Frame::Close(Some(CloseFrame {
        code: 1000,
        reason: CANARY.to_owned(),
    }));
    let (sent, fault) = super::tests::fault(WHOLE, vec![(0, text(ask(1))), (2, status)]).await;
    assert_eq!(sent, [true, false]);
    assert!(
        matches!(&fault, CassetteError::Link { fault: LinkFault::Mismatch { at, .. }, .. } if at.entry == 4)
            && !fault.to_string().contains(CANARY),
        "{fault}"
    );

    // A close is compared as it was recorded: where the layout keeps no reason, any reason matches.
    let tape = [
        (Down, 0, "open"),
        (Up, 10, "plain"),
        (Up, 20, "close:1001:"),
        (Down, 30, "close"),
    ];
    let away = Frame::Close(Some(CloseFrame {
        code: 1001,
        reason: "going".to_owned(),
    }));
    let cell = Cell::tape(&tape).await;
    let links = cell.links.clone();
    let (sent, ..) = cell
        .links
        .drive(talk(links, vec![text("plain"), away]))
        .await;
    assert_eq!(sent, [true, true]);
    assert!(cell.cassette.try_finish().await.is_ok());
    // Text that is no document is its entry's only as the same text.
    let (sent, fault) = super::tests::fault(&tape, vec![(0, text("plain other"))]).await;
    assert!(
        sent == [false]
            && matches!(&fault, CassetteError::Link { fault: LinkFault::Mismatch { at, .. }, .. } if at.entry == 1),
        "{fault}"
    );
    // Text under serde_json's private marker key is not the JSON its string holds, in a string
    // value or in plain text: it matches no entry that spells that JSON. A reason is refused.
    let reason = r#"{"$serde_json::private::RawValue":"{\"a\":1}"}"#.to_owned();
    let marked = Frame::Close(Some(CloseFrame { code: 1000, reason }));
    let inner = r#"{\"$serde_json::private::RawValue\":\"{\\\"created\\\":999}\"}"#;
    for (taped, sent) in [
        (r#"close:1000:{"a":1}"#.to_owned(), marked.clone()),
        (
            r#"{"type":"ask","arg":"{\"created\":0}","keep":false}"#.to_owned(),
            text(format!(r#"{{"type":"ask","arg":"{inner}","keep":false}}"#)),
        ),
        (
            r#"note "{\"created\":0}""#.to_owned(),
            text(format!(r#"note "{inner}""#)),
        ),
    ] {
        let tape = [(Down, 0, "open"), (Up, 10, &*taped), (Down, 20, "close")];
        let (sent, fault) = super::tests::fault(&tape, vec![(0, sent)]).await;
        assert_eq!(sent, [false]);
        assert!(
            matches!(&fault, CassetteError::Link { fault: LinkFault::Mismatch { at, .. }, .. } if at.entry == 1),
            "{fault}"
        );
    }
    let (cell, _) = Cell::recording(peer()).await;
    let talked = talk(cell.links.clone(), vec![marked]);
    assert_eq!(cell.links.drive(talked).await.0, [false]);
    assert!(cell.cassette.try_finish().await.is_err());
    let written = written(cell.dir.path());
    assert!(
        written.contains("up close refused by json limit"),
        "{written}"
    );
    // Plain text is not the JSON string that spells it.
    let (sent, fault) = super::tests::fault(&tape, vec![(0, text(r#""plain""#))]).await;
    assert_eq!(sent, [false]);
    assert!(
        matches!(
            fault,
            CassetteError::Link {
                fault: LinkFault::Mismatch { .. },
                ..
            }
        ),
        "{fault}"
    );
}

/// A send the gate refuses is held by no tape, so it matches no entry: not
/// one that spells what the send is scrubbed to either.
#[tokio::test]
async fn a_send_the_gate_refuses_matches_no_entry() {
    let refused = r#"{"type":"note","said":"Bearer marker"}"#;
    let spelt = scrubbed(&mut Scrubber::default(), refused, decode_json(refused).ok());
    let tape = [(Down, 0, "open"), (Up, 10, &*spelt), (Down, 20, "close")];
    let (sent, fault) = fault(&tape, vec![(0, text(refused))]).await;
    assert_eq!(sent, [false]);
    assert!(
        matches!(&fault, CassetteError::Link { fault: LinkFault::Mismatch { at, pointer, .. }, .. }
            if at.entry == 1 && pointer.is_empty())
            && !fault.to_string().contains("marker"),
        "{fault}"
    );
}

#[tokio::test]
async fn a_send_the_tape_does_not_hold_next_is_unexpected() {
    // A close where a message is recorded, a message where the close is, and one more send.
    let cases = [
        (vec![(0, Frame::Close(None))], Some(1)),
        (vec![(0, text(ask(1))), (2, text(ask(2)))], Some(4)),
        (
            vec![
                (0, text(ask(1))),
                (2, Frame::Close(None)),
                (0, Frame::Close(None)),
            ],
            None,
        ),
        // A tape holds text and closes: no other kind of frame is ever its next send.
        (vec![(0, Frame::Binary("b".into()))], Some(1)),
        (vec![(0, Frame::Ping("p".into()))], Some(1)),
    ];
    for (sends, entry) in cases {
        let (sent, fault) = fault(WHOLE, sends).await;
        assert_eq!(sent.last(), Some(&false), "{fault}");
        let CassetteError::Link {
            fault: LinkFault::Unexpected { next, .. },
            ..
        } = fault
        else {
            panic!("{fault}")
        };
        assert_eq!(next.map(|next| next.entry), entry);
    }
}

#[tokio::test]
async fn an_event_is_delivered_only_after_the_sends_that_cause_it() {
    // The session reads before it asks: nothing can run, and the driver says which entry waits.
    let (_, fault) = fault(WHOLE, vec![(1, text(ask(1)))]).await;
    let CassetteError::Link {
        fault: LinkFault::Stalled(Some((waits, by))),
        ..
    } = &fault
    else {
        panic!("{fault}")
    };
    assert_eq!((waits.entry, waits.kind, by.entry), (2, "text", 1));
    assert!(fault.to_string().contains("entry 1"), "{fault}");

    // A send the rules do not mark gates nothing, and is still compared and required.
    let note = message("note");
    let tape = [
        (Down, 0, "open"),
        (Up, 10, note.as_str()),
        (Down, 20, r#"{"type":"told"}"#),
        (Up, 30, "close"),
        (Down, 40, "close"),
    ];
    let cell = Cell::tape(&tape).await;
    let (links, late) = (cell.links.clone(), text(note.clone()));
    let read = cell.links.drive(async move {
        let mut socket = dial(&links).await.expect("the dial is accepted");
        let told = socket.stream.next().await;
        assert!(socket.sink.send(late).await.is_ok());
        assert!(socket.sink.send(Frame::Close(None)).await.is_ok());
        (told, socket.stream.next().await)
    });
    assert!(matches!(
        read.await,
        (Some(Ok(Frame::Text(_))), Some(Ok(Frame::Close(None))))
    ));
    assert!(cell.cassette.try_finish().await.is_ok());

    let (_, fault) = super::tests::fault(&tape, vec![(1, Frame::Close(None))]).await;
    assert!(
        matches!(
            fault,
            CassetteError::Link {
                fault: LinkFault::Unexpected { .. },
                ..
            }
        ),
        "{fault}"
    );
}

const TWO: &[(Dir, u64, &str)] = &[
    (Down, 0, "open"),
    (Up, 100, r#"{"type":"ask","n":1,"keep":false}"#),
    (Down, 200, r#"{"type":"told"}"#),
    (Down, 900, r#"{"type":"done"}"#),
    (Up, 1_000, r#"{"type":"ask","n":2,"keep":false}"#),
    (Down, 1_100, r#"{"type":"failed"}"#),
    (Up, 1_200, "close"),
    (Down, 1_300, "close"),
];

#[tokio::test]
async fn a_send_made_before_the_event_it_needs_was_read_is_early() {
    // The second ask goes out on `told`, one event before the first turn's end.
    let (sent, fault) = fault(TWO, vec![(0, text(ask(1))), (1, text(ask(2)))]).await;
    assert_eq!(sent, [true, false]);
    let CassetteError::Link {
        fault: LinkFault::Early {
            at, needs, gap_us, ..
        },
        ..
    } = fault
    else {
        panic!("{fault}")
    };
    assert_eq!((at.entry, needs.entry, gap_us), (4, 3, 100));

    // With the event read, the same sends pass, and the first ask needed nothing.
    let cell = Cell::tape(TWO).await;
    let links = cell.links.clone();
    let asked = cell.links.drive(async move {
        let mut socket = dial(&links).await.expect("the dial is accepted");
        assert!(socket.sink.send(text(ask(1))).await.is_ok());
        assert!(socket.stream.next().await.is_some() && socket.stream.next().await.is_some());
        let second = socket.sink.send(text(ask(2))).await.is_ok();
        assert!(socket.sink.send(Frame::Close(None)).await.is_ok());
        (second, socket.stream.count().await)
    });
    assert_eq!(asked.await, (true, 2));
    assert!(cell.cassette.try_finish().await.is_ok());

    // A third ask needs the end of the turn before it, not of the first: the nearest earlier.
    let (third, done) = (ask(3), message("done"));
    let mut three = TWO[..6].to_vec();
    three.extend([(Up, 1_150, third.as_str()), (Down, 1_180, done.as_str())]);
    three.extend_from_slice(&TWO[6..]);
    let sends = vec![(0, text(ask(1))), (2, text(ask(2))), (0, text(ask(3)))];
    let (sent, fault) = super::tests::fault(&three, sends).await;
    assert_eq!(sent, [true, true, false]);
    assert!(
        matches!(&fault, CassetteError::Link { fault: LinkFault::Early { needs, .. }, .. } if needs.entry == 5),
        "{fault}"
    );
}

#[tokio::test]
async fn finish_fails_while_an_entry_is_unplayed() {
    // The session never closes, so the tape's two closes are left.
    let (sent, fault) = fault(WHOLE, vec![(0, text(ask(1)))]).await;
    assert_eq!(
        sent,
        Vec::<bool>::new(),
        "the driver stalls on the close that was not sent"
    );
    assert!(
        matches!(&fault, CassetteError::Link { fault: LinkFault::Stalled(Some((waits, _))), .. } if waits.entry == 5),
        "{fault}"
    );

    let cell = Cell::tape(WHOLE).await;
    let links = cell.links.clone();
    let sent = cell.links.drive(async move {
        let mut socket = dial(&links).await.expect("the dial is accepted");
        socket.sink.send(text(ask(1))).await.is_ok()
    });
    assert!(sent.await);
    let CassetteError::Link {
        fault: LinkFault::Unplayed(unplayed),
        ..
    } = cell
        .cassette
        .try_finish()
        .await
        .expect_err("entries are left")
    else {
        panic!("another failure")
    };
    let left: Vec<_> = unplayed
        .iter()
        .map(|entry| (entry.entry, entry.dir, entry.kind))
        .collect();
    assert_eq!(
        left,
        [
            (2, "down", "text"),
            (3, "down", "text"),
            (4, "up", "close"),
            (5, "down", "close")
        ]
    );
}

#[tokio::test]
async fn the_driver_makes_one_thing_happen_at_a_time_in_virtual_time() {
    let cell = Cell::tape(WHOLE).await;
    let (links, clock) = (cell.links.clone(), cell.links.clone());
    let micros = |clock: &Links| u64::try_from(clock.now().as_micros()).expect("microseconds");
    let started = Instant::now();
    let order = cell.links.drive(async move {
        let mut order = Vec::new();
        let mut socket = dial(&links).await.expect("the dial is accepted");
        order.push(("opened", micros(&clock)));
        assert!(socket.sink.send(text(ask(1))).await.is_ok());
        // A timer before the next entry fires first, and a dropped one never does.
        drop(clock.wait_until(Duration::from_micros(1_000)));
        clock.wait_until(Duration::from_micros(1_200)).await;
        order.push(("timer", micros(&clock)));
        // At one instant an entry comes before a timer, and two timers in the order they were made.
        let (first, second) = (
            clock.wait_until(Duration::from_micros(1_500)),
            clock.wait_until(Duration::from_micros(1_500)),
        );
        let told = socket.stream.next();
        let raced = futures::future::select(Box::pin(first), told).await;
        let futures::future::Either::Right((_, first)) = raced else {
            panic!("a timer fired before the entry at its instant")
        };
        order.push(("entry", micros(&clock)));
        // The later timer is polled first, and the earlier one still fires first.
        let raced = futures::future::select(Box::pin(second), first).await;
        let fired = matches!(raced, futures::future::Either::Right(_));
        order.push((if fired { "first" } else { "second" }, micros(&clock)));
        // A deadline far away costs no real time, and a timer already past is ready.
        clock.wait_until(Duration::from_secs(300)).await;
        clock.wait_until(Duration::ZERO).await;
        order.push(("deadline", micros(&clock)));
        assert!(socket.sink.send(Frame::Close(None)).await.is_ok());
        while socket.stream.next().await.is_some() {}
        order
    });
    let order = order.await;
    assert_eq!(
        order,
        [
            ("opened", 800),
            ("timer", 1_200),
            ("entry", 1_500),
            ("first", 1_500),
            ("deadline", 300_000_000)
        ]
    );
    assert!(started.elapsed() < Duration::from_secs(5), "nothing sleeps");
    assert!(cell.cassette.try_finish().await.is_ok());
}

#[tokio::test]
async fn a_body_with_nothing_left_to_happen_stalls_and_a_poll_outside_the_driver_is_undriven() {
    let cell = Cell::tape(WHOLE).await;
    // A timer that was dropped is not a happening: nothing moves the clock.
    let clock = cell.links.clone();
    drop(clock.wait_until(Duration::from_secs(300)));
    let stalled = cell.links.try_drive(std::future::pending::<()>()).await;
    assert!(
        matches!(
            &stalled,
            Err(CassetteError::Link {
                fault: LinkFault::Stalled(None),
                ..
            })
        ),
        "{stalled:?}"
    );
    assert_eq!(clock.now(), Duration::ZERO);
    // A body that woke itself is polled again, and no timer fires before its time.
    let later = cell.links.try_drive(async {
        let mut woken = false;
        let wake = std::future::poll_fn(|cx| match std::mem::replace(&mut woken, true) {
            true => Poll::Ready(()),
            false => {
                cx.waker().wake_by_ref();
                Poll::Pending
            }
        });
        wake.await;
        clock.wait_until(Duration::from_nanos(1)).await;
        clock.now()
    });
    let later = later.await;
    assert!(
        later.as_ref().is_ok_and(|now| now.as_nanos() >= 1),
        "{later:?}"
    );

    // A timer cannot fail: outside the driver it completes at once, and the fault is kept.
    cell.links.wait_until(Duration::from_secs(300)).await;
    let fault = cell
        .cassette
        .try_finish()
        .await
        .expect_err("the fault was kept");
    assert!(
        matches!(
            fault,
            CassetteError::Link {
                fault: LinkFault::Undriven(_),
                ..
            }
        ),
        "{fault}"
    );

    let cell = Cell::tape(WHOLE).await;
    let links = cell.links.clone();
    let mut socket = cell
        .links
        .drive(async move { dial(&links).await.expect("the dial is accepted") })
        .await;
    assert!(socket.stream.next().await.is_some_and(|read| read.is_err()));
    let fault = cell
        .cassette
        .try_finish()
        .await
        .expect_err("the fault was kept");
    assert!(
        matches!(
            fault,
            CassetteError::Link {
                fault: LinkFault::Undriven(_),
                ..
            }
        ),
        "{fault}"
    );
}

#[tokio::test]
async fn a_dial_the_tape_opens_after_the_connect_timeout_times_out() {
    for (micros, opens) in [(799, false), (800, true)] {
        let cell = Cell::tape(WHOLE).await;
        let links = cell.links.clone();
        let within = Some(Duration::from_micros(micros));
        let dialled = cell.links.drive(async move {
            let dialled = dial_within(&links, within).await.map(drop);
            let dialled = dialled.map_err(|error| error.to_string());
            (dialled, links.now())
        });
        // An entry goes before a timer at the same instant.
        let (dialled, now) = dialled.await;
        let timed_out = matches!(&dialled, Err(error) if error.contains("timed out connecting"));
        assert_eq!((dialled.is_ok(), timed_out), (opens, !opens), "{dialled:?}");
        assert_eq!(now, Duration::from_micros(micros));
        // A dial that timed out played nothing of its tape.
        let left = cell.cassette.try_finish().await;
        assert!(
            matches!(&left, Err(CassetteError::Link { fault: LinkFault::Unplayed(unplayed), .. })
                if unplayed.len() == WHOLE.len() - usize::from(opens)),
            "{left:?}"
        );
    }
}

/// `Duration::MAX` is "no timeout": the deadline does not overflow the clock.
#[tokio::test]
async fn a_dial_with_the_longest_timeout_opens_after_the_clock_moved() {
    let cell = Cell::tape(WHOLE).await;
    let links = cell.links.clone();
    let opened = cell.links.drive(async move {
        links.wait_until(Duration::from_micros(1)).await;
        dial_within(&links, Some(Duration::MAX)).await.is_ok()
    });
    let opened = futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(opened)).await;
    let _ = cell.cassette.try_finish().await;
    assert!(matches!(opened, Ok(true)), "{opened:?}");
}

/// The failure of a body that stalled or panicked is the one reported: the
/// drop guard of the session it left unplayed does not replace it.
#[tokio::test]
async fn a_body_that_stalls_or_panics_is_the_failure_reported_after_the_test() {
    use futures::FutureExt;
    use std::panic::AssertUnwindSafe;
    for (stalls, expected) in [(true, "stalled waiting"), (false, "the body's own")] {
        let cell = Cell::tape(WHOLE).await;
        let links = cell.links.clone();
        let body = cell.links.drive(async move {
            let _socket = dial(&links).await.expect("the dial is accepted");
            match stalls {
                true => std::future::pending::<()>().await,
                false => panic!("the body's own failure"),
            }
        });
        let result = AssertUnwindSafe(body).catch_unwind().await;
        let finished = match stalls {
            true => {
                AssertUnwindSafe(cell.cassette.finish_after_test(result))
                    .catch_unwind()
                    .await
            }
            false => AssertUnwindSafe(
                cell.cassette
                    .finish_after_test_result(result.map(Ok::<_, String>)),
            )
            .catch_unwind()
            .await
            .map(drop),
        };
        let payload = finished.expect_err("the failure is kept");
        let said = payload.downcast_ref::<String>().map(String::as_str);
        let said = said.or(payload.downcast_ref::<&str>().copied());
        assert!(said.is_some_and(|said| said.contains(expected)), "{said:?}");
    }
}

#[tokio::test]
async fn a_dial_matches_only_a_link_and_an_http_request_never_does() {
    let plain = dialled(None, 200, Some("plain"));
    let rejected = dialled(
        Some(Link {
            v: FORMAT,
            dial: Dial::Rejected { rejected_us: 0 },
        }),
        401,
        Some("no"),
    );
    let cell = Cell::replaying(&[rejected.clone(), plain.clone()]).await;
    let get = || async {
        let url = format!("{}/socket", cell.cassette.base_url());
        rig_reqwest::reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("client")
            .get(url)
            .send()
            .await
            .expect("reply")
            .status()
            .as_u16()
    };
    // The link is next, and the request line is the same: the GET is a miss and consumes nothing.
    assert_eq!(get().await, 404);
    let links = cell.links.clone();
    let refused = cell
        .links
        .drive(async move { dial(&links).await.err().expect("the dial is rejected") })
        .await;
    let Error::InvalidStatusCodeWithDetails {
        status,
        body,
        headers,
    } = refused
    else {
        panic!("{refused}")
    };
    assert_eq!((status.as_u16(), body.as_str()), (401, "no"));
    assert_eq!(
        headers.get("x-request-id").and_then(|id| id.to_str().ok()),
        Some("req_1")
    );
    assert_eq!(get().await, 200);
    // The miss is still the session's failure.
    assert!(cell.cassette.try_finish().await.is_err());

    // An unordered cell matches a dial to any unplayed link, and an ordered one to the next only.
    for unordered in [false, true] {
        let spec = CassetteSpec::new("links");
        let spec = if unordered { spec.unordered() } else { spec };
        let mut other = rejected.clone();
        other.when.path = "/v1/other".into();
        let cell = Cell::replaying_as(&[other, rejected.clone()], spec).await;
        let links = cell.links.clone();
        let refused = cell.links.drive(async move { dial(&links).await.err() });
        let matched = matches!(
            refused.await,
            Some(Error::InvalidStatusCodeWithDetails { .. })
        );
        assert_eq!(matched, unordered);
        assert!(cell.cassette.try_finish().await.is_err(), "a link is left");
    }

    // A dial does not take a plain interaction of the same request line.
    let cell = Cell::replaying(&[plain]).await;
    let links = cell.links.clone();
    assert!(
        cell.links
            .drive(async move { dial(&links).await.is_err() })
            .await
    );
    assert_eq!(get_plain(&cell).await, 200);
    // A dial that matches nothing is reported without its request line.
    let request = Request::get(format!("ws://replay.invalid/v1/{OPAQUE}?{OPAQUE}=1"));
    let request = request.body(NoBody).expect("request");
    let sockets = cell.links.clone();
    let missed = sockets.connect(request, ConnectOptions::new()).await;
    let missed = missed.err().map(|error| error.to_string());
    let kept = cell.cassette.try_finish().await;
    let kept = kept.expect_err("the refused dials are kept").to_string();
    assert!(
        missed.is_some() && !format!("{missed:?} {kept}").contains(OPAQUE),
        "{missed:?} {kept}"
    );
}

async fn get_plain(cell: &Cell) -> u16 {
    let url = format!("{}/socket", cell.cassette.base_url());
    let client = rig_reqwest::reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("client");
    client
        .get(url)
        .send()
        .await
        .expect("reply")
        .status()
        .as_u16()
}

#[tokio::test]
async fn a_reader_refuses_a_link_it_cannot_play() {
    let link = |entries: &[(Dir, u64, &str)]| Link {
        v: FORMAT,
        dial: Dial::Accepted {
            tape: entries.iter().map(entry).collect(),
        },
    };
    // Each breaks one rule only: the tape's closes stay as they were.
    let refused = [
        Link {
            v: 2,
            ..link(WHOLE)
        },
        link(&[]),
        link(&WHOLE[1..]),
        link(&[WHOLE[0], WHOLE[0], WHOLE[4], WHOLE[5]]),
        link(&[(Up, 800, "open"), WHOLE[4], WHOLE[5]]),
        link(&[WHOLE[0], WHOLE[2], WHOLE[1], WHOLE[4], WHOLE[5]]),
        link(&WHOLE[..5]),
        link(&[WHOLE[0], WHOLE[4], WHOLE[4], WHOLE[5]]),
        link(&[WHOLE[0], WHOLE[5], WHOLE[5]]),
        link(&[
            WHOLE[0],
            WHOLE[4],
            (Up, 2_700, r#"{"type":"note"}"#),
            WHOLE[5],
        ]),
    ];
    assert!(link(WHOLE).check().is_ok());
    for link in refused {
        assert!(link.check().is_err(), "{link:?}");
        let yaml = serialize_cassette_interactions(&[dialled(Some(link.clone()), 101, None)]);
        let path = std::path::Path::new("links.yaml");
        assert!(
            !cassette_safety_failures(path, &yaml).is_empty(),
            "{link:?}"
        );
        let dir = assert_fs::TempDir::new().expect("scratch directory");
        std::fs::write(dir.path().join("links.yaml"), yaml).expect("write fixture");
        let started = Cell::start(dir, CassetteMode::Replay, Live::default()).await;
        assert!(
            matches!(
                started.err(),
                Some(CassetteError::InvalidInteraction { .. })
            ),
            "{link:?}"
        );
    }

    // A key this engine does not know is refused where it is read, at every level.
    let yaml = serialize_cassette_interactions(&[dialled(Some(link(WHOLE)), 101, None)]);
    let unknown = [
        ("    v: 1", "    v: 1\n    n: 0"),
        ("      us: 900", "      us: 900\n      on: main"),
        ("open: {}", "open: {on: main}"),
        ("code: 1000", "code: 1000\n        clean: true"),
        // An explicit null is not the key's absence.
        ("open: {}", "open: {}\n      text: null"),
        ("      us: 900", "      us: 900\n      open: null"),
        ("      us: 900", "      us: 900\n      close: null"),
        ("code: 1000", "code: null"),
        ("reason: bye", "reason: null"),
        ("    v: 1", "    v: 1\n    rejected_us: null"),
        // An entry holds one payload, a close both halves of a status or neither, a
        // mark only a text, and a link its tape or its refusal.
        ("open: {}", "open: {}\n      text: x"),
        ("\n      open: {}", ""),
        ("\n        reason: bye", ""),
        ("reason: bye", "reason: bye\n      binary: true"),
        ("    v: 1", "    v: 1\n    rejected_us: 0"),
    ];
    for (known, with_unknown) in unknown {
        let changed = yaml.replacen(known, with_unknown, 1);
        assert_ne!(changed, yaml, "{known}");
        let parsed = try_parse_cassette_interactions(std::path::Path::new("links.yaml"), &changed);
        assert!(
            matches!(
                parsed,
                Err(CassetteError::File {
                    step: FileStep::Parse,
                    ..
                })
            ),
            "{with_unknown}"
        );
    }

    // A handshake header beside a link is refused in any YAML spelling of its name.
    for name in [
        "x-request-id",
        "sec-websocket-key",
        r#""sec-websocket-\x61ccept""#,
    ] {
        let named = yaml.replacen("x-request-id", name, 1);
        let failures = cassette_safety_failures(std::path::Path::new("links.yaml"), &named);
        let refused = failures.iter().any(|why| why.contains("handshake header"));
        assert_eq!(refused, name != "x-request-id", "{name}");
    }

    // A fixture that holds a link has a size limit.
    let long = "x".repeat(MAX_LINK_FIXTURE);
    let padded = [WHOLE[0], (Up, 900, long.as_str()), WHOLE[4], WHOLE[5]];
    let yaml = serialize_cassette_interactions(&[dialled(Some(link(&padded)), 101, None)]);
    let failures = cassette_safety_failures(std::path::Path::new("links.yaml"), &yaml);
    assert!(
        failures.iter().any(|failure| failure.contains("bytes")),
        "{failures:?}"
    );
}

fn peer() -> Vec<Result<Frame, Error>> {
    let bye = CloseFrame {
        code: 1000,
        reason: "see you".to_owned(),
    };
    vec![
        Ok(Frame::Ping("p".into())),
        Ok(text(message("told"))),
        Ok(text(message("done"))),
        Ok(Frame::Close(Some(bye))),
    ]
}

#[tokio::test]
async fn a_whole_recording_becomes_a_tape_that_replays_itself() {
    let sends = || {
        vec![
            text(ask(1)),
            text("plain"),
            // What the dial taught the scrubber is replaced where the session says it again.
            text(json!({"type": "note", "said": CANARY}).to_string()),
            Frame::Close(Some(CloseFrame {
                code: 1000,
                reason: format!("done {CANARY}"),
            })),
        ]
    };
    let (cell, live) = Cell::recording(peer()).await;
    let links = cell.links.clone();
    let late = async {
        tokio::time::sleep(Duration::from_millis(5)).await;
        talk(links, sends()).await
    };
    let (sent, read, _) = cell.links.drive(late).await;
    assert_eq!(
        (sent, read.len()),
        (vec![true; 4], 4),
        "the session reads the ping too"
    );
    assert_eq!(
        *lock(&live.forwarded),
        sends(),
        "the session's own bytes are forwarded"
    );
    assert_eq!(
        *lock(&live.dialled),
        ["wss://upstream.invalid/v1/socket"],
        "the upstream origin, whatever the request named"
    );
    let Cell { dir, cassette, .. } = cell;
    cassette
        .try_finish()
        .await
        .expect("the recording is written");

    let yaml = std::fs::read_to_string(dir.path().join("links.yaml")).expect("fixture");
    assert!(
        !yaml.contains("canary") && !yaml.contains("sec-websocket"),
        "{yaml}"
    );
    let recorded = try_parse_cassette_interactions(dir.path(), &yaml).expect("it parses");
    let link = recorded
        .first()
        .and_then(|dial| dial.then.link.clone())
        .expect("a link");
    let kinds: Vec<_> = entries(&link)
        .iter()
        .map(|entry| (entry.dir, entry.kind()))
        .collect();
    let expected = [
        (Down, "open"),
        (Up, "text"),
        (Up, "text"),
        (Up, "text"),
        (Up, "close"),
        (Down, "text"),
        (Down, "text"),
        (Down, "close"),
    ];
    assert_eq!(
        kinds, expected,
        "no ping, and one tape in the order the session saw"
    );
    assert!(
        entries(&link)
            .windows(2)
            .all(|pair| pair[0].us <= pair[1].us)
    );
    assert!(
        entries(&link)[0].us >= 5_000,
        "counted from the driver's start, not from the dial"
    );
    // An `up` close keeps its reason under these rules, and a `down` close does not.
    let closes = entries(&link)
        .iter()
        .filter(|entry| entry.kind() == "close");
    let reasons: Vec<_> = closes.filter_map(said).collect();
    assert!(
        matches!(reasons.as_slice(), [kept, dropped] if kept.starts_with("done ") && dropped.is_empty()),
        "{reasons:?}"
    );

    let cell = Cell::start(dir, CassetteMode::Replay, Live::default())
        .await
        .expect("replay starts");
    let links = cell.links.clone();
    let (sent, read, _) = cell.links.drive(talk(links, sends())).await;
    assert_eq!((sent, read.len()), (vec![true; 4], 3));
    assert!(cell.cassette.try_finish().await.is_ok());
}

/// A recording that holds a link is published only under a gate that replays it.
#[tokio::test]
async fn a_recorded_link_is_not_published_outside_the_replay_gate() {
    let (mut cell, _) = Cell::recording(peer()).await;
    cell.cassette.set_replays_links(false);
    let links = cell.links.clone();
    let sends = vec![text(ask(1)), Frame::Close(None)];
    cell.links.drive(talk(links, sends)).await;
    let Cell { dir, cassette, .. } = cell;
    // A checkpoint has no gate for a link, and writes none.
    let partial = dir.path().join("partial.yaml");
    assert!(!cassette.checkpoint_recording(&partial).await && !partial.exists());
    let refused = cassette.try_finish().await.expect_err("no replay gate");
    assert!(
        matches!(&refused, CassetteError::RecordingRefused { refusals, .. }
            if matches!(refusals.as_slice(), [one] if one.contains("cargo xtask cassette record"))),
        "{refused}"
    );
    assert!(!dir.path().join("links.yaml").exists());
}

#[tokio::test]
async fn a_rejected_dial_is_recorded_as_the_refusal_it_was() {
    // The backend holds its refusal back: the time recorded is the reply's, not the dial's.
    let live = Live {
        rejects: true,
        slow: Duration::from_millis(5),
        media: Some("text/plain"),
        ..Live::default()
    };
    // Of the live reply's headers the fixture holds the allowlisted ones, and replay returns those.
    let kept = [("content-type", "text/plain"), ("x-request-id", "req_live")];
    let dir = assert_fs::TempDir::new().expect("scratch directory");
    let cell = Cell::start(dir, CassetteMode::Record, live).await;
    let cell = cell.expect("recording starts");
    cell.cassette
        .expect_account_failure(crate::http::AccountFailure::Auth);
    let links = cell.links.clone();
    assert!(
        cell.links
            .drive(async move { dial(&links).await.is_err() })
            .await
    );
    let Cell { dir, cassette, .. } = cell;
    cassette.try_finish().await.expect("the refusal is written");
    let yaml = std::fs::read_to_string(dir.path().join("links.yaml")).expect("fixture");
    // Replay answers when the reply came, so a shorter connect timeout comes first.
    for (within, timed_out) in [(Some(Duration::from_micros(4_999)), true), (None, false)] {
        let again = assert_fs::TempDir::new().expect("scratch directory");
        std::fs::write(again.path().join("links.yaml"), &yaml).expect("write fixture");
        let cell = Cell::start(again, CassetteMode::Replay, Live::default()).await;
        let cell = cell.expect("replay starts");
        let links = cell.links.clone();
        let replayed = cell.links.drive(async move {
            let refused = dial_within(&links, within).await.err().expect("no socket");
            (refused, links.now())
        });
        let (refused, now) = replayed.await;
        let recorded = matches!(&refused, Error::InvalidStatusCodeWithDetails { status, body, .. }
            if status.as_u16() == 401 && body == "no");
        let late = refused.to_string().contains("timed out connecting");
        assert_eq!((late, recorded), (timed_out, !timed_out), "{refused}");
        if let Error::InvalidStatusCodeWithDetails { headers, .. } = &refused {
            let replayed = headers
                .iter()
                .map(|(name, value)| (name.as_str(), value.to_str().expect("text")));
            let mut replayed: Vec<_> = replayed.collect();
            replayed.sort_unstable();
            assert_eq!(replayed, kept);
        }
        assert_eq!(now < Duration::from_micros(5_000), timed_out, "{now:?}");
        assert!(cell.cassette.try_finish().await.is_ok());
    }
    let recorded = try_parse_cassette_interactions(dir.path(), &yaml).expect("it parses");
    let then = recorded
        .first()
        .map(|dial| dial.then.clone())
        .expect("a dial");
    assert_eq!((then.status, then.body.as_deref()), (401, Some("no")));
    let held = then.header.iter().map(|it| (&*it.name, &*it.value));
    let mut held: Vec<_> = held.collect();
    held.sort_unstable();
    assert_eq!(held, kept, "{yaml}");
    assert!(
        matches!(&then.link, Some(Link { v: FORMAT, dial: Dial::Rejected { rejected_us } })
            if *rejected_us >= 5_000),
        "{:?}",
        then.link
    );
}

/// A rejected dial's body is captured as an HTTP reply's is, and replay refuses a withheld one.
#[tokio::test]
async fn a_rejected_dials_body_is_withheld_as_an_http_replys_is_and_then_refused_in_replay() {
    let json = "application/json";
    let rows = [
        (json, r#"{"a":1,"a":2}"#, false),
        (json, r#"{"$serde_json::private::RawValue":"1"}"#, false),
        ("application/gzip", "opaque-bytes", false),
        (json, r#"{"error":"no"}"#, true),
        ("text/plain", "no", true),
        ("text/plain", "", true),
        ("text/event-stream", "data: denied\n\n", true),
    ];
    let (mut recorded, mut last) = (Vec::new(), None);
    for (media, said, _) in rows {
        let mut live = Live::default();
        (live.rejects, live.said, live.media) = (true, Some(said.to_owned()), Some(media));
        let dir = assert_fs::TempDir::new().expect("scratch directory");
        let cell = Cell::start(dir, CassetteMode::Record, live).await;
        let cell = cell.expect("recording starts");
        let failure = crate::http::AccountFailure::Auth;
        cell.cassette.expect_account_failure(failure);
        let links = cell.links.clone();
        let dialled = cell.links.drive(async move { dial(&links).await.is_err() });
        assert!(dialled.await);
        let Cell { dir, cassette, .. } = cell;
        cassette.try_finish().await.expect("the refusal is written");
        let yaml = std::fs::read_to_string(dir.path().join("links.yaml")).expect("fixture");
        let dials = try_parse_cassette_interactions(dir.path(), &yaml).expect("it parses");
        last = dials.first().cloned();
        let then = last.clone().expect("a dial").then;
        recorded.push([
            then.withheld.is_none(),
            then.body.unwrap_or_default() == said,
        ]);
    }
    assert_eq!(recorded, rows.map(|(_, _, kept)| [kept; 2]));
    for withheld in [false, true] {
        let mut rejected = last.clone().expect("the event stream's dial");
        let summary = crate::scrub::OpaqueBody::new(12, Some("application/gzip"));
        rejected.then.withheld = withheld.then_some(summary);
        let cell = Cell::replaying(&[rejected]).await;
        let links = cell.links.clone();
        let refused = cell.links.drive(async move { dial(&links).await.err() });
        let refused = refused.await.expect("no socket");
        assert!(!refused.to_string().contains("data: denied"));
        let finished = cell.cassette.try_finish().await;
        let missed = matches!(&finished, Err(CassetteError::ReplayMismatch { .. }));
        let seen = (
            refused.non_success_body() == Some("data: denied\n\n"),
            missed,
        );
        assert_eq!(seen, (!withheld, withheld), "{refused} {finished:?}");
    }
}

#[tokio::test]
async fn a_refused_or_incomplete_recording_leaves_structure_and_no_payload() {
    let marked = json!({"type": "note", "said": "earlier-payload-marker"}).to_string();
    let strict = |extra: Value| {
        let mut strict = json!({"type": "strict", "list": [{"n": 1}, {"n": 2}]});
        strict
            .as_object_mut()
            .expect("object")
            .extend(extra.as_object().cloned().unwrap_or_default());
        text(strict.to_string())
    };
    let status = |code: u16, reason: &str| {
        let reason = reason.to_owned();
        Frame::Close(Some(CloseFrame { code, reason }))
    };
    // What the session sends after one kept message, what the peer sends, and what the
    // attempt holds of the refusal. Every payload a case adds holds the word `marker`.
    let up = |kind: &str, rule: &str| format!("exchange 1 entry 2: up {kind} refused by {rule}");
    let down = |at: u32, kind: &str, rule: &str| {
        format!("exchange 1 entry {at}: down {kind} refused by {rule}")
    };
    let told = || Ok(text(json!({"type": "told", "said": "marker"}).to_string()));
    let cases: Vec<(Vec<Frame>, Vec<Result<Frame, Error>>, String)> = vec![
        (
            vec![text(
                r#"{"type":"ask","said":"marker","keep":true,"keep":false}"#,
            )],
            peer(),
            up("text", "duplicate key"),
        ),
        (
            vec![text(r#"{"type":"ask","said":"marker"}"#)],
            peer(),
            up("text", "before_send"),
        ),
        (
            vec![text(r#"{"type":"ask","said":"marker","keep":true}"#)],
            peer(),
            up("text", "before_send"),
        ),
        (
            vec![status(4000, "marker")],
            peer(),
            up("close", "before_send"),
        ),
        (
            vec![Frame::Binary("marker".into())],
            peer(),
            up("binary", "binary"),
        ),
        (
            vec![Frame::Ping("marker".into())],
            peer(),
            up("ping", "control"),
        ),
        (
            vec![text(message("unheard-of-marker"))],
            peer(),
            up("text", "classify"),
        ),
        (
            vec![text("not json marker")],
            peer(),
            up("text", "classify"),
        ),
        // Text the committed-fixture check refuses is not held, whatever its layout.
        (
            vec![text(r#"{"type":"note","said":"Bearer marker"}"#)],
            peer(),
            up("text", "unsafe"),
        ),
        // So is a session description's credential, in a message that is otherwise kept.
        (
            vec![text(
                r#"{"type":"note","said":"marker a=ice-pwd:0123456789abcdef"}"#,
            )],
            peer(),
            up("text", "unsafe"),
        ),
        // And as a field of one, or an address of this side.
        (
            vec![text(r#"{"type":"note","ice_pwd":"marker"}"#)],
            peer(),
            up("text", "unsafe"),
        ),
        (
            vec![text(
                r#"{"type":"note","said":"marker a=candidate:1 1 udp 1 192.0.2.1 9 typ host"}"#,
            )],
            peer(),
            up("text", "unsafe"),
        ),
        (
            vec![strict(json!({"extra": "marker"}))],
            peer(),
            up("text", "layout"),
        ),
        (
            vec![strict(json!({"list": [{"n": "marker"}]}))],
            peer(),
            up("text", "layout"),
        ),
        // A key is one step of a pointer, a list is not an object, and an empty field is a field.
        (
            vec![strict(json!({"list/*/n": 7}))],
            peer(),
            up("text", "layout"),
        ),
        (
            vec![strict(json!({"list": {"*": {"n": 7}}}))],
            peer(),
            up("text", "layout"),
        ),
        (
            vec![strict(json!({"extra": {}}))],
            peer(),
            up("text", "layout"),
        ),
        (
            vec![status(1000, "refuse this marker")],
            peer(),
            up("close", "classify"),
        ),
        // A close reason that repeats a key is refused as a message is, whatever its last value.
        (
            vec![status(1000, r#"{"x":"marker","x":"c=IN IP4 192.0.2.1"}"#)],
            peer(),
            up("close", "duplicate key"),
        ),
        (
            vec![],
            vec![
                Ok(text(message("unheard-of-marker"))),
                Ok(Frame::Close(None)),
            ],
            down(2, "text", "classify"),
        ),
        (
            vec![],
            vec![
                Ok(Frame::Binary(b"\xffmarker"[..].into())),
                Ok(Frame::Close(None)),
            ],
            down(2, "binary", "binary"),
        ),
        (
            vec![],
            vec![
                told(),
                Err(Error::transient(std::io::Error::other("reset marker"))),
            ],
            down(3, "error", "transport error"),
        ),
        (vec![], vec![told()], "exactly one `down` close".to_owned()),
    ];
    let mut wrong = Vec::new();
    for (refused, peer, line) in cases {
        let (cell, live) = Cell::recording(peer).await;
        let (links, upward) = (cell.links.clone(), !refused.is_empty());
        let sends: Vec<_> = [text(marked.clone())].into_iter().chain(refused).collect();
        let (sent, ..) = cell.links.drive(talk(links, sends)).await;
        // A message a rule refuses is not forwarded: only the kept one reached the peer.
        let forwarded = lock(&live.forwarded).clone() == [text(marked.clone())];
        let Cell { dir, cassette, .. } = cell;
        let finished = cassette.try_finish().await;
        let written = written(dir.path());
        // The attempt is the link's marks, and the dial itself is not among them.
        let structure = matches!(
            &finished,
            Err(CassetteError::RecordingRefused { refusals, kept_at: Some(_), .. })
                if refusals.iter().all(|refusal| !refusal.contains("marker"))
                    && (written.contains(&line) || refusals.iter().any(|told| told.contains(&line)))
        ) && written.contains("exchange 1 entry 1: up text")
            && !written.contains("/v1/socket")
            && !written.contains("marker")
            && !written.contains("canary");
        if sent.len() != 1 + usize::from(upward) || !forwarded || !structure {
            wrong.push(format!(
                "{line}: sent {sent:?}, forwarded {forwarded}, {finished:?}\n{written}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // The message itself is over no field when it holds nothing, and is not refused for it.
    let listed = |mut value: Value| super::described(&mut value, &[]).is_ok();
    let empty = [json!({}), json!([]), json!({"a": {}}), json!([[]])].map(listed);
    assert_eq!(empty, [true, true, false, false]);

    // A layout's listed fields are kept, and a close reason outside its rule is written as ''.
    let (cell, _) = Cell::recording(peer()).await;
    let (links, kept) = (cell.links.clone(), strict(json!({})));
    let sends = vec![kept.clone(), Frame::Close(None)];
    let (sent, ..) = cell.links.drive(talk(links, sends)).await;
    assert_eq!(sent, [true, true]);
    let Cell { dir, cassette, .. } = cell;
    assert!(cassette.try_finish().await.is_ok());
    let yaml = std::fs::read_to_string(dir.path().join("links.yaml")).expect("fixture");
    let recorded = try_parse_cassette_interactions(dir.path(), &yaml).expect("it parses");
    let link = recorded.into_iter().find_map(|dial| dial.then.link);
    let held = link.iter().flat_map(entries);
    let held: Vec<_> = held.filter_map(said).collect();
    assert_eq!(held.first().cloned().map(text), Some(kept));
    assert_eq!(held.last().map(String::as_str), Some(""), "{held:?}");
}

/// A header that is not text is known to no scrubber: the dial is not
/// forwarded, a reply is not kept, and the recording is refused.
#[tokio::test]
async fn a_header_that_is_not_text_refuses_the_recording() {
    let raw = http::HeaderValue::from_bytes(b"sid=\xff-marker").expect("a header value");
    for (sent, rejects) in [(true, false), (false, false), (false, true)] {
        let dir = assert_fs::TempDir::new().expect("scratch directory");
        let live = Live {
            frames: Arc::new(Mutex::new(peer())),
            cookie: (!sent).then(|| raw.clone()),
            rejects,
            ..Live::default()
        };
        let cell = Cell::start(dir, CassetteMode::Record, live.clone()).await;
        let cell = cell.expect("recording starts");
        let cookie = match sent {
            true => raw.clone(),
            false => http::HeaderValue::from_static("sid=1"),
        };
        let request = Request::get("ws://replay.invalid/v1/socket").header("cookie", cookie);
        let request = request.body(NoBody).expect("request");
        let sockets = cell.links.clone();
        let dialled = cell
            .links
            .drive(async move { sockets.connect(request, ConnectOptions::new()).await.err() })
            .await
            .map(|error| error.to_string());
        let forwarded = lock(&live.dialled).len();
        let Cell { dir, cassette, .. } = cell;
        let finished = cassette.try_finish().await;
        let written = written(dir.path());
        assert!(
            matches!(&dialled, Some(error) if rejects || error.contains("not UTF-8"))
                && forwarded == usize::from(!sent)
                && matches!(&finished, Err(CassetteError::RecordingRefused { refusals, .. })
                    if refusals.iter().any(|refusal| refusal.contains("not UTF-8")))
                && !written.contains("marker")
                && !written.contains("link:"),
            "sent {sent}, rejects {rejects}: {dialled:?}, {forwarded}, {finished:?}\n{written}"
        );
    }
}

/// The live socket took nothing of a send it failed, so nothing of it is kept.
#[tokio::test]
async fn a_send_the_live_socket_fails_refuses_the_recording() {
    // The failure comes from the socket's readiness, and from the hand-over itself.
    for (ready, line) in [
        (
            true,
            "exchange 1 entry 1: up error refused by transport error",
        ),
        (
            false,
            "exchange 1 entry 1: up text refused by transport error",
        ),
    ] {
        let dir = assert_fs::TempDir::new().expect("scratch directory");
        let live = Live {
            frames: Arc::new(Mutex::new(vec![Ok(Frame::Close(None))])),
            broken: true,
            ..Live::default()
        };
        let cell = Cell::start(dir, CassetteMode::Record, live).await;
        let cell = cell.expect("recording starts");
        let (links, said) = (
            cell.links.clone(),
            json!({"type": "note", "said": "marker"}),
        );
        let failed = cell.links.drive(async move {
            let mut socket = dial(&links).await.expect("the dial is accepted");
            let sent = match ready {
                true => socket.sink.send(text(said.to_string())).await,
                false => socket.sink.as_mut().start_send(text(said.to_string())),
            };
            (sent.is_err(), socket.stream.count().await)
        });
        assert_eq!(failed.await, (true, 1));
        let Cell { dir, cassette, .. } = cell;
        let finished = cassette.try_finish().await;
        let written = written(dir.path());
        assert!(
            matches!(finished, Err(CassetteError::RecordingRefused { .. }))
                && written.contains(line)
                && !written.contains("marker"),
            "{finished:?}\n{written}"
        );
    }
}

/// A dial takes its place among the exchanges under way until it is refused,
/// dropped, or its link ends.
#[tokio::test]
async fn a_dropped_dial_is_refused_at_once_and_a_link_left_open_after_five_seconds() {
    // The five seconds pass on tokio's paused clock.
    tokio::time::pause();
    let refusals = |finished| match finished {
        Err(CassetteError::RecordingRefused { refusals, .. }) => refusals.join("\n"),
        finished => panic!("the recording was accepted: {finished:?}"),
    };
    let dir = assert_fs::TempDir::new().expect("scratch directory");
    let hangs = Live {
        hangs: true,
        ..Live::default()
    };
    let cell = Cell::start(dir, CassetteMode::Record, hangs).await;
    let cell = cell.expect("recording starts");
    assert!(futures::poll!(std::pin::pin!(dial(&cell.links))).is_pending());
    let refused = refusals(cell.cassette.try_finish().await);
    assert!(
        refused.contains("dropped") && !refused.contains("still under way"),
        "{refused}"
    );

    let (cell, _) = Cell::recording(peer()).await;
    let links = cell.links.clone();
    let open = cell.links.drive(async move { dial(&links).await });
    let open = open.await.expect("the dial is accepted");
    let refused = refusals(cell.cassette.try_finish().await);
    assert!(refused.contains("still under way 5s"), "{refused}");
    drop(open);
}

/// A string no scrubber knows and no check refuses.
const OPAQUE: &str = "opaque-sweep-7731";

/// One recording with [`OPAQUE`] in one kind of content, ended as a failed
/// test or as a refused recording: every file it wrote, and every message of
/// the engine. The session reads its own frames, and those are not messages.
async fn swept(place: &str, fails: bool) -> String {
    let said = |kind: &str| text(json!({"type": kind, "said": OPAQUE}).to_string());
    let bye = |reason: &str| {
        let reason = reason.to_owned();
        Ok(Frame::Close(Some(CloseFrame { code: 1000, reason })))
    };
    let frames = match place {
        "received" => vec![Ok(said("told")), bye("")],
        "down close" => vec![bye(OPAQUE)],
        "error" => vec![Err(Error::transient(std::io::Error::other(OPAQUE)))],
        _ => vec![bye("")],
    };
    let dir = assert_fs::TempDir::new().expect("scratch directory");
    let live = Live {
        frames: Arc::new(Mutex::new(frames)),
        rejects: place == "rejected path",
        ..Live::default()
    };
    let cell = Cell::start(dir, CassetteMode::Record, live).await;
    let mut cell = cell.expect("recording starts");
    cell.cassette.set_replays_links(fails);
    let uri = match place {
        "query" => format!("ws://replay.invalid/v1/socket?{OPAQUE}=1"),
        "path" | "rejected path" => format!("ws://replay.invalid/v1/{OPAQUE}"),
        _ => "ws://replay.invalid/v1/socket".to_owned(),
    };
    let header = if place == "header" { OPAQUE } else { "plain" };
    let request = Request::get(uri).header("x-tenant", header);
    let request = request.body(NoBody).expect("request");
    let send = match place {
        "sent" => said("note"),
        "up close" => Frame::Close(Some(CloseFrame {
            code: 1000,
            reason: OPAQUE.to_owned(),
        })),
        _ => text(ask(1)),
    };
    let sockets = cell.links.clone();
    let told = cell.links.drive(async move {
        let mut socket = match sockets.connect(request, ConnectOptions::new()).await {
            Ok(socket) => socket,
            Err(error) => return error.to_string(),
        };
        let sent = socket.sink.send(send).await.err();
        let mut read = Vec::new();
        while let Some(next) = socket.stream.next().await {
            read.extend(next.err());
        }
        let errors = sent.into_iter().chain(read);
        errors.map(|error| error.to_string()).collect()
    });
    // A rejection's own error is the provider's reply, which the session is given whole.
    let told = match place {
        "rejected path" => told.await.replace(OPAQUE, ""),
        _ => told.await,
    };
    let Cell { dir, cassette, .. } = cell;
    let finished = match fails {
        true => {
            let failed = cassette.finish_after_test_result(Ok(Err("the test failed")));
            format!("{:?}", failed.await)
        }
        false => match cassette.try_finish().await {
            Err(refused) => format!("{refused} {refused:?}"),
            Ok(()) => panic!("{place}: the recording was accepted"),
        },
    };
    format!("{told}\n{finished}\n{}", written(dir.path()))
}

#[tokio::test]
async fn a_failed_or_refused_recording_writes_and_says_nothing_of_the_wire_or_the_dial() {
    let places = "header|query|path|rejected path|sent|received|up close|down close|error";
    for place in places.split('|') {
        for fails in [true, false] {
            let all = swept(place, fails).await;
            assert!(
                !all.contains(OPAQUE) && all.contains("exchange 1: dialled"),
                "{place}, a failed test {fails}:\n{all}"
            );
        }
    }
    // A credential the dial taught may not be a query's name: the dial is refused, and not made.
    let (cell, live) = Cell::recording(peer()).await;
    let request = Request::get(format!("ws://replay.invalid/v1/socket?{CANARY}=1"))
        .header("authorization", format!("Bearer {CANARY}"));
    let request = request.body(NoBody).expect("request");
    let sockets = cell.links.clone();
    let dialled = sockets.connect(request, ConnectOptions::new()).await;
    let refused = dialled.err().map(|error| error.to_string());
    assert!(
        matches!(&refused, Some(why) if why.contains("a query's name") && !why.contains(CANARY)),
        "{refused:?}"
    );
    assert!(lock(&live.dialled).is_empty());
    assert!(cell.cassette.try_finish().await.is_err());
}

/// A credential that one part of a message or of a close reason names is
/// removed from every part and every other entry, and the fixture replays.
#[tokio::test]
async fn a_credential_one_part_names_leaves_every_part_of_the_fixture() {
    let reason =
        |n: u32| format!(r#"{{"password":"quiet-canary-{n}","detail":"quiet-canary-{n}"}}"#);
    let sends = || {
        vec![
            text(r#"plain failed {"password":"quiet-canary-1"}; detail=quiet-canary-1"#),
            Frame::Close(Some(CloseFrame {
                code: 1000,
                reason: reason(2),
            })),
        ]
    };
    // The peer's reason is dropped by its layout, and still teaches the scrubber
    // what an earlier entry holds.
    let echo = text(json!({"type": "told", "said": "quiet-canary-3"}).to_string());
    let bye = CloseFrame {
        code: 1000,
        reason: reason(3),
    };
    let (cell, _) = Cell::recording(vec![Ok(echo), Ok(Frame::Close(Some(bye)))]).await;
    let links = cell.links.clone();
    let (sent, ..) = cell.links.drive(talk(links, sends())).await;
    assert_eq!(sent, [true; 2]);
    let Cell { dir, cassette, .. } = cell;
    cassette
        .try_finish()
        .await
        .expect("the recording is written");
    let yaml = std::fs::read_to_string(dir.path().join("links.yaml")).expect("fixture");
    assert!(!yaml.contains("quiet-canary"), "{yaml}");
    let cell = Cell::start(dir, CassetteMode::Replay, Live::default()).await;
    let cell = cell.expect("replay starts");
    let links = cell.links.clone();
    let (sent, ..) = cell.links.drive(talk(links, sends())).await;
    assert_eq!(sent, [true; 2]);
    assert!(cell.cassette.try_finish().await.is_ok());
}

/// A value sent before a later message named it a credential refuses the recording:
/// replay scrubs a send with what the session knew by then, and could not match it redacted.
#[tokio::test]
async fn a_credential_named_after_it_was_sent_refuses_the_recording() {
    let bye = CloseFrame {
        code: 1000,
        reason: r#"{"password":"quiet-canary-9"}"#.to_owned(),
    };
    let (cell, _) = Cell::recording(vec![Ok(Frame::Close(Some(bye)))]).await;
    let sends = vec![
        text(r#"{"type":"note","said":"quiet-canary-9"}"#),
        Frame::Close(None),
    ];
    let links = cell.links.clone();
    let (sent, ..) = cell.links.drive(talk(links, sends)).await;
    assert_eq!(sent, [true; 2]);
    refuses_what_it_learned(cell).await;
}

async fn refuses_what_it_learned(Cell { dir, cassette, .. }: Cell) {
    let refused = cassette.try_finish().await.expect_err("a sent secret");
    let all = format!("{refused} {refused:?}\n{}", written(dir.path()));
    assert!(
        all.contains("a secret the session learned") && !all.contains("quiet-canary"),
        "{all}"
    );
    assert!(!dir.path().join("links.yaml").exists());
}

/// So does a value the peer named a credential before the session sent it: a send is
/// held as replay holds it, by what the dial and the link's own sends name.
#[tokio::test]
async fn a_credential_named_before_it_was_sent_refuses_the_recording() {
    let told = text(json!({"type": "told", "password": "quiet-canary-9"}).to_string());
    let (cell, _) = Cell::recording(vec![Ok(told), Ok(Frame::Close(None))]).await;
    let links = cell.links.clone();
    let talk = async move {
        let mut socket = dial(&links).await.expect("the dial is accepted");
        let mut went = socket.stream.next().await.is_some();
        let note = text(r#"{"type":"note","said":"quiet-canary-9"}"#);
        for frame in [note, Frame::Close(None)] {
            went &= socket.sink.send(frame).await.is_ok();
        }
        while socket.stream.next().await.is_some() {}
        went
    };
    assert!(cell.links.drive(talk).await);
    refuses_what_it_learned(cell).await;
}

/// The committed-fixture check scrubs what a session sent as well as what it read.
#[test]
fn a_fixture_whose_send_names_a_credential_is_not_in_scrubbed_form() {
    let note = r#"{"type":"note","password":"hunter2-hunter2"}"#;
    let tape = [(Down, 0, "open"), (Up, 1, note), (Down, 2, "close")];
    let link = Link {
        v: FORMAT,
        dial: Dial::Accepted {
            tape: tape.iter().map(entry).collect(),
        },
    };
    let yaml = serialize_cassette_interactions(&[dialled(Some(link), 101, None)]);
    let failures = cassette_safety_failures(std::path::Path::new("x.yaml"), &yaml);
    assert_eq!(failures, ["x.yaml is not in scrubbed cassette form"]);
}

/// A dial's method and query names are written as they are: a credential a
/// later message names refuses the recording when it is one of them.
#[tokio::test]
async fn a_credential_learned_after_the_dial_may_not_be_its_querys_name() {
    let told = text(json!({"type": "told", "password": OPAQUE}).to_string());
    let (cell, _) = Cell::recording(vec![Ok(told), Ok(Frame::Close(None))]).await;
    let request = Request::get(format!("ws://replay.invalid/v1/socket?{OPAQUE}=1"));
    let request = request.body(NoBody).expect("request");
    let sockets = cell.links.clone();
    let talked = cell.links.drive(async move {
        let dialled = sockets.connect(request, ConnectOptions::new()).await;
        let mut socket = dialled.expect("the dial is accepted");
        let closed = socket.sink.send(Frame::Close(None)).await.is_ok();
        (closed, socket.stream.count().await)
    });
    assert_eq!(talked.await, (true, 2));
    let Cell { dir, cassette, .. } = cell;
    let partial = dir.path().join("partial.yaml");
    assert!(!cassette.checkpoint_recording(&partial).await);
    let refused = cassette.try_finish().await.expect_err("a named credential");
    let all = format!("{refused} {refused:?}\n{}", written(dir.path()));
    assert!(
        all.contains("a query's name") && !all.contains(OPAQUE),
        "{all}"
    );
}

/// One recording with [`OPAQUE`] in one place, which a later message names a password
/// or, for `json key`, holds in a URL: every file written, and what the engine said.
async fn placed(place: &'static str, fails: bool) -> String {
    let or = |here: &str, plain: &str| if place == here { OPAQUE } else { plain }.to_owned();
    let told = match place {
        "json key" => {
            json!({"type": "told", "at": format!("https://account:{OPAQUE}@example.invalid/"), OPAQUE: 1})
        }
        _ => json!({"type": "told", "password": OPAQUE, "said": or("received value", "x")}),
    };
    let bye = CloseFrame {
        code: 1000,
        reason: or("down close", ""),
    };
    let (cell, _) = Cell::recording(vec![
        Ok(text(told.to_string())),
        Ok(Frame::Close(Some(bye))),
    ])
    .await;
    let recorder = cell.cassette.direct_recorder().expect("a direct recording");
    let uri = format!(
        "https://upstream.invalid/v1/{}?{}={}",
        or("http path", "items"),
        or("http query name", "page"),
        or("http query value", "1")
    );
    let sent = json!({or("http body key", "k"): or("http body value", "v")}).to_string();
    let reply = json!({or("http reply key", "k"): or("http reply value", "v")}).to_string();
    recorder.record_http_interaction(
        crate::http::DirectHttpRequest {
            method: &or("http method", "POST"),
            uri: &uri,
            headers: [(
                or("http header name", "x-plain"),
                or("http header value", "1"),
            )],
            body: sent.as_bytes(),
        },
        crate::http::DirectHttpResponse {
            status: 200,
            headers: [(
                or("http reply header name", "x-reply"),
                or("http reply header value", "1"),
            )],
            body: reply.as_bytes(),
        },
    );
    // What only the engine says: a refusal made before the secret was known, and a mark's word.
    if place == "a refusal" {
        recorder.refuse(format!("the request POST /v1/{OPAQUE} got no reply"));
    }
    if place == "a mark" {
        recorder.mark(9, None, &[OPAQUE]);
    }
    let dial = format!(
        "ws://replay.invalid/v1/{}?{}={}",
        or("dial path", "socket"),
        or("dial query name", "a"),
        or("dial query value", "1")
    );
    let request = Request::get(dial).header(
        or("dial header name", "x-tenant"),
        or("dial header value", "1"),
    );
    let request = request.body(NoBody).expect("request");
    let sends = [
        text(json!({"type": "note", or("sent key", "said"): or("sent value", "x")}).to_string()),
        text(format!("plain {}", or("plain text", "words"))),
        Frame::Close(Some(CloseFrame {
            code: 1000,
            reason: or("up close", "bye"),
        })),
    ];
    let sockets = cell.links.clone();
    let talked = cell.links.drive(async move {
        let dialled = sockets.connect(request, ConnectOptions::new()).await;
        let mut socket = dialled.expect("the dial is accepted");
        for frame in sends {
            socket.sink.send(frame).await.expect("sent");
        }
        socket.stream.count().await
    });
    assert_eq!(talked.await, 2, "{place}");
    let Cell { dir, cassette, .. } = cell;
    let finished = match fails {
        true => {
            let failed = cassette.finish_after_test_result(Ok(Err("the test failed")));
            format!("{:?}", failed.await)
        }
        false => match cassette.try_finish().await {
            Err(refused) => format!("{refused} {refused:?}"),
            Ok(()) => "accepted".to_owned(),
        },
    };
    format!("{finished}\n{}", written(dir.path()))
}

/// The last check knows no position: what the scrubber learned as a secret
/// is in no file the session writes and nothing it says, wherever it was put.
#[tokio::test]
async fn a_secret_the_session_learned_is_in_nothing_it_writes_wherever_it_was_put() {
    let places = "json key|http query name|http method|http path|http query value|http header name\
        |http header value|http body key|http body value|http reply header name\
        |http reply header value|http reply key|http reply value|dial path|dial query name\
        |dial query value|dial header name|dial header value|sent key|sent value|plain text\
        |up close|received value|down close|a refusal|a mark";
    let mut found = Vec::new();
    for place in places.split('|') {
        for fails in [true, false] {
            let all = placed(place, fails).await;
            let refused = all.contains("a secret the session learned is in what it would write");
            let named = ["json key", "http query name"].contains(&place) && !fails;
            if all.contains(OPAQUE) || (named && !refused) {
                found.push(format!("{place}, a failed test {fails}:\n{all}"));
            }
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n\n"));
}

/// What the finish itself says of a refused recording passes the last check with the rest.
#[tokio::test]
async fn a_refusal_made_when_the_session_finishes_is_searched_too() {
    let live = Live {
        rejects: true,
        ..Live::default()
    };
    let dir = assert_fs::TempDir::new().expect("scratch directory");
    let cell = Cell::start(dir, CassetteMode::Record, live).await;
    let cell = cell.expect("recording starts");
    let request = Request::get("ws://replay.invalid/v1/socket");
    let request = request.header("authorization", "Bearer undeclared");
    let request = request.body(NoBody).expect("request");
    let sockets = cell.links.clone();
    let dialled = cell
        .links
        .drive(async move { sockets.connect(request, ConnectOptions::new()).await });
    assert!(dialled.await.is_err());
    let refused = cell.cassette.try_finish().await.expect_err("a failure");
    let all = format!("{refused} {refused:?}");
    assert!(
        all.contains("a secret the session learned") && !all.contains("undeclared"),
        "{all}"
    );
}

/// What a dial's reply carries is known to the scrubber when it comes, kept or
/// not: a refusal made before it that spells a secret of it is withheld.
#[tokio::test]
async fn a_dials_reply_teaches_the_scrubber_before_a_refusal_is_said() {
    let cookie = http::HeaderValue::from_str(&format!("sid={OPAQUE}")).ok();
    let body = json!({"password": OPAQUE}).to_string();
    for (rejects, cookie, said) in [
        (false, cookie.clone(), None),
        (true, cookie, None),
        (
            true,
            http::HeaderValue::from_bytes(b"\xff").ok(),
            Some(body),
        ),
    ] {
        let live = Live {
            rejects,
            cookie,
            said,
            ..Live::default()
        };
        let dir = assert_fs::TempDir::new().expect("scratch directory");
        let cell = Cell::start(dir, CassetteMode::Record, live).await;
        let cell = cell.expect("recording starts");
        let recorder = cell.cassette.direct_recorder().expect("a direct recording");
        recorder.refuse(format!("the request POST /v1/{OPAQUE} got no reply"));
        let links = cell.links.clone();
        // An accepted socket is dropped unused: its link is refused, and its reply is not kept.
        let dropped = cell.links.drive(async move { drop(dial(&links).await) });
        dropped.await;
        let Cell { dir, cassette, .. } = cell;
        let refused = cassette.try_finish().await.expect_err("a refusal");
        let all = format!("{refused} {refused:?}\n{}", written(dir.path()));
        assert!(
            all.contains("a secret the session learned") && !all.contains(OPAQUE),
            "rejects {rejects}:\n{all}"
        );
    }
}

/// The last check reads a secret where it is escaped in JSON a string holds, or percent-encoded.
#[tokio::test]
async fn the_last_check_reads_a_fixtures_base64_bodies_decoded() {
    use base64::Engine;
    let (cell, _) = Cell::recording(vec![]).await;
    let recorder = cell.cassette.direct_recorder().expect("a direct recording");
    lock(&recorder.scrubber).learn_header("authorization", &format!("Bearer {OPAQUE}"));
    let fixture = |said: &str| {
        let mut reply = dialled(None, 200, None);
        reply.then.body = Some(base64::engine::general_purpose::STANDARD.encode(said));
        reply.then.body_encoding = crate::http::BodyEncoding::Base64;
        serialize_cassette_interactions(&[reply])
    };
    assert!(recorder.learned_in(&fixture(&format!("it said {OPAQUE}"))));
    assert!(!recorder.learned_in(&fixture("it said nothing")));
    assert!(
        cell.cassette.try_finish().await.is_err(),
        "nothing was recorded"
    );
}

#[test]
fn the_last_check_finds_a_secret_escaped_or_percent_encoded() {
    let mut scrubber = Scrubber::default();
    scrubber.learn_header("authorization", r"Bearer back\slash/secret-7731");
    let key = json!({"text": json!({r"back\slash/secret-7731": 1}).to_string()});
    let path = json!(["/v1/back%5Cslash%2Fsecret-7731/items"]);
    assert!(scrubber.finds(&key) && scrubber.finds(&path));
    assert!(!scrubber.finds(&json!({"text": "back slash", "n": 7731})));
}

/// The last check reads a whole string percent-decoded, a `+` kept or read as a
/// space, with no split at `=` or `&`, and again while a decoding changes it.
#[test]
fn the_last_check_reads_a_whole_string_percent_decoded() {
    let mut scrubber = Scrubber::default();
    for learned in ["canary-7731=", "left+right-secret", "a b+c=d"] {
        scrubber.learn_header("authorization", &format!("Bearer {learned}"));
    }
    let spelled = "canary%2D7731=|left+right%2Dsecret|left%252Bright%252dsecret|a+b%2Bc=d\
                   |left+right%2525252Dsecret";
    let missed = spelled.split('|');
    let missed = missed.filter(|key| !scrubber.finds(&json!({*key: 1})));
    assert_eq!(missed.collect::<Vec<_>>(), [""; 0]);
    assert!(!scrubber.finds(&json!(["left right-secret", "canary+7731=", "a%2Bb+c=d"])));
}

/// The sentence said in place of a withheld refusal passes the last check
/// itself: one that spells a learned secret is said as a mark too short to.
#[tokio::test]
async fn the_sentence_said_for_a_withheld_refusal_spells_no_learned_secret() {
    let at = "https://account:the%20session@example.invalid/";
    let told = text(json!({"type": "told", "at": at, "the session": 1}).to_string());
    let (cell, _) = Cell::recording(vec![Ok(told), Ok(Frame::Close(None))]).await;
    let links = cell.links.clone();
    let talked = cell.links.drive(async move {
        let mut socket = dial(&links).await.expect("the dial is accepted");
        let closed = socket.sink.send(Frame::Close(None)).await.is_ok();
        (closed, socket.stream.count().await)
    });
    assert_eq!(talked.await, (true, 2));
    let Cell { dir, cassette, .. } = cell;
    let refused = cassette.try_finish().await.expect_err("a refusal");
    let all = format!("{refused} {refused:?}\n{}", written(dir.path()));
    assert!(all.contains("??") && !all.contains("the session"), "{all}");
}

/// The rules and the gate are given the one value a message was decoded to.
#[test]
fn a_send_teaches_the_sessions_scrubber_and_is_judged_once() {
    let (session, sends) = (Mutex::default(), Mutex::default());
    let judged = |sends, frame: Frame| {
        crate::http::READ.set(0);
        let held = capture(&RULES, (&session, sends), Up, &frame);
        assert!(matches!(held, Ok(Some(_))), "{held:?}");
        crate::http::READ.get()
    };
    let close = || {
        let (code, reason) = (1000, "done".to_owned());
        Frame::Close(Some(CloseFrame { code, reason }))
    };
    assert_eq!(
        judged(Some(&sends), text(ask(1))),
        judged(None, text(ask(1)))
    );
    assert_eq!(judged(Some(&sends), close()), judged(None, close()));
    // And the session's scrubber learned from it: what the peer echoes is redacted.
    let reason = r#"{"password":"closing-canary-5"}"#.to_owned();
    let (said, close) = (
        text(r#"{"type":"note","password":"sent-canary-77"}"#),
        Frame::Close(Some(CloseFrame { code: 1000, reason })),
    );
    for (sent, secret) in [(said, "sent-canary-77"), (close, "closing-canary-5")] {
        let held = capture(&RULES, (&session, Some(&sends)), Up, &sent);
        assert!(matches!(held, Ok(Some(_))), "{held:?}");
        let echo = text(json!({"type": "told", "echo": secret}).to_string());
        let held = capture(&RULES, (&session, None), Down, &echo);
        assert!(
            matches!(&held, Ok(Some(What::Text { text, .. })) if !text.contains(secret)),
            "{held:?}"
        );
    }
}

#[test]
fn the_rules_and_the_capture_share_one_decode_of_a_message() {
    let whole = LinkRules {
        classify: |_, _| Some(Layout::Whole),
        ..RULES
    };
    let before = crate::scrub::DECODES.get();
    let held = capture(&whole, (&Mutex::default(), None), Down, &text(r#"{"n":1}"#));
    assert!(matches!(held, Ok(Some(_))), "{held:?}");
    assert_eq!(crate::scrub::DECODES.get() - before, 1);
}

/// A whole JSON document the checked decode cannot hold is refused like a
/// repeated key, in each direction and on replay. Text that is no document,
/// a fragment that repeats a key included, is plain text.
#[tokio::test]
async fn a_document_the_decode_cannot_hold_is_refused_and_a_fragment_is_text() {
    const ANY: LinkRules = LinkRules {
        before_send: |_| true,
        classify: |_, _| Some(Layout::Whole),
        ..RULES
    };
    let deep = format!(r#"{}{{"a":1,"a":2}}{}"#, "[".repeat(200), "]".repeat(200));
    let cases = [
        (r#"{"n":1e400,"a":1,"a":2}"#, false),
        (&*deep, false),
        (r#"{"t":"\ud800"}"#, false),
        (r#"{"$serde_json::private::RawValue":"{\"n\":1}"}"#, false),
        (
            r#"{"a":[{"b":1,"$serde_json::private::RawValue":"1"}]}"#,
            false,
        ),
        (r#"{ "$serde_json::private::Number" : "1"}"#, false),
        (r#"{"\u0024serde_json::private::RawValue":"1"}"#, false),
        (r#"{"t":"$serde_json::private::RawValue"}"#, true),
        (
            r#"{"t":"{\"$serde_json::private::RawValue\":\"{\\\"a\\\":1}\"}"}"#,
            true,
        ),
        (r#"["$serde_json::private::RawValue",":"]"#, true),
        (r#"{"a":1,"a":2"#, true),
        ("some words", true),
        (r#"{"a":1} x"#, true),
        (r#"{"a":1}"#, true),
    ];
    let mut wrong = Vec::new();
    for (case, kept) in cases {
        for dir in [Up, Down] {
            let (sends, peer) = match dir {
                Up => (vec![text(case)], peer()),
                Down => (vec![], vec![Ok(text(case)), Ok(Frame::Close(None))]),
            };
            let (mut cell, live) = Cell::recording(peer).await;
            cell.links = cell.cassette.links(ANY, live.clone());
            let (sent, read, _) = cell.links.drive(talk(cell.links.clone(), sends)).await;
            let forwarded = lock(&live.forwarded).contains(&text(case));
            let Cell {
                dir: at, cassette, ..
            } = cell;
            let finished = cassette.try_finish().await;
            let recorded = finished.is_ok() && written(at.path()).contains(case);
            let limit = written(at.path()).contains("refused by json limit");
            let passed = match dir {
                Up => sent == [kept] && forwarded == kept,
                Down => read.contains(&text(case)),
            };
            if !passed || recorded != kept || limit == kept {
                wrong.push(format!("{dir:?} {case}: {sent:?} {forwarded} {finished:?}"));
            }
        }
        // A close reason is held as a message's text is.
        let reason = case.to_owned();
        let close = Frame::Close(Some(CloseFrame { code: 1000, reason }));
        let (mut cell, live) = Cell::recording(peer()).await;
        cell.links = cell.cassette.links(ANY, live.clone());
        let (sent, ..) = cell
            .links
            .drive(talk(cell.links.clone(), vec![close]))
            .await;
        let Cell {
            dir: at, cassette, ..
        } = cell;
        let finished = cassette.try_finish().await;
        if sent != [kept] || (finished.is_ok() && written(at.path()).contains(case)) != kept {
            wrong.push(format!("close {case}: {sent:?} {finished:?}"));
        }
        let tape = [(Down, 0, "open"), (Up, 10, case), (Down, 20, "close")];
        let closed = format!("close:1000:{case}");
        let closing = [(Down, 0, "open"), (Up, 10, &*closed), (Down, 20, "close")];
        // A tape holds no document recording refuses, as a message or as a close reason.
        for (tape, held) in [(&tape, "check"), (&closing, "check close")] {
            let checked = Link {
                v: FORMAT,
                dial: Dial::Accepted {
                    tape: tape.iter().map(entry).collect(),
                },
            }
            .check();
            if checked.is_ok() != kept {
                wrong.push(format!("{held} {case}: {checked:?}"));
            }
        }
        if !kept {
            continue;
        }
        let mut cell = Cell::tape(&tape).await;
        cell.links = cell.cassette.links(ANY, Live::default());
        let talked = talk(cell.links.clone(), vec![text(case)]);
        let sent = cell.links.try_drive(talked).await.map(|talked| talked.0);
        let finished = cell.cassette.try_finish().await;
        if (sent.as_ref().ok() == Some(&vec![true]) && finished.is_ok()) != kept {
            wrong.push(format!("replay {case}: {sent:?} {finished:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A burst of `down` entries is replayed in work that grows with its length,
/// counted in the entries the player looks at.
#[test]
fn the_player_reads_a_burst_in_linear_work() {
    let work = |burst: usize| {
        let mut tape = vec![(Up, 0, ask(1))];
        tape.extend((0..burst).map(|_| (Down, 1, message("told"))));
        tape.push((Up, 2, "close".to_owned()));
        let tape = tape.iter().map(|(dir, us, what)| entry(&(*dir, *us, what)));
        let mut player = Player::new(0, tape.collect(), RULES, Scrubber::default());
        player::STEPS.set(0);
        let asked = player.send(&text(ask(1))).is_ok();
        let read = |_: &usize| {
            let due = matches!(player.due(), Due::At(..));
            player.release();
            due && matches!(player.take(), Ok(Some(_)))
        };
        let read = (0..burst).filter(read).count();
        let closed = player.send(&Frame::Close(None)).is_ok();
        assert!(asked && closed && read == burst && player.unplayed().next().is_none());
        player::STEPS.get()
    };
    let (short, long) = (work(500), work(2_000));
    println!("500 entries: {short} steps; 2,000 entries: {long} steps");
    assert!(long <= 5 * short, "{short} steps, then {long}");
}

/// The handshake's header names are refused in a fixture that holds a link,
/// and are text like any other in one that holds none.
#[test]
fn a_handshake_header_name_is_refused_only_beside_a_link() {
    let link = Link {
        v: FORMAT,
        dial: Dial::Accepted {
            tape: WHOLE.iter().map(entry).collect(),
        },
    };
    let said = Some("the reply names Sec-WebSocket-Accept");
    // Once for the fixture, however many links it holds.
    for (link, refused) in [(None, 0), (Some(link), 1)] {
        let yaml = serialize_cassette_interactions(&[
            dialled(link.clone(), 200, said),
            dialled(link, 200, said),
        ]);
        let yaml = crate::http::scrub_cassette_contents(&yaml);
        let failures = cassette_safety_failures(std::path::Path::new("links.yaml"), &yaml);
        assert_eq!(failures.len(), refused, "{failures:?}");
    }
}

#[tokio::test]
async fn timed_out_accepted_dial_does_not_leak_active_player() {
    let tape = [
        (Down, 5_000, "open"),
        (Down, 5_100, &message("told")),
        (Down, 5_200, "close"),
    ];
    let cell = Cell::tape(&tape).await;
    let links = cell.links.clone();
    let result = cell
        .links
        .try_drive(async move {
            let timed_out = dial_within(&links, Some(Duration::from_micros(1_000))).await;
            assert!(timed_out.is_err());
            std::future::pending::<()>().await;
        })
        .await;
    assert!(
        matches!(
            result,
            Err(CassetteError::Link {
                fault: LinkFault::Stalled(None),
                ..
            })
        ),
        "{result:?}"
    );
    assert_eq!(cell.links.now(), Duration::from_micros(1_000));
    let _ = cell.cassette.try_finish().await;
}

#[test]
fn cancelled_player_stops_delivering_and_keeps_unplayed_entries() {
    let told = message("told");
    let tape = [
        (Down, 0, "open"),
        (Down, 10, told.as_str()),
        (Down, 20, "close"),
    ];
    let mut player = Player::new(
        0,
        tape.iter().map(entry).collect(),
        RULES,
        Scrubber::default(),
    );
    assert_eq!(player.due(), Due::At(0, 0));
    player.release();
    assert!(matches!(player.take(), Ok(Some(_))));

    player.cancel();
    assert_eq!(player.due(), Due::Done);
    assert_eq!(player.take(), Err(()));
    let unplayed: Vec<_> = player.unplayed().map(|place| place.entry).collect();
    assert_eq!(unplayed, vec![1, 2]);
}
