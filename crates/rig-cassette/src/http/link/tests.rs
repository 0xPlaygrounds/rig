//! Every replay rule and every refusal of the recorder, on tapes built by
//! hand and a scripted backend: no network.

use super::*;
use crate::http::{
    CassetteMode, CassetteRequest, CassetteSpec, ProviderCassette, RecordVia,
    cassette_safety_failures, serialize_cassette_interactions, try_parse_cassette_interactions,
};
use futures::{SinkExt, StreamExt};
use rig_core::session::Clock;
use serde_json::json;

use Dir::{Down, Up};

const ASK: Like = Like {
    pointer: "/type",
    values: &["ask"],
};
const DONE: Like = Like {
    pointer: "/type",
    values: &["done", "failed"],
};

/// A wire of four message kinds: an `ask` causes what follows it and needs
/// the last `done`, a `note` is independent, and a `strict` keeps listed fields only.
const RULES: LinkRules = LinkRules {
    before_send: |message| match message {
        Message::Json(ask) if ASK.is(ask) && ask.get("keep") != Some(&Value::Bool(false)) => {
            Err("keep")
        }
        _ => Ok(()),
    },
    classify: |dir, message| match message {
        Message::Json(json) => match json.get("type").and_then(Value::as_str) {
            Some("ask" | "note" | "told" | "done") => Ok(Layout::Whole),
            Some("strict") => Ok(Layout::Fields(&[
                ("/type", Kind::String),
                ("/list/*/n", Kind::Number),
            ])),
            _ => Err("kind"),
        },
        Message::Text(text) if *text == "plain" => Ok(Layout::Whole),
        Message::Text(_) => Err("kind"),
        Message::Close(Some((_, reason))) if reason.contains("refuse") => Err("close"),
        Message::Close(_) if dir == Up => Ok(Layout::Whole),
        Message::Close(_) => Ok(Layout::Fields(&[])),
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
    let mut entry = Entry {
        dir: *dir,
        us: *us,
        open: None,
        text: None,
        close: None,
    };
    match what.split(':').collect::<Vec<_>>().as_slice() {
        ["open"] => entry.open = Some(Open {}),
        ["close"] => entry.close = Some(Closed::default()),
        ["close", code, reason] => {
            let (code, reason) = (code.parse().ok(), Some((*reason).to_owned()));
            entry.close = Some(Closed { code, reason });
        }
        _ => entry.text = Some((*what).to_owned()),
    }
    entry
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
        let (fixture, attempts) = (dir.path().join("links.yaml"), dir.path().join("attempts"));
        let spec = CassetteSpec::new("links");
        let upstream = "https://upstream.invalid/v1";
        let cassette = ProviderCassette::try_start_with_attempts(
            RecordVia::Direct,
            "example",
            spec,
            upstream,
            mode,
            fixture,
            attempts,
        )
        .await?;
        let links = cassette.links(RULES, live);
        Ok(Self {
            dir,
            cassette,
            links,
        })
    }

    /// Replay a fixture of these interactions.
    async fn replaying(interactions: &[CassetteInteraction]) -> Self {
        let dir = assert_fs::TempDir::new().expect("scratch directory");
        let yaml = serialize_cassette_interactions(interactions);
        std::fs::write(dir.path().join("links.yaml"), yaml).expect("write fixture");
        Self::start(dir, CassetteMode::Replay, Live::default())
            .await
            .expect("replay starts")
    }

    /// Replay one accepted dial with this tape.
    async fn tape(entries: &[(Dir, u64, &str)]) -> Self {
        let tape = entries.iter().map(entry).collect();
        let link = Link {
            v: FORMAT,
            tape,
            rejected: false,
        };
        Self::replaying(&[dialled(Some(link), 101, None)]).await
    }

    /// Record against a peer that sends `frames` and then ends its stream.
    async fn recording(frames: Vec<Result<Frame>>) -> (Self, Live) {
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
                path => text.push_str(&std::fs::read_to_string(path).unwrap_or_default()),
            }
        }
    }
    text
}

/// A scripted backend: what the peer sends, what reached it, and whether it rejects the dial.
#[derive(Clone, Default)]
struct Live {
    frames: Arc<Mutex<Vec<Result<Frame>>>>,
    forwarded: Arc<Mutex<Vec<Frame>>>,
    dialled: Arc<Mutex<Vec<String>>>,
    rejects: bool,
}

impl WebSocketClientExt for Live {
    async fn connect(
        &self,
        request: Request<NoBody>,
        _options: ConnectOptions,
    ) -> Result<WebSocket> {
        lock(&self.dialled).push(request.uri().to_string());
        let mut headers = http::HeaderMap::new();
        headers.insert("x-request-id", http::HeaderValue::from_static("req_live"));
        headers.insert(
            "sec-websocket-accept",
            http::HeaderValue::from_static("accepted"),
        );
        if self.rejects {
            let refused = http::StatusCode::UNAUTHORIZED;
            return Err(Error::non_success_with_details(
                refused,
                headers,
                "no".to_owned(),
            ));
        }
        let forwarded = self.forwarded.clone();
        let sink = futures::sink::unfold(forwarded, |forwarded, frame| async move {
            lock(&forwarded).push(frame);
            Ok(forwarded)
        });
        let frames = std::mem::take(&mut *lock(&self.frames));
        let (status, stream) = (
            http::StatusCode::SWITCHING_PROTOCOLS,
            futures::stream::iter(frames),
        );
        Ok(WebSocket {
            status,
            headers,
            sink: Box::pin(sink),
            stream: Box::pin(stream),
        })
    }
}

const CANARY: &str = "sk-proj-canarycanarycanarycanarycanarycanarycanary";

async fn dial(links: &Links) -> Result<WebSocket> {
    let request = Request::get("ws://replay.invalid/v1/socket")
        .header("authorization", format!("Bearer {CANARY}"));
    links
        .sockets()
        .connect(
            request.body(NoBody).expect("request"),
            ConnectOptions::new(),
        )
        .await
}

fn text(text: impl Into<String>) -> Frame {
    Frame::Text(text.into())
}

/// Dial, send each of `sends` in turn, then read to the stream's end.
/// Returns how each send went, what was read, and the clock at each read.
async fn talk(links: Links, sends: Vec<Frame>) -> (Vec<bool>, Vec<Frame>, Vec<u64>) {
    let clock = links.clock();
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
/// stops at the first send that fails and otherwise reads to the end: how
/// each send went, and what the replay failed with.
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
    let changed = text(r#"{"type":"ask","n":2,"keep":false}"#);
    let (sent, fault) = fault(WHOLE, vec![(0, changed)]).await;
    assert_eq!(sent, [false]);
    let CassetteError::LinkMismatch {
        at,
        pointer,
        recorded,
        sent,
        ..
    } = fault
    else {
        panic!("{fault}")
    };
    assert_eq!((at.entry, at.dir, at.kind), (1, "up", "text"));
    assert_eq!(
        (pointer.as_str(), recorded.as_str(), sent.as_str()),
        ("/n", "1", "2")
    );

    // A duplicate key is never compared, whichever value a lenient parser would read.
    let twice = text(r#"{"type":"ask","n":1,"keep":true,"keep":false}"#);
    let (_, fault) = super::tests::fault(WHOLE, vec![(0, twice)]).await;
    assert!(
        matches!(fault, CassetteError::LinkMismatch { .. }),
        "{fault}"
    );

    let status = Frame::Close(Some(CloseFrame {
        code: 1000,
        reason: "done".to_owned(),
    }));
    let (sent, fault) = super::tests::fault(WHOLE, vec![(0, text(ask(1))), (2, status)]).await;
    assert_eq!(sent, [true, false]);
    assert!(
        matches!(&fault, CassetteError::LinkMismatch { at, .. } if at.entry == 4),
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
        (vec![(0, Frame::Binary("b".into()))], None),
    ];
    for (sends, entry) in cases {
        let binary = matches!(sends.first(), Some((_, Frame::Binary(_))));
        let (sent, fault) = fault(WHOLE, sends).await;
        assert_eq!(sent.last(), Some(&false), "{fault}");
        match fault {
            CassetteError::LinkUnexpected { next, .. } => {
                assert_eq!(next.map(|next| next.entry), entry)
            }
            CassetteError::LinkMismatch { at, .. } if binary => assert_eq!(at.entry, 1),
            fault => panic!("{fault}"),
        }
    }
}

#[tokio::test]
async fn an_event_is_delivered_only_after_the_sends_that_cause_it() {
    // The session reads before it asks: nothing can run, and the driver says which entry waits.
    let (_, fault) = fault(WHOLE, vec![(1, text(ask(1)))]).await;
    let CassetteError::LinkStalled { waits, why, .. } = &fault else {
        panic!("{fault}")
    };
    assert_eq!(
        waits.as_ref().map(|waits| (waits.entry, waits.kind)),
        Some((2, "text"))
    );
    assert!(why.contains("entry 1"), "{why}");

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
        matches!(fault, CassetteError::LinkUnexpected { .. }),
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
    let CassetteError::LinkEarly {
        at, needs, gap_us, ..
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
        matches!(&fault, CassetteError::LinkStalled { waits: Some(waits), .. } if waits.entry == 5),
        "{fault}"
    );

    let cell = Cell::tape(WHOLE).await;
    let links = cell.links.clone();
    let sent = cell.links.drive(async move {
        let mut socket = dial(&links).await.expect("the dial is accepted");
        socket.sink.send(text(ask(1))).await.is_ok()
    });
    assert!(sent.await);
    let CassetteError::LinkUnplayed { unplayed, .. } = cell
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
    let (links, clock) = (cell.links.clone(), cell.links.clock());
    let micros = |clock: &LinkClock| u64::try_from(clock.now().as_micros()).expect("microseconds");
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
        order.push((
            if matches!(raced, futures::future::Either::Right(_)) {
                "entry"
            } else {
                "timer"
            },
            micros(&clock),
        ));
        let raced = futures::future::select(
            Box::pin(clock.wait_until(Duration::from_secs(300))),
            Box::pin(second),
        )
        .await;
        order.push((
            if matches!(raced, futures::future::Either::Right(_)) {
                "second"
            } else {
                "later"
            },
            micros(&clock),
        ));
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
            ("second", 1_500),
            ("deadline", 300_000_000)
        ]
    );
    assert!(started.elapsed() < Duration::from_secs(5), "nothing sleeps");
    assert!(cell.cassette.try_finish().await.is_ok());
}

#[tokio::test]
async fn a_body_with_nothing_left_to_happen_stalls_and_a_poll_outside_the_driver_is_undriven() {
    let cell = Cell::tape(WHOLE).await;
    let stalled = cell.links.try_drive(std::future::pending::<()>()).await;
    assert!(
        matches!(
            &stalled,
            Err(CassetteError::LinkStalled { waits: None, .. })
        ),
        "{stalled:?}"
    );

    // A timer cannot fail: outside the driver it completes at once, and the fault is kept.
    cell.links
        .clock()
        .wait_until(Duration::from_secs(300))
        .await;
    let fault = cell
        .cassette
        .try_finish()
        .await
        .expect_err("the fault was kept");
    assert!(
        matches!(fault, CassetteError::LinkUndriven { .. }),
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
        matches!(fault, CassetteError::LinkUndriven { .. }),
        "{fault}"
    );
}

#[tokio::test]
async fn a_dial_matches_only_a_link_and_an_http_request_never_does() {
    let plain = dialled(None, 200, Some("plain"));
    let rejected = dialled(
        Some(Link {
            v: FORMAT,
            tape: Vec::new(),
            rejected: true,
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

    // A dial does not take a plain interaction of the same request line.
    let cell = Cell::replaying(&[plain]).await;
    let links = cell.links.clone();
    assert!(
        cell.links
            .drive(async move { dial(&links).await.is_err() })
            .await
    );
    assert_eq!(get_plain(&cell).await, 200);
    assert!(
        cell.cassette.try_finish().await.is_err(),
        "the refused dial is kept"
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
        tape: entries.iter().map(entry).collect(),
        rejected: false,
    };
    let mut two_keys = link(WHOLE);
    two_keys.tape[2].close = Some(Closed::default());
    let mut half_status = link(WHOLE);
    half_status.tape[5].close = Some(Closed {
        code: Some(1000),
        reason: None,
    });
    let refused = [
        Link {
            v: 2,
            ..link(WHOLE)
        },
        Link {
            rejected: true,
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
        two_keys,
        half_status,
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
    ];
    for (known, with_unknown) in unknown {
        let changed = yaml.replacen(known, with_unknown, 1);
        assert_ne!(changed, yaml, "{known}");
        let parsed = try_parse_cassette_interactions(std::path::Path::new("links.yaml"), &changed);
        assert!(
            matches!(parsed, Err(CassetteError::MalformedFixture { .. })),
            "{with_unknown}"
        );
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

fn peer() -> Vec<Result<Frame>> {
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
            Frame::Close(Some(CloseFrame {
                code: 1000,
                reason: "done".to_owned(),
            })),
        ]
    };
    let (cell, live) = Cell::recording(peer()).await;
    let links = cell.links.clone();
    let (sent, read, _) = cell.links.drive(talk(links, sends())).await;
    assert_eq!(
        (sent, read.len()),
        (vec![true, true, true], 4),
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
    let kinds: Vec<_> = link
        .tape
        .iter()
        .map(|entry| (entry.dir, entry.kind()))
        .collect();
    let expected = [
        (Down, "open"),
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
    assert!(link.tape.windows(2).all(|pair| pair[0].us <= pair[1].us));
    // An `up` close keeps its reason under these rules, and a `down` close does not.
    let reasons: Vec<_> = link
        .tape
        .iter()
        .filter_map(|entry| entry.close.clone()?.reason)
        .collect();
    assert_eq!(reasons, ["done", ""]);

    let cell = Cell::start(dir, CassetteMode::Replay, Live::default())
        .await
        .expect("replay starts");
    let links = cell.links.clone();
    let (sent, read, _) = cell.links.drive(talk(links, sends())).await;
    assert_eq!((sent, read.len()), (vec![true, true, true], 3));
    assert!(cell.cassette.try_finish().await.is_ok());
}

#[tokio::test]
async fn a_rejected_dial_is_recorded_as_the_refusal_it_was() {
    let (cell, _) = {
        let dir = assert_fs::TempDir::new().expect("scratch directory");
        let live = Live {
            rejects: true,
            ..Live::default()
        };
        (
            Cell::start(dir, CassetteMode::Record, live.clone())
                .await
                .expect("recording starts"),
            live,
        )
    };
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
    let recorded = try_parse_cassette_interactions(dir.path(), &yaml).expect("it parses");
    let then = recorded
        .first()
        .map(|dial| dial.then.clone())
        .expect("a dial");
    assert_eq!((then.status, then.body.as_deref()), (401, Some("no")));
    assert_eq!(
        then.link,
        Some(Link {
            v: FORMAT,
            tape: Vec::new(),
            rejected: true
        })
    );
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
    let status = |reason: &str| {
        Frame::Close(Some(CloseFrame {
            code: 1000,
            reason: reason.to_owned(),
        }))
    };
    // What the session sends after one kept message, what the peer sends, and the rule that refuses.
    let cases: Vec<(Vec<Frame>, Vec<Result<Frame>>, &str)> = vec![
        (
            vec![text(r#"{"type":"ask","keep":true,"keep":false}"#)],
            peer(),
            "duplicate key",
        ),
        (vec![text(r#"{"type":"ask","n":1}"#)], peer(), "keep"),
        (
            vec![text(r#"{"type":"ask","n":1,"keep":true}"#)],
            peer(),
            "keep",
        ),
        (vec![Frame::Binary("bytes".into())], peer(), "binary"),
        (vec![text(message("unheard-of"))], peer(), "kind"),
        (vec![text("not json")], peer(), "kind"),
        (vec![strict(json!({"extra": "field"}))], peer(), "layout"),
        (
            vec![strict(json!({"list": [{"n": "one"}]}))],
            peer(),
            "layout",
        ),
        (vec![status("refuse this")], peer(), "close"),
        (
            vec![],
            vec![Ok(text(message("unheard-of"))), Ok(Frame::Close(None))],
            "kind",
        ),
        (
            vec![],
            vec![Ok(Frame::Binary("bytes".into())), Ok(Frame::Close(None))],
            "binary",
        ),
        (
            vec![],
            vec![
                Ok(text(message("told"))),
                Err(Error::transient(std::io::Error::other("reset"))),
            ],
            "transport error",
        ),
        (
            vec![],
            vec![Ok(text(message("told")))],
            "exactly one `down` close",
        ),
    ];
    for (refused, peer, rule) in cases {
        let (cell, live) = Cell::recording(peer).await;
        let (links, upward) = (cell.links.clone(), !refused.is_empty());
        let sends: Vec<_> = [text(marked.clone())].into_iter().chain(refused).collect();
        let (sent, ..) = cell.links.drive(talk(links, sends)).await;
        // A message a rule refuses is not forwarded: only the kept one reached the peer.
        assert_eq!(
            sent,
            if upward {
                vec![true, false]
            } else {
                vec![true]
            },
            "{rule}"
        );
        assert_eq!(*lock(&live.forwarded), [text(marked.clone())], "{rule}");
        let Cell {
            dir,
            cassette,
            ..
        } = cell;
        let Err(CassetteError::RecordingRefused {
            refusals, kept_at, ..
        }) = cassette.try_finish().await
        else {
            panic!("the recording was accepted: {rule}")
        };
        assert!(
            refusals.iter().all(|refusal| !refusal.contains("marker")),
            "{refusals:?}"
        );
        assert!(kept_at.is_some(), "{rule}");
        let written = written(dir.path());
        assert!(written.contains(rule), "{rule}: {written}");
        assert!(
            written.contains("entry 1 up text")
                && !written.contains("marker")
                && !written.contains("canary"),
            "{rule}: {written}"
        );
    }

    // A layout's listed fields are kept, and a close reason outside its rule is written as ''.
    let (cell, _) = Cell::recording(peer()).await;
    let links = cell.links.clone();
    let (sent, ..) = cell
        .links
        .drive(talk(links, vec![strict(json!({})), Frame::Close(None)]))
        .await;
    assert_eq!(sent, [true, true]);
    assert!(cell.cassette.try_finish().await.is_ok());
}
