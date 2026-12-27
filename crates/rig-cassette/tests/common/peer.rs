//! A peer connection on a cassette: its data channel and its two tracks as
//! three links, each a socket of the cassette's. A cell dials them with
//! [`dial`] and gets the openings its sessions run on, recording or
//! replaying. [`Peers`] is the live side of a recording: it makes the real
//! connection and turns each of its links into a socket.
//!
//! A track's frames cross a socket as runs: one JSON message for up to
//! [`RUN`] frames, their audio decoded to PCM in a media field, so that a
//! tape holds each run's length and silence and no sound. A run read from
//! a track is all silence or holds none, and a frame that is nearly silent
//! is made silent before it is recorded: replay gives a session each frame
//! as silence or as sound, as the recording did.

use std::convert::Infallible;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, ready};
use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use futures::channel::mpsc;
use futures::future::BoxFuture;
use futures::{Sink, SinkExt, StreamExt};
use rig::ProviderError;
use rig::driver::{Opened, Opening};
use rig::error::ResponseFault;
use rig::http_client::{Error, NoBody, Request};
use rig::link::{Lane, Outgoing, Recv};
use rig::live::{Answer, LiveChannel, LiveLane};
use rig::rig_webrtc::g711::Law;
use rig::rig_webrtc::{
    Audio, Codec, Heard, Hush, Microphone, Publish, Sent, Speaker, Subscribe, Udp, WebRtc,
};
use rig::session::{Input, LinkSession, Machine, Tx};
use rig::ws_client::{ConnectOptions, Frame, WebSocket, WebSocketClientExt};
use rig_cassette::http::link::{Kind, Layout, Message};
use serde_json::{Value, json};

/// How many frames one message of a track holds at most.
pub const RUN: usize = 5;

/// The header a channel's dial is answered with: the id of the answer.
const ID: &str = "x-request-id";

/// The layout of a track's message, or `None` for any other message.
pub fn track_layout(message: &Message<'_>) -> Option<Layout> {
    let Message::Json(run) = message else {
        return None;
    };
    (run.get("codec").is_some() && run.get("type").is_none()).then_some(Layout::Fields(&[
        ("/codec", Kind::String),
        ("/frames", Kind::Number),
        ("/audio", Kind::Media),
        ("/gap", Kind::Bool),
    ]))
}

fn failed(what: impl std::fmt::Display) -> Error {
    Error::permanent(std::io::Error::other(what.to_string()))
}

/// A run of frames as one message. A frame with no sample louder than
/// `quiet` is written as digital silence, whatever its law's own silence
/// decodes to.
fn run(frames: &[Audio], quiet: u16) -> Option<Frame> {
    let first = frames.first()?;
    let (law, codec) = match first.codec {
        Codec::Pcmu => (Law::Mu, "pcmu"),
        Codec::Pcma => (Law::A, "pcma"),
        _ => return None,
    };
    let pcm = frames.iter().flat_map(|frame| {
        let samples = law.decode(&frame.data);
        let hushed = samples.iter().all(|at| at.unsigned_abs() <= quiet);
        let heard = move |at: i16| if hushed { 0 } else { at };
        samples.into_iter().map(heard)
    });
    let pcm: Vec<u8> = pcm.flat_map(i16::to_le_bytes).collect();
    let mut run = json!({"codec": codec, "frames": frames.len(), "audio": STANDARD.encode(pcm)});
    if frames.iter().any(|frame| frame.after_loss) {
        run["gap"] = Value::Bool(true);
    }
    Some(Frame::Text(run.to_string()))
}

/// The loudest sample of a frame that is recorded as silence. A machine
/// that tells silence by a threshold no higher than this hears in replay
/// what it heard live: replay's sound is louder.
const QUIET: u16 = 64;

/// Whether a frame is recorded as silence: it is of a G.711 codec and no
/// sample of it is louder than [`QUIET`].
fn silent(frame: &Audio) -> bool {
    let quiet = |at: &i16| at.unsigned_abs() <= QUIET;
    Law::of(frame.codec).is_some_and(|law| law.decode(&frame.data).iter().all(quiet))
}

/// The frames read from a track as runs: each call takes the next frame,
/// or `None` at the track's end, and gives a run that ended. A run is all
/// silence or holds none, so that a tape says of each frame whether it
/// sounded: a frame of the other kind ends the run before it.
fn heard() -> impl FnMut(Option<Audio>) -> Option<Frame> + Send {
    let mut held = Vec::<Audio>::new();
    move |frame: Option<Audio>| {
        let turns = match (&frame, held.last()) {
            (Some(frame), Some(last)) => silent(frame) != silent(last),
            _ => false,
        };
        let whole = frame.is_none() || turns || held.len() + 1 >= RUN;
        let before = turns.then(|| std::mem::take(&mut held));
        held.extend(frame);
        let ended = match before {
            Some(before) => before,
            None if whole => std::mem::take(&mut held),
            None => return None,
        };
        run(&ended, QUIET)
    }
}

/// The frames of a run, numbered in time from `time`.
fn frames(text: &str, time: &mut u64) -> Result<Vec<Audio>, Error> {
    let run: Value = serde_json::from_str(text).map_err(failed)?;
    let (law, codec) = match run.get("codec").and_then(Value::as_str) {
        Some("pcmu") => (Law::Mu, Codec::Pcmu),
        Some("pcma") => (Law::A, Codec::Pcma),
        _ => return Err(failed("a run of no G.711 codec")),
    };
    let audio = run.get("audio").and_then(Value::as_str).unwrap_or_default();
    let pcm = STANDARD.decode(audio).map_err(failed)?;
    let count = run.get("frames").and_then(Value::as_u64);
    let count = count.filter(|count| (1..=RUN as u64).contains(count));
    let count = count.ok_or_else(|| failed("a run of no frame, or of too many"))? as usize;
    if pcm.len() % 2 != 0 || pcm.len() / 2 < count {
        return Err(failed("a run that does not hold the frames it says"));
    }
    let pcm: Vec<i16> = pcm
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    let end = time.checked_add(pcm.len() as u64);
    end.ok_or_else(|| failed("a track's time ran out"))?;
    let gap = run.get("gap") == Some(&Value::Bool(true));
    // Every sample, in as many frames as the run says.
    let frames = (0..count).map(|at| {
        let cut = |at: usize| at * pcm.len() / count;
        let samples = pcm.get(cut(at)..cut(at + 1)).unwrap_or_default();
        let mut frame = Audio::new(codec, *time, law.encode(samples));
        frame.after_loss = gap && at == 0;
        *time += samples.len() as u64;
        frame
    });
    Ok(frames.collect())
}

/// The three links of a peer connection, and the id its answer came with.
pub struct Call {
    pub channel: Opening<String, String, LiveLane>,
    pub publish: Opening<Infallible, Audio, Sent>,
    pub subscribe: Opening<Audio, Infallible, Heard>,
    pub id: Option<String>,
}

/// Dial a peer connection through `backend`, the cassette's sockets: the
/// channel with `offer`, the request line of the offer exchange, and each
/// track with a `GET` of that path that names it, under the offer's headers.
pub async fn dial(
    backend: &impl WebSocketClientExt,
    offer: Request<NoBody>,
) -> Result<Call, Error> {
    // A track's dial carries the offer's headers: a cassette's policy asks them of every request.
    let track = |name: &str| {
        let uri = format!("{}?track={name}", offer.uri());
        let mut request = Request::new(NoBody);
        *request.uri_mut() = uri.parse().map_err(failed)?;
        request.headers_mut().clone_from(offer.headers());
        Ok::<_, Error>(request)
    };
    let (up, down) = (track("up")?, track("down")?);
    let options = ConnectOptions::default;
    let channel = backend.connect(offer, options()).await?;
    let id = channel.headers.get(ID).and_then(|id| id.to_str().ok());
    let id = id.map(str::to_owned);
    let publish = backend.connect(up, options()).await?;
    let subscribe = backend.connect(down, options()).await?;
    let sent = Runs {
        sink: publish.sink,
        run: Vec::new(),
    };
    let ended = publish.stream.filter_map(|frame| async move {
        match frame {
            Ok(Frame::Close(_)) => Some(Ok(Recv::Closed(None))),
            Ok(_) => None,
            Err(error) => Some(Err(ProviderError::from_transport_error(error))),
        }
    });
    let mut time = 0;
    let heard = subscribe.stream.flat_map(move |frame| {
        let read = match frame {
            Ok(Frame::Text(text)) => frames(&text, &mut time).map(|frames| {
                frames
                    .into_iter()
                    .map(|frame| Recv::Frame(Heard::MAIN, frame))
                    .collect()
            }),
            Ok(Frame::Close(_)) => Ok(vec![Recv::Closed(None)]),
            Ok(_) => Ok(Vec::new()),
            Err(error) => Err(error),
        };
        let read = match read {
            Ok(read) => read.into_iter().map(Ok).collect(),
            Err(error) => vec![Err(ProviderError::from_transport_error(error))],
        };
        futures::stream::iter(read)
    });
    // A subscribed track sends nothing: its sink only closes.
    let silent = subscribe
        .sink
        .sink_map_err(ProviderError::from_transport_error);
    let silent = silent.with(|out: Outgoing<Infallible>| async move {
        match out {
            Outgoing::Frame(never) => match never {},
            Outgoing::Ping(bytes) => Ok(Frame::Ping(bytes)),
            Outgoing::Close(_) => Ok(Frame::Close(None)),
        }
    });
    Ok(Call {
        channel: Opening::ready(rig::link::socket::opened(channel)),
        publish: Opening::ready(Opened::duplex(sent, ended)),
        subscribe: Opening::ready(Opened::duplex(silent, heard)),
        id,
    })
}

#[cfg(test)]
#[path = "peer/tests.rs"]
mod tests;

/// A published track's sink: frames go out as whole runs.
struct Runs {
    sink: Pin<Box<dyn Sink<Frame, Error = Error> + Send>>,
    run: Vec<Audio>,
}

impl Sink<Outgoing<Audio>> for Runs {
    type Error = ProviderError;

    fn poll_ready(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<std::result::Result<(), ProviderError>> {
        let ready = self.sink.as_mut().poll_ready(cx);
        ready.map_err(ProviderError::from_transport_error)
    }

    fn start_send(
        mut self: Pin<&mut Self>,
        out: Outgoing<Audio>,
    ) -> std::result::Result<(), ProviderError> {
        if let Outgoing::Frame(frame) = out {
            self.run.push(frame);
        }
        if self.run.len() < RUN {
            return Ok(());
        }
        // What this side sends is recorded as it is.
        let whole = run(&std::mem::take(&mut self.run), 0);
        let whole = whole.ok_or_else(|| {
            ProviderError::response(ResponseFault::Malformed, "a frame of no G.711 codec")
        })?;
        let sent = self.sink.as_mut().start_send(whole);
        sent.map_err(ProviderError::from_transport_error)
    }

    fn poll_flush(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<std::result::Result<(), ProviderError>> {
        let flushed = self.sink.as_mut().poll_flush(cx);
        flushed.map_err(ProviderError::from_transport_error)
    }

    /// A run that is not whole is not sent: a cell hands over whole runs.
    fn poll_close(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<std::result::Result<(), ProviderError>> {
        let closed = ready!(self.sink.as_mut().poll_close(cx));
        Poll::Ready(closed.map_err(ProviderError::from_transport_error))
    }
}

/// The machine of a real data channel behind a socket: text both ways.
struct Pipe;

impl Machine for Pipe {
    type Link = LiveChannel;
    type Command = Option<String>;
    type Event = String;

    fn step(
        &mut self,
        _: Duration,
        input: Input<Option<String>, LiveChannel>,
        out: &mut Tx<LiveChannel, String>,
    ) -> std::result::Result<ControlFlow<()>, ProviderError> {
        match input {
            Input::Frame(_, text) => out.emit(text)?,
            Input::Command(Some(text)) => out.send(LiveLane::Control, text)?,
            Input::Command(None) => out.close(None),
            Input::Closed(_) => return Ok(ControlFlow::Break(())),
            Input::Failed(error) => return Err(error),
            _ => {}
        }
        Ok(ControlFlow::Continue(()))
    }
}

/// The live side of a recording: the provider's sockets, and a peer
/// connection whose offer goes through `exchange`. Replay never calls it.
#[derive(Clone)]
pub struct Peers<W> {
    sockets: W,
    label: &'static str,
    exchange: Arc<
        dyn Fn(String) -> BoxFuture<'static, std::result::Result<Answer, ProviderError>>
            + Send
            + Sync,
    >,
    tracks: Arc<Mutex<(Option<Publish>, Option<Subscribe>)>>,
}

impl<W> Peers<W> {
    /// `exchange` posts an offer to the real origin and returns the answer:
    /// nothing of either reaches the recorder but the answer's id.
    pub fn new(
        sockets: W,
        label: &'static str,
        exchange: impl Fn(String) -> BoxFuture<'static, std::result::Result<Answer, ProviderError>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        let (exchange, tracks) = (Arc::new(exchange), Arc::default());
        Self {
            sockets,
            label,
            exchange,
            tracks,
        }
    }
}

/// A real link as a socket: a task turns `session`, sends down what `down`
/// makes of its events, and gives it what `up` makes of each frame sent.
/// The link's end, and this side's close, are answered with a close.
fn socket<M: Machine + Send + 'static>(
    mut session: LinkSession<M>,
    mut down: impl FnMut(Option<M::Event>) -> Option<Frame> + Send + 'static,
    mut up: impl FnMut(Frame) -> Result<Vec<M::Command>, Error> + Send + 'static,
    headers: http::HeaderMap,
) -> WebSocket
where
    M::Event: Send,
    M::Command: Send,
    LinkSession<M>: Send,
{
    let (to_task, mut sent) = mpsc::unbounded::<Frame>();
    let (to_cell, read) = mpsc::unbounded::<Result<Frame, Error>>();
    tokio::spawn(async move {
        let clock = Instant::now();
        let ended = loop {
            let turned = tokio::select! {
                turned = session.turn(&clock) => Some(turned),
                frame = sent.next() => match frame.map(&mut up) {
                    Some(Ok(commands)) => {
                        let now = clock.elapsed();
                        let asked = commands.into_iter().try_for_each(|command| session.command(now, command).map(drop));
                        asked.err().map(Err)
                    }
                    Some(Err(error)) => break Some(Err(error)),
                    // The cell let go of its sink: the link is closed in order below.
                    None => break None,
                },
            };
            while let Some(event) = session.event() {
                if let Some(frame) = down(Some(event)) {
                    let _gone = to_cell.unbounded_send(Ok(frame));
                }
            }
            match turned {
                Some(Ok(ControlFlow::Break(()))) => break Some(Ok(())),
                Some(Err(error)) => break Some(Err(failed(error))),
                Some(Ok(ControlFlow::Continue(()))) | None => {}
            }
        };
        let ended = match ended {
            Some(ended) => ended,
            None => session.close(&clock).await.map(drop).map_err(failed),
        };
        // What a run still held goes before the close.
        let last = down(None).map(Ok).into_iter();
        let close = ended.map(|()| Frame::Close(None));
        for frame in last.chain([close]) {
            let _gone = to_cell.unbounded_send(frame);
        }
    });
    WebSocket {
        status: http::StatusCode::OK,
        headers,
        sink: Box::pin(to_task.sink_map_err(failed)),
        stream: Box::pin(read),
    }
}

impl<W: WebSocketClientExt> WebSocketClientExt for Peers<W> {
    async fn connect(
        &self,
        request: Request<NoBody>,
        options: ConnectOptions,
    ) -> Result<WebSocket, Error> {
        let track = request
            .uri()
            .query()
            .and_then(|query| query.strip_prefix("track="));
        let twice = || failed("a track dialled before its channel, or twice");
        match (track, request.method() == http::Method::POST) {
            (Some("up"), _) => {
                let publish = self
                    .tracks
                    .lock()
                    .expect("the tracks")
                    .0
                    .take()
                    .ok_or_else(twice)?;
                let session = LinkSession::new(Microphone, publish.opening());
                let mut time = 0;
                let up = move |frame| match frame {
                    Frame::Text(text) => frames(&text, &mut time),
                    _ => Err(failed("a published track takes runs only")),
                };
                Ok(socket(session, |_| None, up, http::HeaderMap::new()))
            }
            (Some(_), _) => {
                let subscribe = self
                    .tracks
                    .lock()
                    .expect("the tracks")
                    .1
                    .take()
                    .ok_or_else(twice)?;
                let session = LinkSession::new(Speaker::default(), subscribe.opening());
                let up = |_| Ok(Vec::<Hush>::new());
                Ok(socket(session, heard(), up, http::HeaderMap::new()))
            }
            (None, true) => {
                let edge =
                    WebRtc::new(Udp::bind().map_err(failed)?, Instant::now()).label(self.label);
                let (exchange, mut id) = (self.exchange.clone(), None);
                let dialled = edge.dial(async |offer| {
                    let answer = exchange(offer).await?;
                    id.clone_from(&answer.id);
                    Ok(answer)
                });
                let connection = dialled.await.map_err(failed)?;
                *self.tracks.lock().expect("the tracks") =
                    (Some(connection.publish), Some(connection.subscribe));
                let session = LinkSession::new(Pipe, connection.channel.opening::<LiveLane>());
                let up = |frame| match frame {
                    Frame::Text(text) => Ok(vec![Some(text)]),
                    Frame::Close(None) => Ok(vec![None]),
                    _ => Err(failed(
                        "a data channel takes text and a close with no status",
                    )),
                };
                let mut headers = http::HeaderMap::new();
                if let Some(id) = id.and_then(|id| http::HeaderValue::from_str(&id).ok()) {
                    headers.insert(ID, id);
                }
                Ok(socket(session, |text| text.map(Frame::Text), up, headers))
            }
            (None, false) => self.sockets.connect(request, options).await,
        }
    }
}
