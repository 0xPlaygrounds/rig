use super::*;
use crate::http_client::{Error as HttpError, ResponseBody};
use crate::kit::call::{Asked, Timeline, Verdict};
use crate::kit::{Manual, Memory};
use crate::link::Recv;
use crate::session::{Clock, LinkSession};
use crate::wasm_compat::WasmCompatSend;
use http::Response;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::task::Poll;

/// A voice machine on a folded memory link that opened: one socket.
pub(crate) struct Bench<M: LiveMachine> {
    pub(crate) session: LinkSession<M>,
    pub(crate) link: Memory<M::Link>,
    pub(crate) clock: Manual,
    /// What the session told and the test has not read.
    unread: VecDeque<LiveEvent<M::NativeEvent>>,
    call: Judged,
}

/// The timeline of a bench's session. Every law of a call is held against it at
/// the end of its test.
#[derive(Default)]
struct Judged {
    call: Timeline,
    /// Why the laws do not apply to the test's session.
    lawless: Option<&'static str>,
}

impl Drop for Judged {
    fn drop(&mut self) {
        if std::thread::panicking() || self.lawless.is_some() {
            return;
        }
        for (law, verdict) in self.call.judge() {
            let broken = matches!(&verdict, Verdict::Broken(..));
            assert!(
                !broken,
                "{}: {}\n{verdict:?}\n{:#?}",
                law.id, law.says, self.call
            );
        }
    }
}

impl<M: LiveMachine> Bench<M>
where
    M::Link: LiveWire,
    M::NativeEvent: Clone,
    M::NativeControl: std::fmt::Debug,
{
    /// A session whose link opened, before its first turn.
    pub(crate) fn unopened(machine: M) -> Self {
        let (link, clock) = (Memory::default(), Manual::default());
        let session = LinkSession::from_opened(machine, link.folded());
        Self::on(session, link, clock)
    }

    /// `session`, which runs on `link` by `clock`.
    pub(crate) fn on(session: LinkSession<M>, link: Memory<M::Link>, clock: Manual) -> Self {
        Self {
            session,
            link,
            clock,
            unread: VecDeque::new(),
            call: Judged::default(),
        }
    }

    pub(crate) fn open(machine: M) -> Self {
        let mut bench = Self::unopened(machine);
        assert!(matches!(
            bench.turn(),
            Poll::Ready(Ok(ControlFlow::Continue(())))
        ));
        bench
    }

    /// One poll of a turn: it never waits.
    pub(crate) fn turn(&mut self) -> Poll<Result<ControlFlow<()>, ProviderError>> {
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        let turned = self.session.poll_turn(&mut cx, &self.clock);
        self.hear();
        match &turned {
            Poll::Ready(Ok(ControlFlow::Break(()))) => self.call.call.over(self.clock.now(), None),
            Poll::Ready(Err(error)) => {
                let error = error.to_string();
                self.call.call.over(self.clock.now(), Some(error));
            }
            _ => {}
        }
        turned
    }

    /// This bench for a session no real call could be, and `why` it could not.
    pub(crate) fn lawless(mut self, why: &'static str) -> Self {
        self.call.lawless = Some(why);
        self
    }

    /// Take what the session told onto the timeline. A lawless session keeps it.
    fn hear(&mut self) {
        while self.call.lawless.is_none()
            && let Some(event) = self.session.event()
        {
            let now = self.clock.now();
            self.call.call.told(now, event.clone().into_common());
            self.unread.push_back(event);
        }
    }

    /// Deliver each of `events` and turn the session once for it.
    pub(crate) fn read(&mut self, events: impl IntoIterator<Item = Value>) {
        for event in events {
            let frame = Recv::Frame(LiveLane::Control, event.to_string());
            self.link.script().inbound.push_back(frame);
            let turn = self.turn();
            assert!(
                matches!(turn, Poll::Ready(Ok(ControlFlow::Continue(())))),
                "{event}: {turn:?}"
            );
        }
    }

    /// Send a media input at the clock's time, then turn so queued frames go.
    pub(crate) fn media(&mut self, media: LiveMedia) {
        self.hear();
        if let LiveMedia::Activity(activity) = &media {
            self.call.call.marked(self.clock.now(), *activity);
        }
        let asked = self.session.media(self.clock.now(), media);
        assert!(matches!(asked, Ok(ControlFlow::Continue(()))), "{asked:?}");
        let _handed_over = self.turn();
    }

    /// Send a control command at the clock's time, then turn so queued frames go.
    pub(crate) fn control(&mut self, control: LiveControl<M::NativeControl>) -> CommandId {
        self.hear();
        let what = Asked::of(&control);
        let asked = self.session.control(self.clock.now(), control);
        let Ok(ControlFlow::Continue(id)) = asked else {
            panic!("expected control command to continue: {asked:?}");
        };
        self.call.call.asked(self.clock.now(), id, what);
        let _handed_over = self.turn();
        id
    }

    /// Send a provider-specific native control command at the clock's time, then turn.
    pub(crate) fn native(&mut self, control: M::NativeControl) -> CommandId {
        self.control(LiveControl::Native(control))
    }

    /// Turn until nothing is queued for the link.
    pub(crate) fn drain(&mut self) {
        let queued =
            |stats: crate::session::LinkStats| stats.pending_reliable + stats.pending_expirable;
        while queued(self.session.stats()) > 0 {
            let _pending = self.turn();
        }
    }

    /// The events emitted since the last call.
    pub(crate) fn told(&mut self) -> Vec<LiveEvent<M::NativeEvent>> {
        self.hear();
        let rest = std::iter::from_fn(|| self.session.event());
        self.unread.drain(..).chain(rest).collect()
    }

    /// Whether `call` takes a result after `end` is read: a frame goes, or the
    /// call is unknown. Reply 1 is cut before `end` if `cuts` has 1, after if 2.
    pub(crate) fn owed(&mut self, call: &str, end: Vec<Value>, cuts: u8) -> bool {
        let (played, output) = (Duration::ZERO, "{}".to_owned());
        let cut = |bit| (cuts & bit != 0).then_some(LiveControl::Cut { reply: 1, played });
        cut(1).into_iter().for_each(|cut| {
            let _ = self.control(cut);
        });
        self.read(end);
        cut(2).into_iter().for_each(|cut| {
            let _ = self.control(cut);
        });
        let (sent, call) = (self.sent().len(), call.to_owned());
        let id = self.control(LiveControl::ToolResult {
            reply: 1,
            call: call.clone(),
            output,
        });
        let told = self.told();
        let mut ends = told.iter().filter_map(|ev| match ev {
            LiveEvent::ToolCallEnded {
                reply: 1,
                call: ended,
                end,
            } if ended == &call => Some(end),
            _ => None,
        });
        let end = ends.next().expect("each announced call ends");
        assert!(ends.next().is_none(), "no duplicate terminal");
        assert_eq!(end == &CallEnd::Queued, self.sent().len() > sent);
        let expected_err = LiveError::UnknownCall(call);
        let saw_unknown = told.into_iter().any(|ev| {
            matches!(ev, LiveEvent::Refused { command, error } if command == id && error == expected_err)
        });
        assert_eq!(saw_unknown, self.sent().len() == sent);
        self.sent().len() > sent
    }

    /// Every frame the link took, in hand-over order.
    pub(crate) fn sent(&self) -> Vec<Value> {
        let sent = self.link.script().sent.clone();
        let parsed = sent
            .into_iter()
            .map(|(_, frame)| serde_json::from_str(&frame));
        parsed
            .collect::<Result<_, _>>()
            .expect("every frame is JSON")
    }
}

/// An HTTP client that gives every request one reply: its status, its
/// `location` and its body.
#[derive(Clone, Copy)]
pub(crate) struct Replying(
    pub(crate) u16,
    pub(crate) &'static str,
    pub(crate) &'static str,
);

thread_local! {
    /// The last request a [`Replying`] was sent on this thread: its method
    /// and URI, its content type, and its JSON body or its form's text parts.
    pub(crate) static ASKED: std::cell::RefCell<(String, String, Value)> = Default::default();
}

fn asked<T>(request: &Request<T>, body: Value) {
    let line = format!("{} {}", request.method(), request.uri());
    let kind = request.headers().get(http::header::CONTENT_TYPE);
    let kind = kind.and_then(|kind| kind.to_str().ok()).unwrap_or_default();
    ASKED.set((line, kind.to_owned(), body));
}

impl Replying {
    fn reply(self) -> std::future::Ready<Result<Response<ResponseBody>, HttpError>> {
        let body = bytes::Bytes::from_static(self.2.as_bytes());
        let reply = Response::builder()
            .status(self.0)
            .header(http::header::LOCATION, self.1);
        std::future::ready(reply.body(ResponseBody::Complete(body)).map_err(Into::into))
    }
}

impl crate::http_client::HttpClientExt for Replying {
    fn send(
        &self,
        sent: Request<crate::http_client::RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, HttpError>> + WasmCompatSend + 'static
    {
        let text = |part: &crate::http_client::multipart::Part| match part.content() {
            crate::http_client::multipart::PartContent::Text(text) => text.clone().into(),
            crate::http_client::multipart::PartContent::Binary(_) => Value::Null,
        };
        let body = match sent.body() {
            crate::http_client::RequestBody::Bytes(bytes) => {
                serde_json::from_slice(bytes).unwrap_or_default()
            }
            crate::http_client::RequestBody::Multipart(form) => {
                let parts = form.parts().iter();
                Value::Object(
                    parts
                        .map(|part| (part.name().to_owned(), text(part)))
                        .collect(),
                )
            }
        };
        asked(&sent, body);
        self.reply()
    }
}

/// The audio chunks among `events`: reply, position in milliseconds, bytes.
pub(crate) fn audio<E>(events: &[LiveEvent<E>]) -> Vec<(u64, u128, usize)> {
    let chunks = events.iter().filter_map(|event| match event {
        LiveEvent::Audio(chunk) => Some((chunk.reply, chunk.at.as_millis(), chunk.data.len())),
        _ => None,
    });
    chunks.collect()
}

/// How `reply` ended as it is ended now with no status of its own, if this ended it.
fn end(replies: &mut Replies, reply: u64) -> Option<ReplyStatus> {
    let event: LiveEvent = replies.end(reply, ReplyStatus::Completed, ReplyEndReason::Provider)?;
    match event {
        LiveEvent::ReplyEnded { status, .. } => Some(status),
        other => panic!("{other:?}"),
    }
}

/// Cut `reply` at `played`, telling a failed queue from a refusal.
fn cut(
    replies: &mut Replies,
    reply: u64,
    played: Duration,
    out: &mut Tx<LiveSocket, LiveEvent>,
) -> Result<Option<Vec<(String, u64, Duration)>>, LiveError> {
    replies.cut(reply, played, out).map_err(|stop| match stop {
        Stop::Refused(error) => error,
        Stop::Failed(_) => LiveError::abnormal("queue failed"),
    })
}

/// Send the next result, or fail to: its call and whether it was the last.
fn due(
    replies: &mut Replies,
    out: &mut Tx<LiveSocket, LiveEvent>,
    works: bool,
) -> Result<Option<(String, bool)>, String> {
    let next = replies.due(replies::Reply::has_ended).into_iter().next();
    let Some((reply, call, _)) = next else {
        return Ok(None);
    };
    if !works {
        return Err(ProviderError::Truncated.to_string());
    }
    replies
        .queued(&call, out)
        .map_err(|error| error.to_string())?;
    let last = !replies.has_waiting_calls(reply);
    Ok(Some((call, last)))
}

/// Whether the call `id` of `reply` is announced, as that reply's, or `None` for too many.
fn call(replies: &mut Replies, reply: u64, id: &str, name: &str) -> Option<bool> {
    let announced: Option<LiveEvent> = replies
        .announce(reply, id, Caller::Client(name), "{}".into())
        .ok()?;
    let call = LiveEvent::ToolCall {
        reply,
        call: id.into(),
        name: name.into(),
        arguments: "{}".into(),
    };
    assert!(announced.iter().all(|announced| *announced == call));
    Some(announced.is_some())
}

fn caption(
    tracker: &mut UtteranceTracker,
    now: Duration,
    at: TrackAt,
    words: &str,
) -> Vec<LiveEvent> {
    let mut out = Tx::<LiveSocket, LiveEvent>::default();
    let spoken = |_: &mut _| crate::live::FilteredFragment {
        text: words.into(),
        spoken: true,
        ..Default::default()
    };
    let heard = tracker.on_caption(now, at, &mut out, spoken);
    assert_eq!(heard.expect("a caption").text, words);
    std::iter::from_fn(|| out.take()).collect()
}

fn mark(
    tracker: &mut UtteranceTracker,
    now: Duration,
    at: TrackAt,
    activity: Activity,
) -> Option<(String, UtteranceClose)> {
    tracker.on_activity(at, activity);
    tracker.pass_marks(now, at)
}

#[test]
fn utterance_deadline_wins_a_tie_before_the_next_caption() {
    let due = Duration::from_secs(1);
    let mut tracker = UtteranceTracker::new(Utterances {
        quiet: due,
        deadline_after_end: due,
        admission: CaptionAdmission::Heard { after_end: due },
        ..Utterances::default()
    });
    let start = TrackAt(Duration::ZERO);
    mark(&mut tracker, Duration::ZERO, start, Activity::Ended);
    caption(&mut tracker, Duration::ZERO, start, "first");
    assert_eq!(tracker.next_deadline(), Some(due));
    let next = caption(&mut tracker, due, TrackAt(due), "second");
    assert_eq!(
        next,
        [LiveEvent::PersonSaid {
            text: "first".into(),
            why: UtteranceClose::Deadline
        }]
    );
    assert_eq!(tracker.next_deadline(), Some(due + due));
}

#[test]
fn audio_is_placed_in_its_own_reply_and_a_cut_reply_is_held_back() {
    let mut out = Tx::<LiveSocket, LiveEvent>::default();
    let mut replies = Replies::new(AudioFormat::PCM_24K);
    let first = replies.named("a", false).expect("room");
    let second = replies.named("b", false).expect("room");
    assert_eq!((first, second), (Some(1), Some(2)));
    assert_eq!(
        replies.named("a", false).ok(),
        Some(None),
        "a reply begins once"
    );
    assert_eq!(
        (replies.named("", false).ok(), replies.of("")),
        (Some(None), None),
        "no name is no reply's"
    );
    let place = |replies: &mut Replies, reply, item| {
        let chunk = replies.audio(Some(reply), Some((item, 0)), vec![1; 4_800].into());
        chunk.map(|chunk| (chunk.reply, chunk.at.as_millis()))
    };
    // A chunk of the first reply that comes after the second began is still the first's.
    assert_eq!(place(&mut replies, 1, "i"), Some((1, 0)));
    assert_eq!(place(&mut replies, 2, "k"), Some((2, 0)));
    assert_eq!(place(&mut replies, 1, "j"), Some((1, 100)));
    assert_eq!(
        (replies.of("a"), replies.of("b"), replies.of("c")),
        (Some(1), Some(2), None)
    );

    // Cut 150 ms in: the first part was heard whole, the second for 50 ms.
    let heard = Duration::from_millis(150);
    let unheard = vec![("j".to_owned(), 0, Duration::from_millis(50))];
    assert_eq!(cut(&mut replies, 1, heard, &mut out), Ok(Some(unheard)));
    assert_eq!(
        cut(&mut replies, 1, heard, &mut out),
        Ok(None),
        "a reply is cut once"
    );
    assert_eq!(replies.saying("a"), Some(1), "cut, it is still said");
    assert_eq!(
        cut(&mut replies, 9, heard, &mut out),
        Err(LiveError::UnknownReply(9))
    );
    let confirmed = |replies: &Replies, item| replies.truncated(item, 0, Duration::from_millis(50));
    assert_eq!(confirmed(&replies, "j"), Some((1, heard)));
    assert_eq!(confirmed(&replies, "k"), None, "that reply was not cut");
    assert_eq!(place(&mut replies, 1, "j"), None);
    assert_eq!(place(&mut replies, 2, "k"), Some((2, 100)));
    assert_eq!(
        (replies.open(), end(&mut replies, 2), end(&mut replies, 2)),
        (Some(2), Some(ReplyStatus::Completed), None)
    );
    assert_eq!((replies.open(), replies.saying("b")), (None, None));
    assert_eq!(place(&mut replies, 2, "k"), None, "it ended");
    assert_eq!(
        (end(&mut replies, 1), replies.held()),
        (Some(ReplyStatus::Cut), 2)
    );
    // A reply that ended can still be cut, where the person had not heard all of it.
    let whole = cut(&mut replies, 2, Duration::from_secs(9), &mut out);
    assert_eq!(whole, Ok(Some(Vec::new())));

    let long = AudioFormat::pcm16(std::num::NonZeroU32::MIN).duration(u64::MAX);
    assert_eq!(long.as_secs(), u64::MAX / 2, "no length plateaus");
    assert_eq!(AudioFormat::try_pcm16(0), None);
}

#[test]
fn a_reply_owns_its_calls_and_nothing_it_keeps_is_dropped_in_silence() {
    let mut out = Tx::<LiveSocket, LiveEvent>::default();
    let mut replies = Replies::new(AudioFormat::PCM_24K);
    let answer =
        |replies: &mut Replies, reply, id: &str| replies.answer(reply, id, "sunny".into(), false);
    let unknown = |id: &str| Err(LiveError::UnknownCall(id.to_owned()));
    let first = replies.start(None).expect("room");
    assert_eq!(
        answer(&mut replies, first, "x"),
        unknown("x"),
        "nobody made it"
    );
    assert_eq!(call(&mut replies, first, "x", "weather"), Some(true));
    // A call is announced once, whichever reply names it again.
    let second = replies.start(None).expect("room");
    assert_eq!(call(&mut replies, first, "x", "weather"), Some(false));
    assert_eq!(call(&mut replies, second, "x", "weather"), Some(false));
    assert_eq!(answer(&mut replies, second, "x"), unknown("x"));
    assert_eq!(answer(&mut replies, first, "y"), unknown("y"));
    assert_eq!(answer(&mut replies, first, "x"), Ok(()));
    assert_eq!(
        answer(&mut replies, first, "x"),
        unknown("x"),
        "answered once"
    );
    // Its result waits for its own reply's end, not another's.
    assert_eq!(end(&mut replies, second), Some(ReplyStatus::Completed));
    assert_eq!(due(&mut replies, &mut out, true), Ok(None));
    assert_eq!(end(&mut replies, first), Some(ReplyStatus::Completed));
    // A send that fails leaves the result due.
    assert!(due(&mut replies, &mut out, false).is_err());
    let sent = due(&mut replies, &mut out, true);
    assert_eq!(sent, Ok(Some(("x".to_owned(), true))));
    assert_eq!(due(&mut replies, &mut out, true), Ok(None), "sent once");
    assert_eq!(
        call(&mut replies, first, "late", ""),
        Some(false),
        "it ended"
    );

    // A cut, and an end that retires, leave no call waiting; so does taking one back.
    let third = replies.start(None).expect("room");
    for id in ["c1", "c2", "c3"] {
        assert_eq!(call(&mut replies, third, id, ""), Some(true));
    }
    replies
        .cancel("c3", CallClosed::Withdrawn, &mut out)
        .expect("withdraw");
    assert_eq!(answer(&mut replies, third, "c1"), Ok(()));
    let now = Duration::ZERO;
    assert_eq!(
        cut(&mut replies, third, now, &mut out),
        Ok(Some(Vec::new()))
    );
    assert_eq!(cut(&mut replies, third, now, &mut out), Ok(None));
    let events: Vec<_> = std::iter::from_fn(|| out.take()).collect();
    assert!(matches!(events.as_slice(), [
        LiveEvent::ToolCallEnded { reply: 1, call: a, end: CallEnd::Queued },
        LiveEvent::ToolCallEnded { reply: 3, call: b, end: CallEnd::Closed { why: CallClosed::Withdrawn, unsent: false } },
        LiveEvent::ToolCallEnded { reply: 3, call: c, end: CallEnd::Closed { why: CallClosed::Cut, unsent: true } },
        LiveEvent::ToolCallEnded { reply: 3, call: d, end: CallEnd::Closed { why: CallClosed::Cut, unsent: false } },
    ] if a == "x" && b == "c3" && c == "c1" && d == "c2"));
    assert_eq!(answer(&mut replies, third, "c2"), unknown("c2"));
    assert_eq!(answer(&mut replies, third, "c3"), unknown("c3"));
    assert_eq!(
        call(&mut replies, third, "c4", ""),
        Some(false),
        "it was cut"
    );

    // Eight replies are kept: the oldest that ended with no call waiting makes room.
    let open: Vec<_> = (0..KEPT - 3).map(|_| replies.start(None).ok()).collect();
    assert_eq!(open.last(), Some(&Some(8)));
    let waiting = replies.start(None).expect("the first reply made room");
    assert_eq!(call(&mut replies, waiting, "w", ""), Some(true));
    assert_eq!(end(&mut replies, waiting), Some(ReplyStatus::Completed));
    // A cut after a reply's end leaves its call waiting.
    assert_eq!(
        cut(&mut replies, waiting, now, &mut out),
        Ok(Some(Vec::new()))
    );
    assert_eq!(replies.start(None).ok(), Some(10), "the second made room");
    assert_eq!(end(&mut replies, third), Some(ReplyStatus::Cut));
    let kept_back = due(&mut replies, &mut out, true);
    assert_eq!(kept_back, Ok(None), "a cut reply's result is not sent");
    assert_eq!(replies.start(None).ok(), Some(11), "the third did");
    assert!(replies.start(None).is_err(), "the rest are open or wait");
    assert_eq!(
        replies.name(waiting, "w"),
        Ok(""),
        "a waiting call was kept"
    );
    replies.queued("w", &mut out).expect("queue");
    assert_eq!(
        replies.name(waiting, "w"),
        unknown("w").map(|()| ""),
        "taken once"
    );
    // One reply makes at most 32 calls.
    let made = (0..=CALLS).map(|made| call(&mut replies, 11, &format!("n{made}"), ""));
    let made: Vec<_> = made.collect();
    assert_eq!(
        made.iter().filter(|made| **made == Some(true)).count(),
        CALLS
    );
    assert_eq!(made.last(), Some(&None));
}

/// Proof `P-L16`: opt-in sound-tag stripping is a pure per-fragment rule
/// (definitory unit test; a cassette cannot prove more because no wire frame
/// is held across fragments).
#[test]
fn sound_tag_filter_strips_valid_tags_without_buffering_or_merging_words() {
    let forty = format!("[{}]", "a".repeat(40));
    let scenarios = [
        "I said [lip smack] yes",
        "[ch",
        "uckle] ok",
        "2[gasp].5",
        "[unit 4B] is mine",
        "[gasp]",
        "Thr[gasp]oat",
        forty.as_str(),
    ];

    // Default (`TranscriptFilter::None`) passes every fragment unchanged.
    for frag in scenarios {
        let out = filter_fragment(TranscriptFilter::None, frag);
        assert_eq!(out.text, frag);
        assert!(out.removed_sounds == 0);
        assert_eq!(out.other_tags, 0);
    }

    // Enabled with `max_len: 31`:
    let f31 = TranscriptFilter::SoundTags {
        max_len: 31,
        report: true,
    };
    let s1 = filter_fragment(f31, "I said [lip smack] yes");
    assert_eq!(s1.text, "I said yes");
    assert_eq!(s1.removed_sounds, 1);
    assert_eq!(s1.other_tags, 0);
    assert!(s1.spoken);

    // Split tag across two fragments is never buffered and passes through verbatim.
    let s2a = filter_fragment(f31, "[ch");
    let s2b = filter_fragment(f31, "uckle] ok");
    assert_eq!(s2a.text, "[ch");
    assert_eq!(s2b.text, "uckle] ok");
    assert!(s2a.removed_sounds == 0 && s2b.removed_sounds == 0);

    // Numeric punctuation (`2[gasp].5`) stays `2.5` (no spurious space before `.`).
    let s3 = filter_fragment(f31, "2[gasp].5");
    assert_eq!(s3.text, "2.5");
    assert_eq!(s3.removed_sounds, 1);

    // Digit inside brackets (`[unit 4B]`) is NOT a sound tag -> preserved verbatim and counted.
    let s4 = filter_fragment(f31, "[unit 4B] is mine");
    assert_eq!(s4.text, "[unit 4B] is mine");
    assert!(s4.removed_sounds == 0);
    assert_eq!(s4.other_tags, 1);

    // Fragment with only a sound tag emits empty text (no text event, no spoken words).
    let s5 = filter_fragment(f31, "[gasp]");
    assert_eq!(s5.text, "");
    assert_eq!(s5.removed_sounds, 1);
    assert!(!s5.spoken);

    // Words on either side of a removed tag never join (`Thr[gasp]oat` -> two words).
    let s6 = filter_fragment(f31, "Thr[gasp]oat");
    assert_eq!(s6.text, "Thr oat");
    assert_eq!(s6.removed_sounds, 1);

    // Over `max_len` (40 letters > 31) passes through verbatim and counts as other_tags.
    let s7 = filter_fragment(f31, &forty);
    assert_eq!(s7.text, forty);
    assert!(s7.removed_sounds == 0);
    assert_eq!(s7.other_tags, 1);

    // Tighter `max_len: 10`: `[lip smack]` (9 chars) is still stripped; `[loud chuckle]` (12 chars) stays.
    let f10 = TranscriptFilter::SoundTags {
        max_len: 10,
        report: false,
    };
    assert_eq!(
        filter_fragment(f10, "I said [lip smack] yes").text,
        "I said yes"
    );
    let over10 = filter_fragment(f10, "ok [loud chuckle] now");
    assert_eq!(over10.text, "ok [loud chuckle] now");
    assert_eq!(over10.other_tags, 1);

    // Adjacent sound tags never merge surrounding words and collapse spaces.
    let adjacent = filter_fragment(f31, "Thr[gasp][cough]oat");
    assert_eq!(adjacent.text, "Thr oat");
    assert_eq!(adjacent.removed_sounds, 2);
    assert_eq!(
        filter_fragment(f31, "I said [gasp][cough] yes").text,
        "I said yes"
    );
    // Exact max_len boundary: 31 letters stripped, 32 preserved.
    let exact_31 = format!("a [{}] b", "x".repeat(31));
    let over_32 = format!("a [{}] b", "x".repeat(32));
    assert_eq!(filter_fragment(f31, &exact_31).text, "a b");
    assert_eq!(filter_fragment(f31, &over_32).text, over_32);
    // Nested bracket does not drop outer text or scan quadratically.
    assert_eq!(
        filter_fragment(f31, "[prefix [gasp] suffix]").text,
        "[prefix suffix]"
    );
}

#[test]
fn a_paced_track_accounts_for_loss_and_keeps_the_newest_samples() {
    let ms = Duration::from_millis;
    let track = InputTrack::wall_time(AudioFormat::PCM_24K, ms(100), ms(110), false)
        .with_backlog_report(Some(ms(1000)));
    let mut state = InputTrackState::new(track);
    let mut out = Tx::<LiveSocket, LiveEvent>::default();
    let mut sent = 0;
    let mut last = None;
    for tick in 0..100 {
        let audio = Bytes::from(vec![u8::try_from(tick).expect("small index"); 48_000]);
        assert!(matches!(
            state.push(ms(tick * 100), audio, &mut out),
            Ok(None)
        ));
        let (chunk, _) = state.on_tick(ms((tick + 1) * 100)).expect("one packet");
        sent += chunk.len();
    }
    assert!(matches!(out.take(), Some(LiveEvent::InputBacklog { .. })));
    for tick in 101..=1100 {
        let Some((chunk, _)) = state.on_tick(ms(tick * 100)) else {
            break;
        };
        last = chunk.last().copied();
        sent += chunk.len();
    }
    assert_eq!(last, Some(99));
    assert_eq!(state.queued_duration(), Duration::ZERO);
    let offered = 100 * track.format.bytes_for(ms(1000));
    let before_last_push = 99 * track.format.bytes_for(ms(110));
    assert_eq!(
        state.dropped_bytes(),
        (offered - before_last_push - track.capacity_bytes) as u64
    );
    assert_eq!(sent as u64 + state.dropped_bytes(), offered as u64);
}

#[test]
fn paced_backlog_reports_every_crossing_and_skips_missed_ticks_in_phase() {
    let ms = Duration::from_millis;
    let track = InputTrack::wall_time(AudioFormat::PCM_16K, ms(10), ms(40), true)
        .with_backlog_report(Some(ms(10)));
    let mut state = InputTrackState::new(track);
    let mut out = Tx::<LiveSocket, LiveEvent>::default();
    for start in [ms(0), ms(37)] {
        let audio = track.format.silence_bytes(ms(40));
        assert!(matches!(state.push(start, audio, &mut out), Ok(None)));
        for at in [10, 20, 40] {
            assert!(
                matches!(out.take(), Some(LiveEvent::InputBacklog { queued }) if queued == ms(at))
            );
        }
        assert!(out.take().is_none());
        assert!(state.on_tick(start + ms(37)).is_some());
    }
    assert_eq!(state.deadline(), Some(ms(80)));
}

#[test]
fn alaw_event_silence_floor_and_pcm16_track_alignment_invariants() {
    // G.711 A-law silence bytes (0xD5 and 0x55) decode to +-8 and must count as
    // silent under the codec's default event silence floor.
    let floor = AudioFormat::G711A.event_silence_floor();
    assert!(AudioFormat::G711A.is_silent(&[0xD5, 0x55, 0xD5, 0x55], floor));
    assert!(AudioFormat::G711A.is_silent(
        &AudioFormat::G711A.silence_bytes(Duration::from_millis(20)),
        floor
    ));

    // Odd-length PCM16 pushes must never emit a half-sample or shift phase on overflow.
    let track = InputTrack::wall_time(
        AudioFormat::PCM_16K,
        Duration::from_millis(20),
        Duration::from_millis(20),
        true,
    )
    .with_capacity_bytes(5); // rounds down to 4 bytes (2 samples)
    let mut state = InputTrackState::new(track);
    state.on_ready(Duration::ZERO);

    // Push 1 stray byte -> must NOT emit 1 byte and must NOT inject silence over it.
    let mut out = Tx::<LiveSocket, LiveEvent>::default();
    let _ = state.push(Duration::ZERO, Bytes::from_static(&[0x11]), &mut out);
    assert_eq!(state.on_tick(Duration::from_millis(20)), None);

    // Push 4 more bytes (total stream: [0x11, 0x22] [0x33, 0x44] [0x55]):
    // drops whole first sample [0x11, 0x22], retaining [0x33, 0x44, 0x55].
    let _ = state.push(
        Duration::from_millis(20),
        Bytes::from_static(&[0x22, 0x33, 0x44, 0x55]),
        &mut out,
    );
    let sent = state
        .on_tick(Duration::from_millis(40))
        .map(|(chunk, _)| chunk.to_vec());
    assert_eq!(sent, Some(vec![0x33, 0x44]));
    assert_eq!(state.dropped_bytes(), 2);
    // 1 trailing byte [0x55] remains -> still must NOT emit 1 byte.
    assert_eq!(state.on_tick(Duration::from_millis(60)), None);
}

#[test]
fn lenient_fields_skip_wrong_shapes_but_reject_invalid_contents() {
    use std::collections::BTreeMap;
    assert!(matches!(
        serde_json::from_str::<OptObj<BTreeMap<String, u64>>>(r#"[{"n":false}]"#),
        Ok(OptObj(None))
    ));
    assert!(serde_json::from_str::<OptObj<BTreeMap<String, u64>>>(r#"{"n":false}"#).is_err());
    assert!(serde_json::from_str::<InlineList<u64>>("[1,2,false]").is_err());
    assert!(matches!(
        serde_json::from_str::<InlineList<OptU64>>("[-1,2.0,3]"),
        Ok(items) if matches!(items.as_slice(), [OptU64(None), OptU64(None), OptU64(Some(3))])
    ));
}

#[test]
fn parse_object_and_encode_audio_frame_handle_edge_cases() {
    #[derive(serde::Deserialize)]
    struct Sample<'a> {
        #[serde(default, borrow)]
        s: OptStr<'a>,
        #[serde(default)]
        n: OptU64,
        #[serde(default)]
        b: OptBool,
        #[serde(default, borrow)]
        list: InlineList<OptStr<'a>>,
    }

    // Valid non-object JSON returns Ok(None); invalid JSON returns Err.
    for non_obj in ["null", "[]", "123", "\"hello\"", "true"] {
        assert!(
            parse_object::<Sample<'_>>(non_obj)
                .expect("valid json")
                .is_none()
        );
    }
    assert!(parse_object::<Sample<'_>>("{bad").is_err());
    assert!(parse_object::<Sample<'_>>("not json").is_err());

    // Borrowed zero-copy strings vs escaped strings, plus lenient type skipping.
    let frame = r#"{"s":"plain","n":42,"b":true,"list":["one"]}"#;
    let parsed = parse_object::<Sample<'_>>(frame).expect("ok").expect("obj");
    assert!(matches!(parsed.s.0, Some(Cow::Borrowed("plain"))));
    assert_eq!(parsed.n.0, Some(42));
    assert!(parsed.b.0);
    assert_eq!(parsed.list.as_slice().len(), 1);
    assert!(matches!(parsed.list, InlineList::One(_)));

    let escaped = r#"{"s":"line\nbreak","n":"wrong","b":[1,2],"list":{"not":"array"}}"#;
    let parsed = parse_object::<Sample<'_>>(escaped)
        .expect("ok")
        .expect("obj");
    assert_eq!(parsed.s.as_str(), "line\nbreak");
    assert_eq!(parsed.n.0, None);
    assert!(!parsed.b.0);
    assert!(parsed.list.as_slice().is_empty());

    // Single-allocation audio frame matches serde_json Value serialization.
    let samples = [0_u8, 1, 2, 255, 128];
    let built = encode_audio_frame(r#"{"audio":""#, &samples, r#"","type":"append"}"#);
    let parsed: Value = serde_json::from_str(&built).expect("valid json");
    assert_eq!(parsed["type"], "append");
    assert_eq!(
        decode(parsed["audio"].as_str().expect("str"))
            .expect("b64")
            .as_ref(),
        &samples
    );
}

/// P-L28: declared capabilities across `GptLive`, `Realtime`, and `GeminiLive`
/// match each machine's actual admission and validation rules.
#[test]
fn declared_capabilities_match_live_machines() {
    use crate::providers::gemini::live::GeminiLive;
    use crate::providers::openai::gpt_live::GptLive;
    use crate::providers::openai::realtime::Realtime;

    let base_setup = |model: &str| LiveSetup {
        model: model.into(),
        instructions: "Be brief.".into(),
        ..LiveSetup::default()
    };

    // 1. GPT Live
    let gpt = GptLive::new(base_setup(crate::providers::openai::GPT_LIVE_1_1));
    let gpt_caps = gpt.capabilities();
    assert!(gpt_caps.history_at_start);
    assert_eq!(gpt_caps.cut, CutSupport::LocalOnly);
    assert!(!gpt_caps.language_in_place);
    // The socket names one format both ways: either list is its choices.
    assert_eq!(gpt_caps.output_formats, GptLive::SUPPORTED_INPUT_FORMATS);
    assert_eq!(gpt_caps.input_formats, gpt_caps.output_formats);
    assert_eq!(gpt_caps.limits.max_instruction_tokens, Some(16_384));
    assert_eq!(gpt_caps.limits.max_append_tokens, Some(500));
    assert_eq!(
        gpt_caps.limits.min_output_tokens,
        Some(crate::providers::openai::gpt_live::OutputTokens::MIN)
    );

    // WebRTC GptLive reports its decoded track format.
    let (gpt_call, _) = GptLive::for_call(
        base_setup(crate::providers::openai::GPT_LIVE_1_1),
        AudioFormat::PCM_8K,
    )
    .unwrap_or_else(|e| panic!("valid call setup: {e}"));
    let gpt_track = gpt_call.capabilities();
    assert_eq!(gpt_track.input_formats, [AudioFormat::PCM_8K]);
    assert_eq!(gpt_track.output_formats, [AudioFormat::PCM_8K]);
    assert_eq!(gpt_track.cut, gpt_caps.cut);

    // 2. OpenAI Realtime (socket, WebRTC call, and sideband)
    let rt = Realtime::new(base_setup("gpt-realtime-mini"));
    let rt_caps = rt.capabilities();
    assert!(!rt_caps.history_at_start);
    assert_eq!(rt_caps.cut, CutSupport::Provider);
    assert_eq!(rt_caps.input_formats, vec![AudioFormat::PCM_24K]);
    assert_eq!(rt_caps.output_formats, vec![AudioFormat::PCM_24K]);

    let (rt_call, _) = Realtime::for_call(base_setup("gpt-realtime-mini"), AudioFormat::PCM_8K)
        .unwrap_or_else(|e| panic!("valid rt call: {e}"));
    let rt_track = rt_call.capabilities();
    assert_eq!(rt_track.input_formats, [AudioFormat::PCM_8K]);
    assert_eq!(rt_track.output_formats, [AudioFormat::PCM_8K]);
    assert_eq!(rt_track.cut, rt_caps.cut);

    for sideband in [
        Realtime::sideband(base_setup("gpt-realtime-mini")).capabilities(),
        GptLive::sideband(GptLive::default_options()).capabilities(),
    ] {
        assert_eq!(sideband.cut, CutSupport::None);
        assert!(sideband.input_formats.is_empty());
        assert!(sideband.output_formats.is_empty());
    }

    // Cross-check: Realtime refuses startup history at validate.
    let mut rt_bad_history = base_setup("gpt-realtime-mini");
    rt_bad_history.history = vec![HistoryItem::Person("seeded".into())];
    assert_eq!(
        Realtime::new(rt_bad_history)
            .validate_setup()
            .err()
            .map(|e| e.field),
        Some("history")
    );

    // Realtime::for_call refuses empty model instead of sending an invalid offer.
    let mut rt_empty_model = base_setup("");
    rt_empty_model.instructions = "hi".into();
    assert_eq!(
        Realtime::for_call(rt_empty_model, AudioFormat::PCM_8K)
            .err()
            .map(|e| e.field),
        Some("model")
    );

    // 3. Gemini Live
    let gm = GeminiLive::new(base_setup("gemini-live-2.5-flash"));
    let gm_caps = gm.capabilities();
    assert!(gm_caps.history_at_start);
    assert_eq!(gm_caps.cut, CutSupport::LocalOnly);
    assert_eq!(gm_caps.input_formats, vec![AudioFormat::PCM_16K]);
    assert_eq!(gm_caps.output_formats, vec![AudioFormat::PCM_24K]);

    let gm_empty_prefix = base_setup("models/");
    assert_eq!(
        GeminiLive::new(gm_empty_prefix)
            .validate_setup()
            .err()
            .map(|e| e.field),
        Some("model")
    );
}

/// Unit proof: `split_at_lines` preserves exact text when rejoined,
/// cuts on line boundaries when lines fit, splits over-budget lines on UTF-8
/// character boundaries, and handles empty / zero-budget inputs cleanly.
#[test]
fn split_at_lines_preserves_text_and_respects_boundaries() {
    assert!(split_at_lines("", 10).is_empty());
    assert!(split_at_lines("hello\nworld", 0).is_empty());

    let text = "line one\nline two\nline three\nline four";
    let parts = split_at_lines(text, 20);
    assert_eq!(parts.concat(), text);
    for part in &parts {
        assert!(part.len() <= 20, "part exceeded budget: {part:?}");
    }
    assert_eq!(parts, vec!["line one\nline two\n", "line three\nline four"]);

    // Single over-budget line containing multi-byte UTF-8 characters splits
    // cleanly without ever breaking a codepoint.
    let unicode = "café—résumé—naïve\nshort";
    let u_parts = split_at_lines(unicode, 6);
    assert_eq!(u_parts.concat(), unicode);
    for part in &u_parts {
        assert!(part.len() <= 6, "unicode part exceeded budget: {part:?}");
    }

    // Budget smaller than a single 4-byte character still makes forward
    // progress and preserves exact concatenation.
    let emoji = "😀😃";
    let e_parts = split_at_lines(emoji, 2);
    assert_eq!(e_parts, vec!["😀", "😃"]);
    assert_eq!(e_parts.concat(), emoji);
}

/// Table-driven admission check: universal controls and native extension
/// controls are refused as `NotReady` before readiness on every `AudioRoute`
/// and admitted once ready.
#[test]
fn admit_handles_new_controls_across_all_routes_and_readiness() {
    use crate::providers::openai::gpt_live::{
        ContextChannel, DecisionItem, GptLiveControl, SessionPatch,
    };

    let cid = CommandIds::new("t").next();
    let controls = [
        LiveControl::Native(GptLiveControl::Context {
            channel: ContextChannel::Thinking,
            text: "fact".into(),
            about: None,
        }),
        LiveControl::Native(GptLiveControl::AddDecisionItem(DecisionItem::user("item"))),
        LiveControl::Native(GptLiveControl::RemoveDecisionItem("id_1".into())),
        LiveControl::Native(GptLiveControl::Mute(true)),
        LiveControl::Native(GptLiveControl::Update(SessionPatch::default())),
        LiveControl::Native(GptLiveControl::Describe),
    ];
    for route in [AudioRoute::Events, AudioRoute::Track, AudioRoute::Elsewhere] {
        for control in &controls {
            let input = LiveInput::Control(cid, control.clone());
            assert_eq!(admit(route, false, &input), Err(LiveError::NotReady));
            assert_eq!(admit(route, true, &input), Ok(()));
        }
    }
}

/// One corrupt frame, and one corrupt piece of audio, on every live machine.
#[test]
fn an_unreadable_frame_ends_a_session_unless_it_may_be_skipped() {
    use crate::providers::gemini::live::GeminiLive;
    use crate::providers::openai::gpt_live::GptLive;
    use crate::providers::openai::realtime::Realtime;
    use serde_json::json;

    fn check<M: LiveMachine>(machine: impl Fn(LiveOptions) -> M, up: &[Value], audio: &Value)
    where
        M::Link: LiveWire,
        M::NativeEvent: Clone + std::fmt::Debug,
        M::NativeControl: std::fmt::Debug,
    {
        for frame in ["{\"type\":".to_owned(), audio.to_string()] {
            for skip in [false, true] {
                let options = LiveOptions {
                    skip_unreadable: skip,
                    ..LiveOptions::default()
                };
                let mut bench = Bench::open(machine(options));
                bench.read(up.iter().cloned());
                let _ready = bench.told();
                let bytes = frame.len();
                let corrupt = Recv::Frame(LiveLane::Control, frame.clone());
                bench.link.script().inbound.push_back(corrupt);
                let turn = bench.turn();
                if !skip {
                    assert!(matches!(turn, Poll::Ready(Err(_))), "{frame}: {turn:?}");
                    continue;
                }
                assert!(
                    matches!(turn, Poll::Ready(Ok(ControlFlow::Continue(())))),
                    "{frame}: {turn:?}"
                );
                let told = bench.told();
                let skipped = LiveError::Unreadable { bytes };
                assert!(
                    matches!(told.as_slice(), [LiveEvent::Error(error)] if *error == skipped),
                    "{told:?}"
                );
            }
        }
    }

    let setup = |model: &str| LiveSetup {
        model: model.into(),
        ..LiveSetup::default()
    };
    let session = json!({"id": "s", "model": "m"});
    check(
        |options| Realtime::new(setup("m")).with_options(options),
        &[
            json!({"type": "session.created", "session": session}),
            json!({"type": "session.updated", "session": session}),
        ],
        &json!({"type": "response.output_audio.delta", "response_id": "r", "delta": "%"}),
    );
    check(
        |options| GeminiLive::new(setup("m")).with_options(options),
        &[json!({"setupComplete": {}})],
        &json!({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": "%"}}]}}}),
    );
    check(
        |options| GptLive::new(setup("gpt-live-1")).with_options(options),
        &[json!({"type": "session.started", "session": session})],
        &json!({"type": "session.output_audio.delta", "delta": "%"}),
    );
}

/// Each end of speech is settled once and in order, whether or not words came.
#[test]
fn an_end_without_words_is_settled_where_an_app_asks_for_it() {
    use UtteranceClose::{NextSpeech, Quiet, Session};
    let ms = Duration::from_millis;
    let at = |ms: u64| TrackAt(Duration::from_millis(ms));
    for unheard in [false, true] {
        let mut tracker = UtteranceTracker::new(Utterances {
            unheard,
            ..Utterances::default()
        });
        let mark = |tracker: &mut UtteranceTracker, now: u64, activity| {
            mark(tracker, ms(now), at(now), activity)
        };
        let silent = |why| unheard.then(|| (String::new(), why));
        mark(&mut tracker, 0, Activity::Started);
        mark(&mut tracker, 100, Activity::Ended);
        assert_eq!(tracker.on_tick(ms(899), at(899)), None);
        assert_eq!(tracker.on_tick(ms(900), at(900)), silent(Quiet));
        assert_eq!(tracker.on_tick(ms(9_000), at(9_000)), None, "once");
        // Speech that starts again settles an end that is still open.
        mark(&mut tracker, 10_000, Activity::Started);
        mark(&mut tracker, 10_100, Activity::Ended);
        assert_eq!(
            mark(&mut tracker, 10_200, Activity::Started),
            silent(NextSpeech)
        );
        let _heard = caption(&mut tracker, ms(10_300), at(10_300), "yes");
        mark(&mut tracker, 10_400, Activity::Ended);
        assert_eq!(
            tracker.on_tick(ms(11_200), at(11_200)),
            Some(("yes".into(), Quiet))
        );
        mark(&mut tracker, 12_000, Activity::Started);
        mark(&mut tracker, 12_100, Activity::Ended);
        for unsent in [Activity::Started, Activity::Ended] {
            tracker.on_activity(at(13_000), unsent);
        }
        let owed = if unheard { 2 } else { 0 };
        let settled: Vec<_> = tracker.on_session_close().collect();
        assert_eq!(settled, vec![(String::new(), Session); owed]);
        assert_eq!(tracker.on_session_close().next(), None);
    }
}

/// A close says that speech ended only where a detector said so. Captions that
/// pause, or run long, end an utterance at the same times without one.
#[test]
fn a_close_without_an_end_of_speech_is_told_as_a_guess() {
    use UtteranceClose::{Deadline, Guessed, Quiet};
    let ms = Duration::from_millis;
    let at = |ms: u64| TrackAt(Duration::from_millis(ms));
    // What the detector says and when, the captions, then the close.
    let run = |admission, marks: &[(u64, Activity)], captions: &[u64]| {
        let mut tracker = UtteranceTracker::new(Utterances {
            admission,
            ..Utterances::default()
        });
        (0..10_000).step_by(100).find_map(|now| {
            for (_, activity) in marks.iter().filter(|(when, _)| *when == now) {
                assert_eq!(mark(&mut tracker, ms(now), at(now), *activity), None);
            }
            // A caption first settles what is due.
            if captions.contains(&now) {
                let told = caption(&mut tracker, ms(now), at(now), "a");
                if let Some(LiveEvent::PersonSaid { why, .. }) = told.first() {
                    return Some((now, *why));
                }
            }
            let (_, why) = tracker.on_tick(ms(now), at(now))?;
            Some((now, why))
        })
    };
    let (started, ended, stopped) = (Activity::Started, Activity::Ended, Activity::Stopped);
    let every = CaptionAdmission::Every;
    let grace = CaptionAdmission::Heard {
        after_end: ms(4_000),
    };
    let long: Vec<u64> = (0..4_000).step_by(500).collect();
    let speech = [(0, started), (1_000, ended)];
    for (admission, marks, captions, close) in [
        // No detector: the captions paused, and then they ran long.
        (every, &[][..], &[0][..], (800, Guessed)),
        (grace, &[], &[0], (800, Guessed)),
        (every, &[], &long, (2_500, Guessed)),
        // A detector that heard the speech end.
        (every, &speech, &[500], (1_800, Quiet)),
        (every, &speech, &long, (3_500, Deadline)),
        // Its end was settled before the words came: the grace says whose they are.
        (every, &speech, &[3_000], (3_800, Guessed)),
        (grace, &speech, &[3_000], (3_800, Quiet)),
        // It missed this speech, or stopped in the middle of it.
        (every, &speech, &[7_000], (7_800, Guessed)),
        (
            every,
            &[(0, started), (1_000, stopped)],
            &[500],
            (1_800, Guessed),
        ),
        // The end came while the guess was still open.
        (every, &[(600, ended)], &[0], (1_400, Quiet)),
    ] {
        let told = run(admission, marks, captions);
        assert_eq!(told, Some(close), "{admission:?} {marks:?} {captions:?}");
    }
}

/// A mark holds from its place on the track, and what it says of the detector
/// from the moment it is told.
#[test]
fn a_mark_admits_captions_by_its_place_and_by_the_state_of_the_detector() {
    let ms = Duration::from_millis;
    let at = |ms: u64| TrackAt(Duration::from_millis(ms));
    let heard = Utterances {
        admission: CaptionAdmission::Heard { after_end: ms(100) },
        ..Utterances::default()
    };
    let admits = |tracker: &mut UtteranceTracker, now: u64| {
        let mut out = Tx::<LiveSocket, LiveEvent>::default();
        let word = |_: &mut _| crate::live::FilteredFragment {
            text: "word".into(),
            spoken: true,
            ..Default::default()
        };
        let heard = tracker.on_caption(ms(now), at(now), &mut out, word);
        !heard.expect("a caption").text.is_empty()
    };
    // An end the app places ahead of the audio counts from there.
    let mut tracker = UtteranceTracker::new(heard);
    mark(&mut tracker, ms(0), at(0), Activity::Started);
    mark(&mut tracker, ms(200), at(200), Activity::EndedAt(at(500)));
    assert!(admits(&mut tracker, 600));
    assert!(!admits(&mut tracker, 601));
    // A detector that stopped cannot vouch for silence, though the track has
    // not reached that point. One that started again can.
    tracker.on_activity(at(9_000), Activity::Stopped);
    assert!(admits(&mut tracker, 700));
    tracker.on_activity(at(9_000), Activity::Started);
    assert!(!admits(&mut tracker, 800));
    // One that stops before it marked anything leaves the captions unmarked.
    let mut tracker = UtteranceTracker::new(heard);
    mark(&mut tracker, ms(0), at(0), Activity::Stopped);
    assert!(admits(&mut tracker, 5_000));
    mark(&mut tracker, ms(5_000), at(5_000), Activity::Started);
    mark(&mut tracker, ms(5_001), at(5_001), Activity::Ended);
    assert!(!admits(&mut tracker, 5_200));
}

/// A mark that closes nothing holds back none behind it: no later input may
/// come to pass that one.
#[test]
fn one_tick_applies_every_mark_the_track_passed() {
    let ms = Duration::from_millis;
    let at = TrackAt(ms(100));
    let mut tracker = UtteranceTracker::new(Utterances::default());
    for activity in [Activity::Started, Activity::Ended] {
        tracker.on_activity(at, activity);
    }
    assert_eq!(tracker.on_tick(ms(50), TrackAt(ms(50))), None);
    assert_eq!(tracker.next_deadline(), None, "neither is reached");
    assert_eq!(tracker.on_tick(ms(100), at), None);
    let quiet = Utterances::default().quiet;
    assert_eq!(tracker.next_deadline(), Some(ms(100) + quiet));
}

/// A mark settles no deadline that it sets: a turn answered before the next
/// tick closed with the answer.
#[test]
fn a_mark_leaves_the_close_to_the_answer_or_the_clock() {
    let (now, at) = (Duration::ZERO, TrackAt(Duration::ZERO));
    let mut tracker = UtteranceTracker::new(Utterances {
        quiet: now,
        ..Utterances::default()
    });
    mark(&mut tracker, now, at, Activity::Started);
    caption(&mut tracker, now, at, "hello");
    assert_eq!(mark(&mut tracker, now, at, Activity::Ended), None);
    let mut answered = tracker;
    let said = Some(("hello".into(), UtteranceClose::Reply));
    assert_eq!(answered.on_substantive_reply(), said);
    assert_eq!(answered.on_tick(now, at), None, "once");
}

/// An app that lets one utterance run on over a new start still hears of the
/// end it is owed.
#[test]
fn an_owed_end_outlives_speech_that_starts_again() {
    let ms = Duration::from_millis;
    let at = |ms: u64| TrackAt(Duration::from_millis(ms));
    let mut tracker = UtteranceTracker::new(Utterances {
        unheard: true,
        close_on_next_speech: false,
        ..Utterances::default()
    });
    mark(&mut tracker, ms(0), at(0), Activity::Started);
    mark(&mut tracker, ms(100), at(100), Activity::Ended);
    assert_eq!(
        mark(&mut tracker, ms(200), at(200), Activity::Started),
        None
    );
    assert_eq!(tracker.next_deadline(), None);
    let owed = Some((String::new(), UtteranceClose::NextSpeech));
    assert_eq!(mark(&mut tracker, ms(300), at(300), Activity::Ended), owed);
}

/// With both sides talking, only a reply that began after the person did, and
/// after they stopped, ends their turn.
#[test]
fn a_reply_that_answers_nobody_can_leave_the_utterance_open() {
    let ms = Duration::from_millis;
    let at = TrackAt(Duration::ZERO);
    for only_answers_close in [false, true] {
        let tracker = || {
            UtteranceTracker::new(Utterances {
                only_answers_close,
                ..Utterances::default()
            })
        };
        let closes = |tracker: &mut UtteranceTracker| tracker.on_substantive_reply().is_some();
        // The reply was playing before the person spoke.
        let mut early = tracker();
        early.on_reply_started();
        let _heard = caption(&mut early, ms(1), at, "wait");
        assert_eq!(closes(&mut early), !only_answers_close);
        // The person is still speaking.
        let mut over = tracker();
        let _start = mark(&mut over, ms(0), at, Activity::Started);
        let _heard = caption(&mut over, ms(1), at, "my name");
        over.on_reply_started();
        assert_eq!(closes(&mut over), !only_answers_close);
        // The person stopped, and is answered.
        let mut answered = tracker();
        let _start = mark(&mut answered, ms(0), at, Activity::Started);
        let _heard = caption(&mut answered, ms(1), at, "my name");
        let _end = mark(&mut answered, ms(2), at, Activity::Ended);
        answered.on_reply_started();
        assert!(closes(&mut answered));
        assert!(!closes(&mut answered), "nothing is open");
    }
}

mod search;
