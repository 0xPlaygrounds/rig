use super::*;
use crate::kit::{Manual, Memory};
use crate::link::Recv;
use crate::session::{Clock, LinkSession};
use std::borrow::Cow;
use std::task::Poll;

/// A voice machine on a folded memory link that opened: one socket.
pub(crate) struct Bench<M: Machine> {
    pub(crate) session: LinkSession<M>,
    pub(crate) link: Memory<M::Link>,
    pub(crate) clock: Manual,
}

impl<M: LiveMachine> Bench<M>
where
    M::Link: LiveWire,
{
    /// A session whose link opened, before its first turn.
    pub(crate) fn unopened(machine: M) -> Self {
        let (link, clock) = (Memory::default(), Manual::default());
        let session = LinkSession::from_opened(machine, link.folded());
        Self {
            session,
            link,
            clock,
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
    pub(crate) fn turn(&mut self) -> Poll<Turn> {
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        self.session.poll_turn(&mut cx, &self.clock)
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
        let asked = self.session.media(self.clock.now(), media);
        assert!(matches!(asked, Ok(ControlFlow::Continue(()))), "{asked:?}");
        let _handed_over = self.turn();
    }

    /// Send a control command at the clock's time, then turn so queued frames go.
    pub(crate) fn control(&mut self, control: LiveControl) -> CommandId {
        let asked = self.session.control(self.clock.now(), control);
        let Ok(ControlFlow::Continue(id)) = asked else {
            panic!("expected control command to continue: {asked:?}");
        };
        let _handed_over = self.turn();
        id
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
    pub(crate) fn told(&mut self) -> Vec<LiveEvent> {
        std::iter::from_fn(|| self.session.event()).collect()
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
            call: call.clone(),
            output,
        });
        let unknown = LiveEvent::Refused {
            command: id,
            error: LiveError::UnknownCall(call),
        };
        assert_eq!(self.told().contains(&unknown), self.sent().len() == sent);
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

type Replied = crate::http_client::Result<http::Response<crate::http_client::BoxedStream>>;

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
    fn reply(self) -> std::future::Ready<Replied> {
        let body = bytes::Bytes::from_static(self.2.as_bytes());
        let reply = http::Response::builder()
            .status(self.0)
            .header(http::header::LOCATION, self.1);
        let body: crate::http_client::BoxedStream = Box::pin(futures::stream::iter([Ok(body)]));
        std::future::ready(reply.body(body).map_err(Into::into))
    }
}

impl crate::http_client::HttpClientExt for Replying {
    fn send(
        &self,
        sent: Request<crate::http_client::RequestBody>,
    ) -> impl Future<Output = Replied> + Send + 'static {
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
pub(crate) fn audio(events: &[LiveEvent]) -> Vec<(u64, u128, usize)> {
    let chunks = events.iter().filter_map(|event| match event {
        LiveEvent::Audio(chunk) => Some((chunk.reply, chunk.at.as_millis(), chunk.data.len())),
        _ => None,
    });
    chunks.collect()
}

/// How `reply` ended as it is ended now with no status of its own, if this ended it.
fn end(replies: &mut Replies, reply: u64) -> Option<ReplyStatus> {
    match replies.end(
        reply,
        ReplyStatus::Completed,
        ReplyEndReason::Provider,
        false,
    )? {
        LiveEvent::ReplyEnded { status, .. } => Some(status),
        other => panic!("{other:?}"),
    }
}

/// Whether the call `id` of `reply` is announced, as that reply's, or `None` for too many.
fn call(replies: &mut Replies, reply: u64, id: &str, name: &str) -> Option<bool> {
    let announced = replies.call(reply, (id, name), "{}".into()).ok()?;
    let call = LiveEvent::ToolCall {
        reply,
        call: id.into(),
        name: name.into(),
        arguments: "{}".into(),
    };
    assert!(announced.iter().all(|announced| *announced == call));
    Some(announced.is_some())
}

#[test]
fn audio_is_placed_in_its_own_reply_and_a_cut_reply_is_held_back() {
    let mut replies = Replies::new(AudioFormat::PCM_24K);
    let first = replies.named("a").expect("room");
    let second = replies.named("b").expect("room");
    assert_eq!((first, second), (Some(1), Some(2)));
    assert_eq!(replies.named("a").ok(), Some(None), "a reply begins once");
    assert_eq!(
        (replies.named("").ok(), replies.of("")),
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
    assert_eq!(replies.cut(1, heard), Ok(Some(unheard)));
    assert_eq!(replies.cut(1, heard), Ok(None), "a reply is cut once");
    assert_eq!(replies.saying("a"), Some(1), "cut, it is still said");
    assert_eq!(replies.cut(9, heard), Err(LiveError::UnknownReply(9)));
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
    assert_eq!(replies.cut(2, Duration::from_secs(9)), Ok(Some(Vec::new())));

    let long = AudioFormat::pcm16(std::num::NonZeroU32::MIN).duration(u64::MAX);
    assert_eq!(long.as_secs(), u64::MAX / 2, "no length plateaus");
    assert_eq!(AudioFormat::try_pcm16(0), None);
}

#[test]
fn a_reply_owns_its_calls_and_nothing_it_keeps_is_dropped_in_silence() {
    let mut replies = Replies::new(AudioFormat::PCM_24K);
    let answer = |replies: &mut Replies, id: &str| replies.answer(id, "sunny".into());
    let unknown = |id: &str| Err(LiveError::UnknownCall(id.to_owned()));
    let first = replies.start().expect("room");
    assert_eq!(answer(&mut replies, "x"), unknown("x"), "nobody made it");
    assert_eq!(call(&mut replies, first, "x", "weather"), Some(true));
    // A call is announced once, whichever reply names it again.
    let second = replies.start().expect("room");
    assert_eq!(call(&mut replies, first, "x", "weather"), Some(false));
    assert_eq!(call(&mut replies, second, "x", "weather"), Some(false));
    assert_eq!(answer(&mut replies, "x"), Ok(()));
    assert_eq!(answer(&mut replies, "x"), unknown("x"), "answered once");
    // Its result waits for its own reply's end, not another's.
    assert_eq!(end(&mut replies, second), Some(ReplyStatus::Completed));
    assert!(replies.due().is_none());
    assert_eq!(end(&mut replies, first), Some(ReplyStatus::Completed));
    let due = replies.due().expect("the result");
    assert_eq!((due.call.as_str(), due.last), ("x", true));
    assert!(replies.due().is_none(), "sent once");
    assert_eq!(
        call(&mut replies, first, "late", ""),
        Some(false),
        "it ended"
    );

    // A cut, and an end that retires, leave no call waiting; so does taking one back.
    let third = replies.start().expect("room");
    for id in ["c1", "c2", "c3"] {
        assert_eq!(call(&mut replies, third, id, ""), Some(true));
    }
    replies.cancel("c3");
    assert_eq!(answer(&mut replies, "c1"), Ok(()));
    assert_eq!(replies.cut(third, Duration::ZERO), Ok(Some(Vec::new())));
    assert_eq!(answer(&mut replies, "c2"), unknown("c2"));
    assert_eq!(answer(&mut replies, "c3"), unknown("c3"));
    assert_eq!(
        call(&mut replies, third, "c4", ""),
        Some(false),
        "it was cut"
    );

    // Eight replies are kept: the oldest that ended with no call waiting makes room.
    let open: Vec<_> = (0..KEPT - 3).map(|_| replies.start().ok()).collect();
    assert_eq!(open.last(), Some(&Some(8)));
    let waiting = replies.start().expect("the first reply made room");
    assert_eq!(call(&mut replies, waiting, "w", ""), Some(true));
    assert_eq!(end(&mut replies, waiting), Some(ReplyStatus::Completed));
    // A cut after a reply's end leaves its call waiting.
    assert_eq!(replies.cut(waiting, Duration::ZERO), Ok(Some(Vec::new())));
    assert_eq!(replies.start().ok(), Some(10), "the second made room");
    assert_eq!(end(&mut replies, third), Some(ReplyStatus::Cut));
    assert!(replies.due().is_none(), "a cut reply's result is not sent");
    assert_eq!(replies.start().ok(), Some(11), "the third did");
    assert!(replies.start().is_err(), "the rest are open or wait");
    assert_eq!(replies.take("w"), Ok(""), "a waiting call was kept");
    assert_eq!(replies.take("w"), unknown("w").map(|()| ""), "taken once");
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
        assert!(out.removed_sounds.is_empty());
        assert_eq!(out.other_tags, 0);
    }

    // Enabled with `max_len: 31`:
    let f31 = TranscriptFilter::SoundTags {
        max_len: 31,
        report: true,
    };
    let s1 = filter_fragment(f31, "I said [lip smack] yes");
    assert_eq!(s1.text, "I said yes");
    assert_eq!(s1.removed_sounds, vec!["lip smack"]);
    assert_eq!(s1.other_tags, 0);
    assert!(s1.has_spoken_words);

    // Split tag across two fragments is never buffered and passes through verbatim.
    let s2a = filter_fragment(f31, "[ch");
    let s2b = filter_fragment(f31, "uckle] ok");
    assert_eq!(s2a.text, "[ch");
    assert_eq!(s2b.text, "uckle] ok");
    assert!(s2a.removed_sounds.is_empty() && s2b.removed_sounds.is_empty());

    // Numeric punctuation (`2[gasp].5`) stays `2.5` (no spurious space before `.`).
    let s3 = filter_fragment(f31, "2[gasp].5");
    assert_eq!(s3.text, "2.5");
    assert_eq!(s3.removed_sounds, vec!["gasp"]);

    // Digit inside brackets (`[unit 4B]`) is NOT a sound tag -> preserved verbatim and counted.
    let s4 = filter_fragment(f31, "[unit 4B] is mine");
    assert_eq!(s4.text, "[unit 4B] is mine");
    assert!(s4.removed_sounds.is_empty());
    assert_eq!(s4.other_tags, 1);

    // Fragment with only a sound tag emits empty text (no text event, no spoken words).
    let s5 = filter_fragment(f31, "[gasp]");
    assert_eq!(s5.text, "");
    assert_eq!(s5.removed_sounds, vec!["gasp"]);
    assert!(!s5.has_spoken_words);

    // Words on either side of a removed tag never join (`Thr[gasp]oat` -> two words).
    let s6 = filter_fragment(f31, "Thr[gasp]oat");
    assert_eq!(s6.text, "Thr oat");
    assert_eq!(s6.removed_sounds, vec!["gasp"]);

    // Over `max_len` (40 letters > 31) passes through verbatim and counts as other_tags.
    let s7 = filter_fragment(f31, &forty);
    assert_eq!(s7.text, forty);
    assert!(s7.removed_sounds.is_empty());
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
    assert_eq!(filter_fragment(f31, "Thr[gasp][cough]oat").text, "Thr oat");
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
    let _ = state.push(Duration::ZERO, Bytes::from_static(&[0x11]));
    assert_eq!(state.on_tick(Duration::from_millis(20)), None);

    // Push 4 more bytes (total stream: [0x11, 0x22] [0x33, 0x44] [0x55]):
    // drops whole first sample [0x11, 0x22], retaining [0x33, 0x44, 0x55].
    let _ = state.push(
        Duration::from_millis(20),
        Bytes::from_static(&[0x22, 0x33, 0x44, 0x55]),
    );
    let sent = state
        .on_tick(Duration::from_millis(40))
        .map(|(chunk, _)| chunk.to_vec());
    assert_eq!(sent, Some(vec![0x33, 0x44]));
    // 1 trailing byte [0x55] remains -> still must NOT emit 1 byte.
    assert_eq!(state.on_tick(Duration::from_millis(60)), None);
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
    assert_eq!(
        gpt_caps.delegation,
        vec![
            DelegationKind::Client,
            DelegationKind::Decisions,
            DelegationKind::Responses,
        ]
    );
    assert_eq!(
        gpt_caps.context_channels,
        vec![
            ContextChannel::Instructions,
            ContextChannel::Thinking,
            ContextChannel::Commentary,
        ]
    );
    assert!(gpt_caps.decision_items);
    assert!(gpt_caps.history_at_start);
    assert!(!gpt_caps.history_mid_session);
    assert_eq!(gpt_caps.cut, CutSupport::LocalOnly);
    assert!(!gpt_caps.language_in_place);
    assert!(gpt_caps.mute);
    assert_eq!(gpt_caps.output_formats, vec![AudioFormat::PCM_24K]);
    assert_eq!(gpt_caps.limits.max_instruction_tokens, Some(16_384));
    assert_eq!(gpt_caps.limits.max_append_tokens, Some(500));
    assert_eq!(gpt_caps.limits.min_output_tokens, Some(OutputTokens::MIN));

    // WebRTC GptLive reports its decoded track format.
    let (gpt_call, _) = GptLive::for_call(
        base_setup(crate::providers::openai::GPT_LIVE_1_1),
        AudioFormat::PCM_8K,
    )
    .unwrap_or_else(|e| panic!("valid call setup: {e}"));
    assert_eq!(
        gpt_call.capabilities().output_formats,
        vec![AudioFormat::PCM_8K]
    );

    // Cross-check `history_mid_session: false` -> AppendHistory refused with Unsupported
    // both before and after Ready.
    let mut gpt_bench = Bench::open(gpt);
    let early_cmd = gpt_bench.control(LiveControl::AppendHistory(vec![HistoryItem::Person(
        "early".into(),
    )]));
    assert!(matches!(
        gpt_bench.told().as_slice(),
        [LiveEvent::Refused { command, error: LiveError::Unsupported(_) }] if *command == early_cmd
    ));
    gpt_bench.read([
        serde_json::json!({"type": "session.started", "session": {"id": "live_1", "model": "gpt-live-1.1"}}),
    ]);
    let _ = gpt_bench.told();
    let cmd = gpt_bench.control(LiveControl::AppendHistory(vec![HistoryItem::Person(
        "hi".into(),
    )]));
    assert!(matches!(
        gpt_bench.told().as_slice(),
        [LiveEvent::Refused { command, error: LiveError::Unsupported(_) }] if *command == cmd
    ));

    // 2. OpenAI Realtime (socket, WebRTC call, and sideband)
    let rt = Realtime::new(base_setup("gpt-realtime-mini"));
    let rt_caps = rt.capabilities();
    assert_eq!(rt_caps.delegation, vec![DelegationKind::Client]);
    assert!(!rt_caps.history_at_start);
    assert!(!rt_caps.history_mid_session);
    assert_eq!(rt_caps.cut, CutSupport::Provider);
    assert_eq!(rt_caps.input_formats, vec![AudioFormat::PCM_24K]);
    assert_eq!(rt_caps.output_formats, vec![AudioFormat::PCM_24K]);

    let (rt_call, _) = Realtime::for_call(base_setup("gpt-realtime-mini"), AudioFormat::PCM_8K)
        .unwrap_or_else(|e| panic!("valid rt call: {e}"));
    assert_eq!(
        rt_call.capabilities().output_formats,
        vec![AudioFormat::PCM_8K]
    );

    let rt_sb = Realtime::sideband(base_setup("gpt-realtime-mini"));
    assert_eq!(rt_sb.capabilities().cut, CutSupport::None);
    assert!(rt_sb.capabilities().input_formats.is_empty());
    assert!(rt_sb.capabilities().output_formats.is_empty());

    // Cross-check: Realtime refuses Decisions, startup history, and store at validate.
    let mut rt_bad_history = base_setup("gpt-realtime-mini");
    rt_bad_history.history = vec![HistoryItem::Person("seeded".into())];
    assert_eq!(
        Realtime::validate(&rt_bad_history).err().map(|e| e.field),
        Some("history")
    );

    let mut rt_bad_decisions = base_setup("gpt-realtime-mini");
    rt_bad_decisions.delegation = Delegation::Decisions {
        model: "gpt-6-luna".into(),
        questions: Vec::new(),
    };
    assert_eq!(
        Realtime::validate(&rt_bad_decisions).err().map(|e| e.field),
        Some("delegation")
    );

    let mut rt_bad_store = base_setup("gpt-realtime-mini");
    rt_bad_store.store = Some(false);
    assert_eq!(
        Realtime::validate(&rt_bad_store).err().map(|e| e.field),
        Some("store")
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

    let mut rt_bench = Bench::open(rt);
    rt_bench.read([
        serde_json::json!({"type": "session.created", "session": {"id": "sess_1", "model": "gpt-realtime-mini"}}),
        serde_json::json!({"type": "session.updated", "session": {"id": "sess_1", "model": "gpt-realtime-mini"}}),
    ]);
    let _ = rt_bench.told();
    let cmd = rt_bench.control(LiveControl::AppendHistory(vec![HistoryItem::Person(
        "hi".into(),
    )]));
    assert!(matches!(
        rt_bench.told().as_slice(),
        [LiveEvent::Refused { command, error: LiveError::Unsupported(_) }] if *command == cmd
    ));

    // 3. Gemini Live
    let gm = GeminiLive::new(base_setup("gemini-live-2.5-flash"));
    let gm_caps = gm.capabilities();
    assert_eq!(gm_caps.delegation, vec![DelegationKind::Client]);
    assert!(!gm_caps.history_at_start);
    assert!(!gm_caps.history_mid_session);
    assert_eq!(gm_caps.cut, CutSupport::LocalOnly);
    assert_eq!(gm_caps.input_formats, vec![AudioFormat::PCM_16K]);
    assert_eq!(gm_caps.output_formats, vec![AudioFormat::PCM_24K]);

    let mut gm_bad = base_setup("gemini-live-2.5-flash");
    gm_bad.delegation = Delegation::responses(ResponsesBackend::new("gpt-5"));
    assert_eq!(
        GeminiLive::validate(&gm_bad).err().map(|e| e.field),
        Some("delegation")
    );

    let gm_empty_prefix = base_setup("models/");
    assert_eq!(
        GeminiLive::validate(&gm_empty_prefix)
            .err()
            .map(|e| e.field),
        Some("model")
    );

    let mut gm_bad_store = base_setup("gemini-live-2.5-flash");
    gm_bad_store.store = Some(false);
    assert_eq!(
        GeminiLive::validate(&gm_bad_store).err().map(|e| e.field),
        Some("store")
    );

    let mut gm_bench = Bench::open(gm);
    gm_bench.read([serde_json::json!({"setupComplete": {}})]);
    let _ = gm_bench.told();
    let cmd = gm_bench.control(LiveControl::AppendHistory(vec![HistoryItem::Person(
        "hi".into(),
    )]));
    assert!(matches!(
        gm_bench.told().as_slice(),
        [LiveEvent::Refused { command, error: LiveError::Unsupported(_) }] if *command == cmd
    ));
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

/// Table-driven admission check: all six live session controls are refused as
/// `NotReady` before readiness on every `AudioRoute` and admitted once ready.
#[test]
fn admit_handles_new_controls_across_all_routes_and_readiness() {
    let cid = CommandIds::new("t").next();
    let controls = [
        LiveControl::Context {
            channel: ContextChannel::Thinking,
            text: "fact".into(),
            about: None,
        },
        LiveControl::AddDecisionItem(DecisionItem::user("item")),
        LiveControl::RemoveDecisionItem("id_1".into()),
        LiveControl::Mute(true),
        LiveControl::Update(SessionPatch::default()),
        LiveControl::Describe,
    ];
    for route in [AudioRoute::Events, AudioRoute::Track, AudioRoute::Elsewhere] {
        for control in &controls {
            let input = LiveInput::Control(cid, control.clone());
            assert_eq!(admit(route, false, &input), Err(LiveError::NotReady));
            assert_eq!(admit(route, true, &input), Ok(()));
        }
    }
}
