use super::*;
use crate::completion::ToolDefinition;
use crate::error::LinkError;
use crate::kit::{interleave, permute};
use crate::live::tests::{Bench, audio};
use crate::live::{CallEnd, ErrorPolicy, LiveError};
use crate::session::{Limits, LinkSession};
use std::task::Poll;

impl<W: LiveWire> Bench<Realtime<W>> {
    fn feed(&mut self, script: &str) {
        self.read(wire(script));
    }
    fn cut(&mut self, reply: u64, ms: u64) -> CommandId {
        let played = Duration::from_millis(ms);
        self.control(LiveControl::Cut { reply, played })
    }
    fn answer(&mut self, reply: u64, c: &str) -> CommandId {
        let (call, output) = (c.into(), "sunny".into());
        self.control(LiveControl::ToolResult {
            reply,
            call,
            output,
        })
    }
    fn say(&mut self, text: &str) -> CommandId {
        self.control(LiveControl::Text(text.into()))
    }
    fn block(&mut self) {
        self.link.script().blocked.push(LiveLane::Control);
    }
    fn unblock(&mut self) {
        self.link.script().blocked.clear();
    }
    fn frames(&mut self, n: usize) {
        (0..n).for_each(|_| self.media(frame()));
    }
    fn held(&self) -> u64 {
        self.session.machine().held()
    }
    fn assert_kinds(&self, skip: usize, expected: &[&str]) {
        assert_eq!(kinds(&self.sent()[skip..]), expected);
    }
    fn assert_not_ready(&mut self, cmd: CommandId) {
        let nr = LiveError::NotReady;
        let w = [refused(cmd, nr.clone()), LiveEvent::Error(nr)];
        assert_eq!(self.told(), w);
    }
    fn ptr(&self, frame: usize, ptr: &str) -> Option<Value> {
        self.sent().get(frame).and_then(|v| v.pointer(ptr)).cloned()
    }
    fn count_sent(&self, kind: &str) -> usize {
        let s = self.sent();
        s.iter().filter(|e| text(e, "/type") == kind).count()
    }
}

fn wire(script: &str) -> Vec<Value> {
    let u = |s: &str| s.parse::<u64>().expect("u64");
    script
        .split_whitespace()
        .map(|tok| match tok.split(':').collect::<Vec<_>>().as_slice() {
            ["session", "created"] => json!({"type": "session.created", "session": {}}),
            ["session", "updated"] => json!({"type": "session.updated", "session": {"id": "sess_1", "model": "gpt-realtime-mini"}}),
            ["conv", "created"] => json!({"type": "conversation.created"}),
            ["created", id] => json!({"type": "response.created", "response": {"id": id}}),
            ["ok", id] => json!({"type": "response.done", "response": {"id": id, "status": "completed"}}),
            ["cancel", id] => json!({"type": "response.done", "response": {"id": id, "status": "cancelled"}}),
            ["done", id, st] => json!({"type": "response.done", "response": {"id": id, "status": st}}),
            [k @ ("started" | "stopped" | "cleared"), id] => json!({"type": format!("output_audio_buffer.{k}"), "response_id": id}),
            ["delta", id, n] => json!({"type": "response.output_audio.delta", "response_id": id, "item_id": format!("item_{id}"), "delta": encode(&vec![1; n.parse().expect("bytes")])}),
            ["call", r, id] => json!({"type": "response.function_call_arguments.done", "response_id": r, "call_id": id, "name": "get_weather", "arguments": "{}"}),
            ["part", r, item] => json!({"type": "response.content_part.added", "response_id": r, "item_id": item, "content_index": 0, "part": {"type": "audio"}}),
            ["trunc", item, end] => json!({"type": "conversation.item.truncated", "item_id": item, "audio_end_ms": u(end)}),
            ["trunc", item, idx, end] => json!({"type": "conversation.item.truncated", "item_id": item, "content_index": u(idx), "audio_end_ms": u(end)}),
            ["said", r, text] => json!({"type": "response.output_audio_transcript.delta", "response_id": r, "delta": text}),
            ["busy"] => json!({"type": "error", "error": {"type": "invalid_request_error", "event_id": null, "code": "conversation_already_has_active_response", "message": "in progress"}}),
            ["speech"] => json!({"type": "input_audio_buffer.speech_started"}),
            ["speech", item] => json!({"type": "input_audio_buffer.speech_started", "item_id": item}),
            _ => panic!("unknown wire token: {tok}"),
        })
        .collect()
}

fn setup() -> LiveSetup {
    let name = "get_weather".try_into().expect("a name");
    let tool = ToolDefinition::new(name, "The weather.", json!({"type": "object"}));
    LiveSetup {
        model: "gpt-realtime-mini".into(),
        instructions: "Be brief.".into(),
        voice: Some("marin".into()),
        tools: vec![tool],
        extra: Some(json!({"audio": {"output": {"speed": 1.1}}})),
        ..Default::default()
    }
}
fn setup_extra(extra: Value) -> LiveSetup {
    let mut s = setup();
    s.extra = Some(extra);
    s
}
fn open_ready<W: LiveWire>(machine: Realtime<W>) -> Bench<Realtime<W>> {
    let mut bench = Bench::open(machine);
    bench.feed("session:created session:updated");
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));
    bench
}

#[test]
fn text_only_replies_keep_output_distinct_from_audio_transcripts() {
    let mut config = setup();
    config.extra = None;
    let mut bench = open_ready(Realtime::new(config).text_output());
    assert!(
        bench
            .sent()
            .first()
            .is_some_and(|msg| msg.pointer("/session/audio/output").is_none())
    );
    assert_eq!(
        bench
            .sent()
            .first()
            .and_then(|msg| msg.pointer("/session/output_modalities")),
        Some(&json!(["text"]))
    );
    bench.feed("created:r");
    bench.read([
        json!({"type":"response.output_text.delta","response_id":"r","item_id":"first","content_index":0,"delta":"One"}),
        json!({"type":"response.output_text.done","response_id":"r","item_id":"first","content_index":0,"text":"One."}),
    ]);
    bench.feed("said:r:unspoken delta:r:128 ok:r created:s");
    bench.read([
        json!({"type":"response.text.delta","response_id":"r","delta":"stale"}),
        json!({"type":"response.text.done","response_id":"s","text":"Two"}),
    ]);
    let events = bench.told();
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, LiveEvent::Audio(_)))
    );
    let spoken: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            LiveEvent::Said {
                reply, text, done, ..
            } => Some((*reply, text.as_str(), *done)),
            _ => None,
        })
        .collect();
    assert_eq!(
        spoken,
        [(1, "One", false), (1, "One.", true), (2, "Two", true)]
    );
    let mut audio = ready(false);
    audio.feed("created:r");
    audio.read([json!({"type":"response.output_text.done","response_id":"r","text":"not spoken"})]);
    assert!(
        !audio
            .told()
            .iter()
            .any(|e| matches!(e, LiveEvent::Said { .. }))
    );
    bench.feed("cancel:s created:t");
    bench.read([json!({"type":"response.output_text.done","response_id":"s","text":"stale"})]);
    assert!(
        !bench
            .told()
            .iter()
            .any(|e| matches!(e, LiveEvent::Said { .. }))
    );
}

#[test]
fn restoring_context_never_requests_a_reply_or_invokes_a_tool() {
    let mut bench = ready(true);
    let before = bench.sent().len();
    for item in [
        ConversationItem::Message {
            role: MessageRole::User,
            content: vec![MessageContent::InputText {
                text: "previous turn".into(),
            }],
        },
        ConversationItem::Message {
            role: MessageRole::Assistant,
            content: vec![MessageContent::OutputText {
                text: "previous answer".into(),
            }],
        },
        ConversationItem::FunctionCall {
            call_id: "a".into(),
            name: "lookup".into(),
            arguments: "{}".into(),
        },
        ConversationItem::FunctionCallOutput {
            call_id: "a".into(),
            output: "synthetic result".into(),
        },
    ] {
        let command = RealtimeControl::Append(item);
        assert!(!format!("{command:?}").contains("synthetic result"));
        bench.native(command);
    }
    bench.drain();
    let sent = bench.sent();
    let items = sent.get(before..).expect("history frames");
    assert!(
        items
            .iter()
            .all(|f| text(f, "/type") == "conversation.item.create")
    );
    let [person, assistant, call, result] = items else {
        panic!("four items and no generation")
    };
    assert_eq!(text(person, "/item/content/0/type"), "input_text");
    assert_eq!(text(assistant, "/item/role"), "assistant");
    assert_eq!(text(assistant, "/item/content/0/type"), "output_text");
    assert_eq!(text(call, "/item/type"), "function_call");
    assert_eq!(text(call, "/item/arguments"), "{}");
    assert_eq!(text(result, "/item/type"), "function_call_output");
    assert_eq!(text(result, "/item/call_id"), "a");
    assert_eq!(text(result, "/item/output"), "synthetic result");
    assert!(bench.told().is_empty());
}

fn ready(manual: bool) -> Bench<Realtime> {
    let m = Realtime::new(setup());
    let mut bench = Bench::open(if manual { m.manual_turns() } else { m });
    assert!(bench.sent().is_empty());
    bench.feed("session:created session:updated");
    let (s, m) = (Some("sess_1".into()), "gpt-realtime-mini".into());
    assert_eq!(bench.told(), [ready_ev(s, m, None, None)]);
    bench
}
fn ready_ev(
    s: Option<String>,
    m: String,
    i: Option<AudioFormat>,
    o: Option<AudioFormat>,
) -> LiveEvent {
    LiveEvent::Ready {
        session: s,
        model: m,
        input: i,
        output: o,
    }
}
fn for_call_8k(setup: LiveSetup) -> (Realtime<LiveChannel>, Value) {
    Realtime::for_call(setup, AudioFormat::PCM_8K).expect("valid setup")
}
fn call() -> Bench<Realtime<LiveChannel>> {
    open_ready(for_call_8k(setup()).0)
}
fn mic() -> LiveMedia {
    LiveMedia::Audio(vec![2; 480].into())
}
fn frame() -> LiveMedia {
    LiveMedia::Track(vec![1; 320].into())
}
fn refused(command: CommandId, error: LiveError) -> LiveEvent {
    LiveEvent::Refused { command, error }
}
fn unknown_call(command: CommandId, id: &str) -> LiveEvent {
    refused(command, LiveError::UnknownCall(id.into()))
}
fn reply_end(reply: u64, cut: bool) -> LiveEvent {
    use {ReplyEndReason as W, ReplyStatus as S};
    let (status, why) = if cut {
        (S::Cut, W::Cut)
    } else {
        (S::Completed, W::Provider)
    };
    LiveEvent::ReplyEnded { reply, status, why }
}
fn truncated(reply: u64, ms: u64) -> LiveEvent {
    let played = Duration::from_millis(ms);
    LiveEvent::Truncated { reply, played }
}
fn ended_call(c: &str, why: CallClosed, unsent: bool) -> LiveEvent {
    let (call, end) = (c.into(), CallEnd::Closed { why, unsent });
    LiveEvent::ToolCallEnded {
        reply: 1,
        call,
        end,
    }
}
fn kinds(sent: &[Value]) -> Vec<&str> {
    sent.iter().map(|e| text(e, "/type")).collect()
}
fn reply_ends(t: &[LiveEvent]) -> Vec<&LiveEvent> {
    t.iter()
        .filter(|e| matches!(e, LiveEvent::ReplyEnded { .. }))
        .collect()
}
fn count(told: &[LiveEvent], pred: impl Fn(&LiveEvent) -> bool) -> usize {
    told.iter().filter(|e| pred(e)).count()
}
fn unsupported(told: &[LiveEvent]) -> usize {
    use {LiveError::Unsupported as U, LiveEvent as E};
    count(told, |e| {
        matches!(e, E::Error(U(_)) | E::Refused { error: U(_), .. })
    })
}
fn assert_ptrs(val: &Value, expected: &[(&str, Value)], absent: &str) {
    for (p, want) in expected {
        assert_eq!(val.pointer(p).cloned().unwrap_or_default(), *want, "{p}");
    }
    for p in absent.split_whitespace() {
        assert!(val.pointer(p).is_none(), "{p}: {val}");
    }
}
fn assert_setup_err(r: Result<(), SetupError>, field: &str, ctx: &str) {
    assert_eq!(r.map_err(|e| e.field), Err(field), "{ctx}");
}
fn tag(s: &str) -> LanguageTag {
    LanguageTag::new(s).expect("a tag")
}
fn french() -> RealtimeControl {
    RealtimeControl::SetLanguage(tag("fr"))
}
fn echo_model(id: &str, model: &str) -> Value {
    json!({"type": "session.updated", "event_id": id, "session": {"audio": {"input": {"transcription": {"language": "fr", "model": model}}}}})
}
fn echo(id: &str) -> Value {
    echo_model(id, "whisper-1")
}
fn accepted(command: CommandId, id: &str) -> LiveEvent {
    let receipt = Receipt {
        event_id: Some(id.to_owned()),
        ..Default::default()
    };
    LiveEvent::Accepted { command, receipt }
}
fn parse(s: &str) -> Value {
    serde_json::from_str(s).expect("json")
}

#[test]
fn the_setup_puts_each_field_where_the_provider_reads_it() {
    for manual in [false, true] {
        let bench = ready(manual);
        let sent = bench.sent();
        assert_eq!(sent.len(), 1);
        let vad = if manual {
            Value::Null
        } else {
            json!({"type": "server_vad"})
        };
        let checks = [
            ("/type", json!("session.update")),
            ("/session/type", json!("realtime")),
            ("/session/instructions", json!("Be brief.")),
            ("/session/audio/input/format/rate", json!(24_000)),
            ("/session/audio/output/format/type", json!("audio/pcm")),
            ("/session/audio/output/voice", json!("marin")),
            ("/session/tools/0/name", json!("get_weather")),
            ("/session/audio/output/speed", json!(1.1)),
            ("/session/audio/input/turn_detection", vad),
        ];
        assert_ptrs(
            &sent[0],
            &checks,
            "/session/model /session/voice /session/turn_detection",
        );
    }
    let mut early = Bench::unopened(Realtime::new(setup()));
    let cmd = early.say("too soon");
    early.feed("session:created");
    early.media(mic());
    early.assert_kinds(0, &["session.update"]);
    early.assert_not_ready(cmd);
    let req = OpenAIConfig::new("key")
        .realtime_socket("m 1")
        .expect("req");
    assert_eq!(
        req.uri().to_string(),
        "wss://api.openai.com/v1/realtime?model=m+1"
    );
}

#[test]
fn a_replys_audio_stays_in_its_reply_in_every_order_its_events_can_come() {
    let run = |seed| {
        let mut bench = ready(false);
        let a = wire("delta:a:4800 delta:a:2400 delta:a:4800 ok:a");
        let b = wire("delta:b:9600 delta:b:4800 ok:b");
        bench.feed("created:a created:b");
        bench.read(interleave(seed, vec![a, b]));
        let mut placed = audio(&bench.told());
        placed.sort();
        placed
    };
    assert_eq!(permute(0..24, run), Ok(()));
    let w = [
        (1, 0, 4_800),
        (1, 100, 2_400),
        (1, 150, 4_800),
        (2, 0, 9_600),
        (2, 200, 4_800),
    ];
    assert_eq!(run(0), w);
}

#[test]
fn a_cut_stops_the_replys_audio_and_is_not_held_behind_queued_microphone_audio() {
    let mut bench = ready(true);
    bench.feed("created:a delta:a:48000");
    assert_eq!(audio(&bench.told()), [(1, 0, 48_000)]);
    let before = bench.sent().len();
    bench.block();
    (0..5).for_each(|_| bench.media(mic()));
    bench.cut(1, 1_600);
    assert_eq!(bench.sent().len(), before, "link is blocked");
    bench.unblock();
    bench.drain();
    let mut order = vec!["response.cancel"];
    order.extend(["input_audio_buffer.append"; 5]);
    bench.assert_kinds(before, &order);
    bench.feed("delta:a:4800 cancel:a");
    order.push("conversation.item.truncate");
    bench.assert_kinds(before, &order);
    let sent = bench.sent();
    let tr = sent
        .iter()
        .find(|e| text(e, "/type") == "conversation.item.truncate")
        .expect("tr");
    assert_eq!(
        (&tr["audio_end_ms"], &tr["item_id"]),
        (&json!(1_000), &json!("item_a"))
    );

    bench.feed("created:b delta:b:4800 delta:a:4800 trunc:item_a:1000");
    let told = bench.told();
    assert_eq!((audio(&told), bench.held()), (vec![(2, 0, 4_800)], 2));
    assert!(told.contains(&truncated(1, 1_000)));
    let sends = bench.sent().len();
    bench.cut(1, 0);
    assert_eq!(bench.sent().len(), sends);
}

#[test]
fn a_cut_of_an_older_reply_is_truncated_only_once_that_reply_ended() {
    let mut bench = ready(true);
    bench.feed("created:a delta:a:4800 created:b delta:b:4800");
    bench.cut(1, 50);
    bench.cut(2, 25);
    bench.assert_kinds(1, &["response.cancel"]);
    bench.feed("cancel:b");
    bench.feed("ok:a");
    let sent = bench.sent();
    let cuts = sent
        .iter()
        .filter(|frame| text(frame, "/type") == "conversation.item.truncate");
    let cuts: Vec<_> = cuts
        .map(|frame| (text(frame, "/item_id"), frame["audio_end_ms"].as_u64()))
        .collect();
    assert_eq!(cuts, [("item_b", Some(25)), ("item_a", Some(50))]);
}

#[test]
fn a_reply_the_provider_is_cancelling_takes_no_cancel_and_one_with_no_audio_no_truncate() {
    let mut bench = ready(false);
    bench.feed("created:a delta:a:9600 speech");
    bench.cut(1, 50);
    bench.feed("cancel:a created:b");
    bench.cut(2, 50);
    bench.assert_kinds(1, &["conversation.item.truncate", "response.cancel"]);
    let told = bench.told();
    let not_tr = LiveEvent::NotTruncated { reply: 2 };
    assert!(told.contains(&LiveEvent::PersonStarted { item: None }));
    assert!(told.contains(&reply_end(1, true)) && told.contains(&not_tr));
    let sends = bench.sent().len();
    bench.media(LiveMedia::EndOfSpeech);
    assert_eq!(bench.sent().len(), sends);
}

#[test]
fn a_tool_result_is_sent_only_after_the_reply_that_made_the_call_ended() {
    let run = |early: u64| {
        let mut bench = ready(false);
        bench.feed("created:a created:b call:a:c1 call:a:c2");
        let told = bench.told();
        let is_w = |e: &LiveEvent| matches!(e, LiveEvent::ToolCall { reply: 1, name, .. } if name == "get_weather");
        assert_eq!(count(&told, is_w), 2);
        if early == 1 {
            bench.answer(1, "c1");
            bench.answer(1, "c2");
            bench.feed("ok:b");
            assert_eq!(bench.sent().len(), 1, "reply still in progress");
        } else {
            // The provider begins no reply during another.
            bench.feed("ok:b");
        }
        bench.feed("ok:a");
        if early == 0 {
            bench.answer(1, "c1");
            assert_eq!(bench.sent().len(), 2, "waits for all calls");
            bench.answer(1, "c2");
        }
        let dup = bench.answer(1, "c1");
        assert!(bench.told().contains(&unknown_call(dup, "c1")));
        bench.sent()[1..].to_vec()
    };
    assert_eq!(permute(0..2, run), Ok(()));
    let sent = run(0);
    let w = [
        "conversation.item.create",
        "conversation.item.create",
        "response.create",
    ];
    assert_eq!(kinds(&sent), w);
    assert_eq!(sent[0].pointer("/item/call_id"), Some(&json!("c1")));
    assert_eq!(
        sent[0].pointer("/item/type"),
        Some(&json!("function_call_output"))
    );
}

/// The person speaks while a tool runs, and the provider answers them. It refuses to
/// begin a reply during that one, and a result given during it goes unsaid.
#[test]
fn a_result_that_comes_during_another_reply_waits_for_its_end() {
    let result = ["conversation.item.create", "response.create"];
    let added = || {
        json!({"type": "conversation.item.added", "item": {"type": "function_call_output",
            "call_id": "c1"}})
    };
    for end in ["ok:b", "cancel:b"] {
        let mut bench = ready(false);
        bench.feed("created:a call:a:c1 ok:a created:b");
        bench.answer(1, "c1");
        bench.assert_kinds(1, &[]);
        bench.feed(end);
        bench.assert_kinds(1, &result);
        bench.feed("created:c ok:c");
        bench.assert_kinds(1, &result);
    }

    // A reply of the provider's own crosses the request on the wire.
    let crossed = || {
        let mut bench = ready(false);
        bench.feed("created:a call:a:c1 ok:a");
        bench.answer(1, "c1");
        bench.assert_kinds(1, &result);
        bench.told();
        bench.feed("created:b");
        bench.read([added()]);
        bench.feed("busy");
        let told = bench.told();
        let failed = |event: &LiveEvent| matches!(event, LiveEvent::Error(_));
        assert_eq!(count(&told, failed), 0, "it is asked again: {told:?}");
        assert_eq!(bench.count_sent("response.create"), 1, "not to be refused");
        bench
    };
    let mut bench = crossed();
    bench.feed("ok:b");
    assert_eq!(bench.count_sent("response.create"), 2);
    // The next reply begins with the result in the conversation, and answers it.
    let mut bench = crossed();
    bench.feed("created:c ok:b ok:c");
    assert_eq!(bench.count_sent("response.create"), 1);

    // Two at once are answered one after the other, and each once.
    let mut bench = ready(false);
    bench.say("hello");
    bench.say("and more");
    bench.assert_kinds(1, &result);
    bench.feed("created:b ok:b");
    bench.assert_kinds(1, &result.repeat(2));

    // What the person writes is asked for in the same way.
    let mut bench = ready(false);
    bench.feed("created:a");
    bench.say("hello");
    assert_eq!(bench.count_sent("response.create"), 0);
    bench.feed("ok:a");
    assert_eq!(bench.count_sent("response.create"), 1);

    // It is told only then: a reply to what the person says meanwhile would leave it out.
    let mut bench = ready(false);
    bench.feed("created:a");
    bench.say("hello");
    bench.feed("speech cancel:a");
    bench.read([json!({"type": "input_audio_buffer.speech_stopped"})]);
    bench.feed("created:b");
    bench.assert_kinds(1, &[]);
    bench.feed("ok:b");
    bench.assert_kinds(1, &result);
}

#[test]
fn what_comes_for_a_reply_that_was_cut_or_ended_is_not_a_new_replys() {
    let mut bench = ready(false);
    bench.feed("created:a delta:a:4800 call:a:c1");
    bench.cut(1, 0);
    bench.feed("created:a delta:a:4800 call:a:c2 ok:a delta:a:4800 said:a:late call:a:c3 call:b:c4 created:b call:b:c1");
    let told = bench.told();
    assert_eq!(audio(&told), [(1, 0, 4_800)]);
    let s = count(&told, |e| matches!(e, LiveEvent::ReplyStarted { .. }));
    let c = count(&told, |e| matches!(e, LiveEvent::ToolCall { .. }));
    let d = count(&told, |e| matches!(e, LiveEvent::Said { .. }));
    assert_eq!((s, c, d), (2, 1, 0), "{told:?}");
    assert!(told.contains(&reply_end(1, true)));
    let (c1, c2) = (bench.answer(1, "c1"), bench.cut(7, 0));
    let w = [
        unknown_call(c1, "c1"),
        refused(c2, LiveError::UnknownReply(7)),
    ];
    assert_eq!(bench.told(), w);
    bench.assert_kinds(1, &["response.cancel", "conversation.item.truncate"]);
    // Nothing is left to generate, so a cut now is told at once.
    let mut ended = ready(true);
    ended.feed("created:a delta:a:4800 ok:a");
    ended.cut(1, 50);
    ended.assert_kinds(1, &["conversation.item.truncate"]);
}

#[test]
fn a_cut_names_the_item_the_person_was_hearing_and_the_setup_as_sent_decides_who_cancels() {
    let item_d = |item: &str, idx: u64| json!({"type": "response.output_audio.delta", "response_id": "a", "item_id": item, "content_index": idx, "delta": encode(&[1; 4_800])});
    let no_int =
        setup_extra(json!({"audio": {"input": {"turn_detection": {"interrupt_response": false}}}}));
    let mut bench = open_ready(Realtime::new(no_int));
    bench.feed("created:a");
    bench.read([item_d("i", 0), item_d("j", 1), item_d("k", 0)]);
    bench.feed("speech");
    bench.cut(1, 150);
    let tr = |item: &str, idx: u64, end: u64| json!({"type": "conversation.item.truncate", "item_id": item, "content_index": idx, "audio_end_ms": end});
    let cancel = json!({"type": "response.cancel", "response_id": "a"});
    bench.assert_kinds(1, &["response.cancel"]);
    bench.feed("cancel:a");
    assert_eq!(bench.sent()[1..], [cancel, tr("j", 1, 50), tr("k", 0, 0)]);
    bench.told();
    bench.feed("trunc:j:1:50 trunc:k:0:0");
    assert_eq!(bench.told(), [truncated(1, 150)]);

    let manual = setup_extra(json!({"audio": {"input": {"turn_detection": null}}}));
    let mut bench = open_ready(Realtime::new(manual));
    bench.media(LiveMedia::EndOfSpeech);
    bench.assert_kinds(1, &["input_audio_buffer.commit", "response.create"]);
}

#[test]
fn manual_turns_commit_after_the_audio_and_text_asks_for_a_reply() {
    let mut bench = ready(true);
    bench.media(mic());
    bench.media(LiveMedia::EndOfSpeech);
    bench.say("hello");
    bench.feed("created:a ok:a");
    let w = [
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
        "response.create",
        "conversation.item.create",
        "response.create",
    ];
    bench.assert_kinds(1, &w);
    assert_eq!(bench.ptr(4, "/item/content/0/text"), Some(json!("hello")));
}

#[test]
fn what_the_provider_says_is_a_typed_error_and_a_frame_that_is_not_json_fails_the_session() {
    use crate::link::{Close, Recv};
    let mut bench = ready(false);
    let err = json!({"type": "error", "error": {"code": "response_cancel_not_active", "message": "no active response"}});
    bench.read([err, json!({"type": "an event the machine does not know"})]);
    let want = LiveError::Provider {
        code: Some("response_cancel_not_active".into()),
        message: "no active response".into(),
        param: None,
        class: ErrorClass::Survivable,
    };
    assert_eq!(bench.told(), [LiveEvent::Error(want)]);
    let close = Recv::Closed(Some(Close::new(1011, "expired")));
    bench.link.script().inbound.push_back(close);
    assert!(matches!(
        bench.turn(),
        Poll::Ready(Ok(ControlFlow::Break(())))
    ));
    let closed = LiveError::Closed {
        code: 1011,
        reason: "expired".into(),
    };
    assert_eq!(bench.told(), [LiveEvent::Error(closed)]);

    let mut broken = ready(false);
    let bad = Recv::Frame(LiveLane::Control, "not json".into());
    broken.link.script().inbound.push_back(bad);
    assert!(matches!(broken.turn(), Poll::Ready(Err(_))));
}

#[test]
fn a_calls_offer_carries_the_setup_and_its_channel_sends_none() {
    let (machine, session) = for_call_8k(setup());
    let input = json!({"turn_detection": {"type": "server_vad"}, "transcription": {"model": "gpt-4o-mini-transcribe"}});
    let tool = json!({"type": "function", "name": "get_weather", "description": "The weather.", "parameters": {"type": "object"}});
    let want = json!({
        "type": "realtime", "model": "gpt-realtime-mini", "output_modalities": ["audio"],
        "instructions": "Be brief.", "tools": [tool],
        "audio": {"input": input, "output": {"voice": "marin", "speed": 1.1}},
    });
    assert_eq!(session, want);
    let (_, other) = for_call_8k(setup_extra(json!({"model": "another"})));
    assert_eq!(other["model"], "another");

    let mut bench = Bench::open(machine);
    bench.media(frame());
    let early_text = bench.say("hello");
    assert_eq!(bench.told(), [refused(early_text, LiveError::NotReady)]);
    bench.feed("session:created");
    bench.read([json!({"type": "session.updated", "session": {"model": "gpt-realtime-mini"}})]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));

    let early = Bench::open(for_call_8k(setup()).0);
    let mut early = early.lawless("its reply begins before its session");
    early.feed("created:a started:a");
    early.media(frame());
    assert_eq!((audio(&early.told()), early.held()), (vec![], 1));

    let opening = crate::driver::Opening::new(std::future::pending());
    let mut never = LinkSession::new(for_call_8k(setup()).0, opening);
    assert!(never.media(Duration::ZERO, frame()).is_ok());
    let res = never.control(Duration::ZERO, LiveControl::Text("hello".into()));
    let Ok(ControlFlow::Continue(cmd)) = res else {
        panic!("continue")
    };
    let waiting = never.stats().pending_reliable + never.stats().pending_expirable;
    assert_eq!((never.machine().held(), waiting), (1, 0));
    assert_eq!(never.event(), Some(refused(cmd, LiveError::NotReady)));

    bench.media(mic());
    let mut socket = ready(false);
    socket.media(frame());
    let u = (unsupported(&bench.told()), unsupported(&socket.told()));
    assert_eq!(u, (1, 1));
    assert!(bench.sent().is_empty(), "offer carried setup");
    assert_eq!((bench.held(), socket.sent().len()), (1, 1));
}

#[test]
fn the_offer_is_posted_to_the_calls_endpoint_and_a_refusal_is_the_providers_error() {
    use crate::live::tests::Replying;
    let cfg = OpenAIConfig::new("key");
    let req = cfg.realtime_calls().expect("req");
    let url = "https://api.openai.com/v1/realtime/calls";
    assert_eq!(
        (req.method().as_str(), req.uri().to_string().as_str()),
        ("POST", url)
    );
    let sb = cfg.realtime_sideband("rtc_1").expect("req");
    assert_eq!(
        sb.uri().to_string(),
        "wss://api.openai.com/v1/realtime?call_id=rtc_1"
    );
    let post = |r: Replying| {
        let o = cfg
            .realtime_offer(&json!({"model": "m"}), "v=0".into())
            .expect("offer");
        futures::executor::block_on(o.post(&r))
    };
    let ans = post(Replying(201, "/v1/realtime/calls/rtc_1", "v=0 answer")).expect("ans");
    let form = json!({"sdp": "v=0", "session": r#"{"model":"m"}"#});
    let asked = (format!("POST {url}"), String::new(), form);
    assert_eq!(crate::live::tests::ASKED.take(), asked);
    assert_eq!(
        (ans.sdp.as_str(), ans.id.as_deref()),
        ("v=0 answer", Some("rtc_1"))
    );
    let shown = format!("{ans:?}");
    assert!(shown.contains("rtc_1") && !shown.contains("v=0"), "{shown}");
    for (loc, body, id) in [
        ("", "v=0 answer", None),
        ("/calls/rtc_1?token=t#part", "v=0", Some("rtc_1")),
    ] {
        let got = post(Replying(201, loc, body)).expect("ans");
        assert_eq!(got.id.as_deref(), id, "{loc}");
    }
    let empty = post(Replying(201, "/v1/realtime/calls/rtc_1", " \r\n"));
    assert!(matches!(empty, Err(ProviderError::Response(_))));
    let err = post(Replying(401, "", "{\"error\":{\"message\":\"no\"}}")).unwrap_err();
    let st = err.provider_response_status();
    assert_eq!(st, Some(http::StatusCode::UNAUTHORIZED));
}

#[derive(Clone)]
enum Came {
    Event(Value),
    Frame,
}

#[test]
fn a_track_frame_is_of_the_reply_the_provider_plays_when_it_is_handed_over_in_every_order() {
    let s = "created:a started:a ok:a stopped:a created:b said:a:late started:b stopped:a ok:b stopped:b";
    let events: Vec<_> = wire(s).into_iter().map(Came::Event).collect();
    for seed in 0..64 {
        let mut bench = call();
        let (mut playing, mut placed, mut held) = (None::<u64>, [0_u128; 3], 0);
        let mut told = Vec::new();
        for came in interleave(seed, vec![events.clone(), vec![Came::Frame; 16]]) {
            let event = match came {
                Came::Event(ev) => ev,
                Came::Frame => {
                    bench.media(frame());
                    let r = playing.unwrap_or_default();
                    let at = &mut placed[r as usize];
                    let w: &[_] = if playing.is_some() {
                        &[(r, *at * 20, 320)]
                    } else {
                        &[]
                    };
                    let from = told.len();
                    told.extend(bench.told());
                    assert_eq!(audio(&told[from..]), w, "seed {seed}");
                    (*at, held) = (*at + 1, held + u64::from(playing.is_none()));
                    continue;
                }
            };
            playing = match (text(&event, "/type"), text(&event, "/response_id")) {
                ("output_audio_buffer.started", "a") => Some(1),
                ("output_audio_buffer.started", _) => Some(2),
                ("output_audio_buffer.stopped", "a") => playing.filter(|r| *r != 1),
                ("output_audio_buffer.stopped", _) => None,
                _ => playing,
            };
            bench.read([event]);
        }
        told.extend(bench.told());
        let w = [&reply_end(1, false), &reply_end(2, false)];
        assert_eq!(reply_ends(&told), w);
        assert_eq!(bench.held(), held, "seed {seed}");
    }
}

#[test]
fn a_cut_on_a_call_clears_what_the_provider_plays_and_what_is_in_flight_is_held_back() {
    let mut bench = call();
    bench.feed("created:a part:a:item_a started:a delta:a:320");
    bench.frames(4);
    bench.cut(1, 40);
    bench.frames(3);
    bench.feed("cleared:a cancel:a trunc:item_a:0:60");
    bench.media(frame());
    let told = bench.told();
    assert_eq!((audio(&told).len(), bench.held()), (4, 4));
    let ok = told.contains(&reply_end(1, true)) && told.contains(&truncated(1, 60));
    assert!(ok, "{told:?}");
    bench.assert_kinds(0, &["response.cancel", "output_audio_buffer.clear"]);

    bench.feed("created:b started:b ok:b");
    bench.cut(2, 40);
    bench.feed("cleared:b created:c started:c speech");
    bench.cut(3, 40);
    bench.feed("cleared:c cancel:c created:d ok:d");
    bench.cut(4, 40);
    let told = bench.told();
    let not_tr = LiveEvent::NotTruncated { reply: 4 };
    let ok = told.contains(&reply_end(2, true)) && told.contains(&not_tr);
    assert!(ok, "{told:?}");
    bench.assert_kinds(2, &["output_audio_buffer.clear"; 2]);

    let kept = json!({"type": "session.updated", "session": {"audio": {"input": {"turn_detection": {"type": "server_vad", "interrupt_response": false}}}}});
    bench.read([kept.clone()]);
    bench.feed("created:e started:e speech");
    bench.cut(5, 40);
    bench.assert_kinds(4, &["response.cancel", "output_audio_buffer.clear"]);

    let mut bench = call();
    bench.feed("created:a speech");
    bench.read([kept]);
    bench.cut(1, 40);
    bench.assert_kinds(0, &["response.cancel"]);
}

#[test]
fn a_reply_the_provider_cleared_is_cut_whichever_of_its_two_ends_comes_first() {
    let mut bench = call();
    bench.feed("created:a started:a cleared:a");
    bench.media(frame());
    bench.feed("created:b started:b cleared:b ok:a ok:b created:c started:c ok:c cleared:c");
    let told = bench.told();
    let w = [
        &reply_end(1, true),
        &reply_end(2, true),
        &reply_end(3, true),
    ];
    assert_eq!(reply_ends(&told), w);
    assert_eq!((audio(&told), bench.held()), (vec![], 1));
}

/// Reply lifecycles (`S` plays, `P` stopped, `X` cleared, `D` completed, `K` cancelled,
/// `F` failed, `I` incomplete, `U` odd, `c` local cut) as `steps:end_step(+cut|-provider)`.
const ORDERS: &str = "\
    D:0- K:0+ F:0- DS:0- XD:1+ cD:1+ cK:1+ XF:1+ XI:1+ XU:1+ cF:1+ cI:1+ \
    cU:1+ SK:1+ SKc:1+ SDP:2- SPD:2- SDX:2+ SXD:2+ SXK:2+ SXF:2+ SFP:2- \
    SDPX:2- SDPc:2- ScKX:2+ SPXD:3+ ScXK:3+ SXcK:3+ ScDX:3+ SDcX:3+ SDcP:3+ \
    ScFX:3+ ScUX:3+ ScXSD:4+";
const STATUSES: [&str; 5] = ["completed", "cancelled", "failed", "incomplete", "odd"];

/// The first reply, where the session ended before it did.
const LEFT_OPEN: LiveEvent = LiveEvent::ReplyEnded {
    reply: 1,
    status: ReplyStatus::Cut,
    why: ReplyEndReason::Session,
};

#[test]
fn a_transport_failure_ends_a_call_with_a_held_result_once() {
    let bound = Limits::default().stuck.expect("stuck bound");
    for mode in ["send", "flush", "stuck", "read"] {
        let mut bench = ready(false);
        bench.feed("created:a call:a:c");
        bench.told();
        bench.answer(1, "c");
        if matches!(mode, "send" | "stuck") {
            bench.block();
            let next = ConversationItem::Message {
                role: MessageRole::User,
                content: vec![MessageContent::InputText {
                    text: "next".into(),
                }],
            };
            bench.native(RealtimeControl::Append(next));
            assert!(bench.session.pending(LiveLane::Control) > 0);
        }
        assert!(bench.told().is_empty());
        match mode {
            "send" | "flush" => bench.link.script().broken = true,
            "stuck" => bench.clock.advance(bound),
            _ => bench.link.script().cut = true,
        }
        let turn = bench.turn();
        let stuck_err = matches!(
            turn,
            Poll::Ready(Err(ProviderError::Link(LinkError::Stuck { .. })))
        );
        let trunc_err = matches!(turn, Poll::Ready(Err(ProviderError::Truncated)));
        assert!(
            if mode == "stuck" {
                stuck_err
            } else {
                trunc_err
            },
            "{mode}: {turn:?}"
        );
        let closed = LiveError::Closed {
            code: 1006,
            reason: "link failed".into(),
        };
        let why = if mode == "read" {
            CallClosed::Session(closed)
        } else {
            CallClosed::MachineFailed
        };
        let told = [ended_call("c", why, true), LEFT_OPEN];
        assert_eq!(bench.told(), told, "{mode}");
        assert!(matches!(
            bench.turn(),
            Poll::Ready(Ok(ControlFlow::Break(())))
        ));
        assert!(bench.told().is_empty());
    }
}

#[test]
fn a_failed_heartbeat_ends_the_call_announced_in_the_same_turn() {
    use crate::driver::Opened;
    use crate::link::{Outgoing, Recv};
    let up = futures::sink::unfold((), |(), item| async move {
        if matches!(item, Outgoing::Ping(_)) {
            Err(ProviderError::Truncated)
        } else {
            Ok(())
        }
    });
    let frames = wire("session:created session:updated created:a call:a:c");
    let down = frames
        .into_iter()
        .map(|v| Ok(Recv::Frame(LiveLane::Control, v.to_string())));
    let opened = Opened::duplex(up, futures::stream::iter(down));
    let mut session = LinkSession::from_opened(Realtime::new(setup()), opened);
    let clock = crate::kit::Manual::default();
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    for _ in 0..4 {
        let r = session.poll_turn(&mut cx, &clock);
        assert!(matches!(r, Poll::Ready(Ok(ControlFlow::Continue(())))));
    }
    session = session.with_heartbeat(Some(Duration::from_secs(1)));
    let r = session.poll_turn(&mut cx, &clock);
    assert!(matches!(r, Poll::Ready(Err(ProviderError::Truncated))));
    let mut evs = std::iter::from_fn(|| session.event());
    assert!(evs.any(|e| matches!(e, LiveEvent::ToolCall { call, .. } if call == "c")));
    let rest: Vec<_> = evs.collect();
    let closed = ended_call("c", CallClosed::MachineFailed, false);
    assert_eq!(rest, [closed, LEFT_OPEN]);
}

#[test]
fn a_full_queue_distinguishes_the_result_from_the_follow_up_request() {
    for room in [0, 1] {
        let mut m = Realtime::new(setup());
        let mut out = Tx::<LiveSocket, LiveEvent>::default();
        let reply = m
            .replies
            .named("a", false)
            .expect("room")
            .expect("new reply");
        let call = m
            .replies
            .announce(reply, "c", Caller::Client("lookup"), "{}".into())
            .expect("room");
        out.emit(call.expect("announcement")).expect("emit");
        m.replies
            .answer(reply, "c", "ok".into(), false)
            .expect("pending");
        for _ in room..Limits::default().reliable_frames {
            out.send(LiveLane::Control, String::new()).expect("space");
        }
        let frame = Input::Frame(LiveLane::Control, wire("ok:a")[0].to_string());
        let res = m.step(Duration::ZERO, frame, &mut out);
        assert!(matches!(
            res,
            Err(ProviderError::Link(LinkError::Full { .. }))
        ));
        let _ = m.step(Duration::ZERO, Input::Closed(None), &mut out);
        let ends: Vec<_> = std::iter::from_fn(|| out.take())
            .filter_map(|e| match e {
                LiveEvent::ToolCallEnded { reply, call, end } => Some((reply, call, end)),
                _ => None,
            })
            .collect();
        let closed = CallEnd::Closed {
            why: CallClosed::MachineFailed,
            unsent: true,
        };
        let w = if room == 0 { closed } else { CallEnd::Queued };
        assert_eq!(ends, [(reply, "c".to_owned(), w)]);
    }
}

#[test]
fn every_order_of_a_calls_events_ends_the_reply_at_one_step_and_a_cut_one_takes_no_result() {
    let results = |b: &Bench<Realtime<LiveChannel>>| {
        b.count_sent("conversation.item.create") + b.count_sent("response.create")
    };
    for entry in ORDERS.split_whitespace() {
        let (order, spec) = entry.split_once(':').expect("order:end");
        let end: usize = spec[..spec.len() - 1].parse().expect("step");
        let was_cut = spec.ends_with('+');
        let word = order.chars().find_map(|c| STATUSES.get("DKFIU".find(c)?));
        let how = match word {
            _ if was_cut => ReplyStatus::Cut,
            Some(&"completed") => ReplyStatus::Completed,
            w => ReplyStatus::Other(w.copied().unwrap_or_default().to_owned()),
        };
        for calls in 0..4 {
            let row = format!("{order}, calls {calls}");
            let mut bench = call();
            bench.feed(if matches!(calls, 1 | 2) {
                "created:a call:a:c1"
            } else {
                "created:a"
            });
            if calls == 1 {
                bench.answer(1, "c1");
            }
            bench.told();
            let (mut over, mut plays, mut sounding, mut clears) = (false, false, false, 0);
            for (at, step) in order.chars().enumerate() {
                let st = "DKFIU".find(step).and_then(|i| STATUSES.get(i));
                if calls == 3 && st.is_some() {
                    bench.feed("call:a:c1");
                    let got = count(&bench.told(), |e| matches!(e, LiveEvent::ToolCall { .. })) > 0;
                    assert_eq!(got, !over, "{row}");
                    bench.answer(1, "c1");
                }
                match (step, st) {
                    (_, Some(s)) => bench.feed(&format!("done:a:{s}")),
                    ('S', _) => bench.feed("started:a"),
                    ('P', _) => bench.feed("stopped:a"),
                    ('X', _) => bench.feed("cleared:a"),
                    _ => {
                        bench.cut(1, 0);
                    }
                }
                clears += usize::from(step == 'c' && sounding && !over);
                sounding =
                    !matches!(step, 'P' | 'X') && at != end && (sounding || step == 'S' && !over);
                let cl = bench.count_sent("output_audio_buffer.clear");
                assert_eq!(cl, clears, "{row}, step {at}");
                over |= matches!(step, 'c' | 'X' | 'K') || at == end;
                plays = !over && (step == 'S' || (st.is_some() && plays));
                bench.media(frame());
                let told = bench.told();
                assert_eq!(audio(&told).len(), usize::from(plays), "{row}, step {at}");
                let ended = told.iter().find_map(|e| match e {
                    LiveEvent::ReplyEnded { status, .. } => Some(status.clone()),
                    _ => None,
                });
                let want = (at == end).then(|| how.clone());
                assert_eq!(ended, want, "{row}, step {at}");
                let goes = 2 * usize::from(matches!(calls, 1 | 3) && !was_cut && at >= end);
                assert_eq!(results(&bench), goes, "{row}, step {at}");
            }
            if calls == 2 {
                let cmd = bench.answer(1, "c1");
                let got = bench.told().contains(&unknown_call(cmd, "c1"));
                assert_eq!(got, was_cut, "{row}");
                assert_eq!(results(&bench), 2 * usize::from(!was_cut), "{row}");
            }
        }
    }
}

#[test]
fn on_a_call_the_provider_says_where_a_cut_is_whatever_this_side_guessed() {
    let cases = [
        ("created:a started:a", "part:a:one", "trunc:one:0:500", 500),
        (
            "created:a part:a:one started:a",
            "part:a:two",
            "trunc:two:0:200",
            220,
        ),
    ];
    for (before, after, tr, want) in cases {
        let mut bench = call();
        bench.feed(before);
        bench.media(frame());
        bench.feed(after);
        bench.cut(1, 0);
        bench.feed(tr);
        let told = bench.told();
        assert!(told.contains(&truncated(1, want)), "{after}: {told:?}");
    }
}

#[test]
fn a_cut_before_the_first_frame_is_confirmed_by_the_part_the_channel_named() {
    let mut bench = call();
    bench.feed("created:a part:a:item_a started:a created:b part:b:item_b");
    bench.cut(1, 0);
    bench.feed("cleared:a cancel:a trunc:item_a:0:40");
    let told = bench.told();
    assert!(told.contains(&truncated(1, 40)), "{told:?}");
}

#[test]
fn a_late_start_that_names_no_reply_in_progress_leaves_the_one_playing() {
    let mut bench = call();
    bench.feed("created:a started:a ok:a stopped:a created:b started:b ok:b");
    for late in ["started:a", "started:never"] {
        bench.feed(late);
        bench.media(frame());
    }
    let told = bench.told();
    assert_eq!(audio(&told), [(2, 0, 320), (2, 20, 320)]);
    assert!(!told.contains(&reply_end(2, false)), "still played");
    bench.feed("stopped:b");
    assert_eq!(bench.told(), [reply_end(2, false)]);
}

#[test]
fn on_a_call_a_reply_ends_when_the_provider_stopped_playing_it_and_its_tool_result_goes_then() {
    let mut bench = call();
    bench.feed("created:a started:a call:a:c1 ok:a");
    bench.answer(1, "c1");
    bench.media(frame());
    let told = bench.told();
    assert_eq!(audio(&told), [(1, 0, 320)], "still played");
    assert!(reply_ends(&told).is_empty() && bench.sent().is_empty());
    bench.feed("stopped:a");
    bench.assert_kinds(0, &["conversation.item.create", "response.create"]);
    bench.feed("created:b ok:b");
    let q = LiveEvent::ToolCallEnded {
        reply: 1,
        call: "c1".into(),
        end: CallEnd::Queued,
    };
    let w = [
        reply_end(1, false),
        q,
        LiveEvent::ReplyStarted { reply: 2 },
        reply_end(2, false),
    ];
    assert_eq!(bench.told(), w);

    let given = json!({"type": "conversation.item.added", "item": {"type": "function_call_output", "call_id": "c1"}});
    let mut bench = call();
    bench.feed("created:a call:a:c1 ok:a");
    bench.read([given]);
    let cmd = bench.answer(1, "c1");
    let told = bench.told();
    assert!(told.contains(&ended_call("c1", CallClosed::Withdrawn, false)));
    assert!(told.contains(&unknown_call(cmd, "c1")) && bench.sent().is_empty());
}

fn after_a_cut<W: LiveWire>(make: impl Fn() -> Bench<Realtime<W>>) {
    let mut words = make();
    words.feed("created:a");
    words.cut(1, 0);
    words.feed("said:a:late cancel:a said:a:late");
    let told = words.told();
    let n = count(&told, |e| matches!(e, LiveEvent::Said { reply: 1, .. }));
    assert_eq!(n, 1, "{told:?}");
    let rows = [
        ("completed", false, true),
        ("incomplete", false, true),
        ("failed", false, true),
        ("cancelled", false, false),
        ("completed", true, false),
        ("cancelled", true, false),
    ];
    for ((st, before, takes), after) in rows.iter().flat_map(|r| [(*r, 0), (*r, 2)]) {
        let mut bench = make();
        bench.feed("created:a call:a:c1");
        let cuts = u8::from(before) | after;
        let got = bench.owed("c1", wire(&format!("done:a:{st}")), cuts);
        assert_eq!(got, takes, "{st} {cuts}");
    }
}

#[test]
fn a_cut_replys_words_are_told_until_its_end_and_a_cut_after_an_end_changes_no_call() {
    after_a_cut(|| ready(false));
    after_a_cut(call);
}

/// Nothing else may ask for a reply: a result makes the model speak, and an application
/// may not want that for a reply that failed.
#[test]
fn calls_of_replies_that_did_not_complete_make_room_first() {
    // Among replies that completed, the oldest still goes first.
    for (status, closed) in [
        ("incomplete", ["c1", "c2"]),
        ("failed", ["c1", "c2"]),
        ("completed", ["c0", "c1"]),
    ] {
        let mut bench = ready(false);
        bench.feed("created:r0 call:r0:c0 ok:r0");
        for n in 1..=9 {
            bench.feed(&format!("created:r{n} call:r{n}:c{n} done:r{n}:{status}"));
        }
        let evicted = |event| match event {
            LiveEvent::ToolCallEnded { call, end, .. } => {
                let why = CallClosed::Evicted;
                assert_eq!(end, CallEnd::Closed { why, unsent: false });
                Some(call)
            }
            _ => None,
        };
        let evicted: Vec<_> = bench.told().into_iter().filter_map(evicted).collect();
        assert_eq!(evicted, closed, "{status}");
        bench.assert_kinds(1, &[]);
        // One that still has its place takes a result.
        bench.answer(4, "c3");
        bench.assert_kinds(1, &["conversation.item.create", "response.create"]);
    }
}

#[test]
fn a_sideband_sets_what_its_setup_holds_steers_the_call_and_refuses_what_is_the_calls() {
    let bare = LiveSetup {
        model: "gpt-realtime-mini".into(),
        ..Default::default()
    };
    let empty = json!({"type": "session.update", "session": {"type": "realtime"}});
    assert_eq!(Bench::open(Realtime::sideband(bare)).sent(), [empty]);

    let mut bench = Bench::open(Realtime::sideband(setup()));
    let checks = [
        ("/session/instructions", json!("Be brief.")),
        ("/session/tools/0/name", json!("get_weather")),
        ("/session/audio/output/voice", json!("marin")),
    ];
    assert_ptrs(
        &bench.sent()[0],
        &checks,
        "/session/audio/input /session/output_modalities",
    );
    let early = bench.say("early");
    bench.media(LiveMedia::EndOfSpeech);
    bench.assert_not_ready(early);
    bench.feed("session:updated");
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));

    bench.feed("created:a started:a delta:a:4800");
    bench.media(mic());
    bench.media(LiveMedia::EndOfSpeech);
    bench.cut(1, 0);
    bench.media(frame());
    let told = bench.told();
    assert_eq!(
        (unsupported(&told), audio(&told), bench.sent().len()),
        (4, vec![], 1)
    );

    bench.feed("call:a:c1 ok:a");
    let reply = bench.told().into_iter().find_map(|e| match e {
        LiveEvent::ToolCall { reply, call, .. } if call == "c1" => Some(reply),
        _ => None,
    });
    bench.answer(reply.expect("sideband tool call"), "c1");
    bench.say("Say goodbye.");
    // Only one reply is asked for at a time: the provider would refuse the other.
    let steered = ["conversation.item.create", "response.create"].repeat(2);
    bench.assert_kinds(1, steered.split_at(2).0);
    bench.feed("created:b ok:b");
    bench.assert_kinds(1, &steered);
    assert_eq!(bench.ptr(1, "/item/call_id"), Some(json!("c1")));
}

#[test]
fn a_reply_the_provider_does_not_name_is_not_begun_and_no_unnamed_event_is_its() {
    let mut bench = ready(false);
    bench.read([
        json!({"type": "response.created", "response": {}}),
        json!({"type": "response.output_audio_transcript.delta", "delta": "whose"}),
        json!({"type": "response.output_audio.delta", "delta": encode(&[1; 480])}),
    ]);
    assert_eq!((bench.told(), bench.held()), (vec![], 1));
}

#[test]
fn a_startup_language_joins_the_transcription_settings_and_raw_ones_may_not_race_it() {
    use crate::providers::{gemini::live::GeminiLive, openai::gpt_live::GptLive};
    let tr = "/session/audio/input/transcription";
    let mut typed = setup_extra(
        json!({"audio": {"input": {"transcription": {"model": "whisper-1", "prompt": "names"}}}}),
    );
    typed.input_language = Some(tag("fr"));
    let mut bench = open_ready(Realtime::new(typed.clone()));
    let w_fr = json!({"model": "whisper-1", "prompt": "names", "language": "fr"});
    assert_eq!(bench.ptr(0, tr), Some(w_fr));
    bench.native(RealtimeControl::SetLanguage(tag("es")));
    let w_es = json!({"model": "whisper-1", "language": "es"});
    assert_eq!(bench.ptr(1, tr), Some(w_es));
    let def = json!({"model": "gpt-4o-mini-transcribe"});
    assert_eq!(ready(false).ptr(0, tr), Some(def));

    let mut hint = setup();
    hint.input_language = Some(tag("fr"));
    let mut xai = Bench::open(crate::providers::xai::live::new(hint));
    xai.feed("conv:created");
    assert_eq!(xai.ptr(0, tr), Some(json!({"language_hint": "fr"})));

    let offer = for_call_8k(typed.clone()).1;
    let lang = offer.pointer("/audio/input/transcription/language");
    assert_eq!(lang, Some(&json!("fr")));
    let plain = LiveSetup {
        model: "models/gemini-live".into(),
        ..Default::default()
    };
    let mut rec = plain.clone();
    rec.input_language = Some(tag("fr"));
    let gem = GeminiLive::new(plain).with_setup_recovery(rec);
    assert_setup_err(
        Realtime::sideband(typed.clone()).validate_setup(),
        "input_language",
        "sb",
    );
    assert_setup_err(
        GptLive::new(typed).validate_setup(),
        "input_language",
        "gpt",
    );
    assert_setup_err(gem.validate_setup(), "input_language", "gemini");
    for s in [
        r#"{"audio":{"input":{"transcription":{"language":"de"}}}}"#,
        r#"{"audio":{"input":{"transcription":{"language_hint":"de"}}}}"#,
        r#"{"audio":{"input":{"transcription":null}}}"#,
        r#"{"audio":{"input":false}}"#,
        r#"{"audio":null}"#,
    ] {
        let extra = parse(s);
        let mut raw = setup_extra(extra.clone());
        if extra.pointer("/audio/input/transcription").is_some() {
            assert!(Realtime::new(raw.clone()).validate_setup().is_ok(), "{s}");
        } else {
            assert!(
                Realtime::sideband(raw.clone()).validate_setup().is_ok(),
                "{s}"
            );
        }
        raw.input_language = Some(tag("fr"));
        assert_setup_err(Realtime::new(raw.clone()).validate_setup(), "extra", s);
    }
}

#[test]
fn a_replayed_session_update_cannot_accept_another_language_command() {
    let mut s = setup();
    s.input_language = Some(tag("fr"));
    let mut bench = Bench::open(Realtime::new(s));
    let startup = echo_model("startup", "gpt-4o-mini-transcribe");
    bench.feed("session:created");
    bench.read([startup.clone()]);
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));
    let (first, second) = (bench.native(french()), bench.native(french()));
    bench.read([echo("e1"), echo("e1"), startup]);
    assert_eq!(bench.told(), [accepted(first, "e1")]);
    let model = bench.session.machine().transcription_model.as_deref();
    assert_eq!(model, Some("whisper-1"));
    bench.read([echo("e2")]);
    assert_eq!(bench.told(), [accepted(second, "e2")]);
}

#[test]
fn a_language_receipt_needs_its_own_control_frame_handed_over() {
    let link = crate::kit::Memory::<LiveSocket>::default();
    let session = LinkSession::from_opened(Realtime::new(setup()).manual_turns(), link.ordered());
    let mut bench = Bench::on(session, link, Default::default());
    let _ = bench.turn();
    bench.feed("session:created session:updated");
    assert!(matches!(bench.told().as_slice(), [LiveEvent::Ready { .. }]));
    let first = bench.native(french());
    bench.block();
    let second = bench.native(french());
    bench.media(LiveMedia::EndOfSpeech);
    assert!(matches!(
        bench.link.script().sent.as_slice(),
        [.., (LiveLane::Audio, _), (LiveLane::Audio, _)]
    ));
    assert_eq!(bench.session.pending(LiveLane::Control), 1);
    bench.read([echo("first"), echo("early")]);
    assert_eq!(bench.told(), [accepted(first, "first")]);
    bench.unblock();
    bench.read([echo("early"), echo("second")]);
    assert_eq!(bench.told(), [accepted(second, "second")]);
}

/// Each item goes out under its command's id, a result also where it waited
/// for its reply to end, and an error by that id is the command's refusal.
#[test]
fn a_refused_item_is_told_with_its_command_once() {
    let strict = LiveOptions {
        error_policy: ErrorPolicy::strict(),
        ..Default::default()
    };
    let mut bench = open_ready(Realtime::new(setup()).with_options(strict));
    bench.feed("created:a call:a:c");
    let past = ConversationItem::FunctionCallOutput {
        call_id: "past".into(),
        output: "x".into(),
    };
    bench.answer(1, "c");
    bench.say("hello");
    bench.native(RealtimeControl::Append(past));
    bench.feed("ok:a");
    let _ = bench.told();
    let sent = bench.sent();
    let items = sent
        .iter()
        .filter(|frame| text(frame, "/type") == "conversation.item.create");
    let ids: Vec<_> = items.map(|item| text(item, "/event_id")).collect();
    assert_eq!(ids, ["rt-3", "rt-1", "rt-2"]);
    for id in ids {
        let error = json!({"type": "error", "error": {"message": "no", "event_id": id}});
        bench.read([error]);
        let told = bench.told();
        assert!(
            matches!(told.as_slice(), [LiveEvent::Refused { command, .. }]
                if format!("rt-{command}") == id),
            "{told:?}"
        );
    }
    // Of a call it does not know, OpenAI gives no id, and only its message says which.
    let past = |call: &str| {
        let (call_id, output) = (call.into(), "x".into());
        RealtimeControl::Append(ConversationItem::FunctionCallOutput { call_id, output })
    };
    let asked = [bench.native(past("call_1")), bench.native(past("call_12"))];
    let _ = bench.told();
    let unknown = |call: &str| {
        let message = format!("Tool call ID '{call}' not found in conversation.");
        json!({"type": "error", "error": {"code": "invalid_tool_call_id", "message": message, "event_id": null}})
    };
    bench.read([unknown("call_12"), unknown("call_1")]);
    let told = bench.told();
    assert!(
        matches!(told.as_slice(), [LiveEvent::Refused { command: one, .. }, LiveEvent::Refused { command: two, .. }]
            if [*two, *one] == asked),
        "{told:?}"
    );
    assert_eq!(bench.link.script().closed, None);
    let mut xai = open_ready(Realtime::new(setup()).with_dialect(RealtimeDialect::Xai));
    xai.say("hello");
    let sent = xai.sent();
    assert!(sent.iter().all(|frame| frame.get("event_id").is_none()));
}

#[test]
fn a_queued_language_command_can_time_out_but_not_take_a_provider_error() {
    let deadline = Duration::from_millis(100);
    let opts = LiveOptions {
        receipt_deadline: Some(deadline),
        ..Default::default()
    };
    let mut bench = open_ready(Realtime::new(setup()).with_options(opts));
    let sent = bench.native(french());
    bench.block();
    let queued = bench.native(french());
    let err = |id| json!({"type": "error", "error": {"client_event_id": format!("rt-{id}"), "message": "no"}});
    bench.read([err(sent), err(queued)]);
    let told = bench.told();
    let matched = matches!(told.as_slice(), [LiveEvent::Refused { command, error: LiveError::Provider { .. } }, LiveEvent::Error(LiveError::Provider { .. })] if *command == sent);
    assert!(matched, "{told:?}");
    bench.clock.advance(deadline);
    let _ = bench.turn();
    assert_eq!(bench.told(), [refused(queued, LiveError::ReceiptTimedOut)]);
    bench.unblock();
    bench.read([echo("late")]);
    assert!(bench.told().is_empty());
}

#[test]
fn extra_cannot_erase_socket_formats_even_without_a_language() {
    for s in [
        r#"{"audio":null}"#,
        r#"{"audio":{"input":false}}"#,
        r#"{"audio":{"output":[]}}"#,
    ] {
        let raw = LiveSetup {
            extra: Some(parse(s)),
            ..Default::default()
        };
        assert_setup_err(Realtime::new(raw).validate_setup(), "extra", s);
    }
}

#[test]
fn ready_reports_each_echoed_format_and_the_machine_takes_it_as_its_own() {
    use AudioFormat::{G711A, G711Mu};
    let (pcm_16k, pcm_48k) = (AudioFormat::PCM_16K, AudioFormat::PCM_48K);
    let f = |t: &str, r: u64| {
        if r > 0 {
            json!({"type": t, "rate": r})
        } else {
            json!({"type": t})
        }
    };
    let io = |i: Value, o: Value| json!({"input": {"format": i}, "output": {"format": o}});
    let f16 = Some(pcm_16k);
    let (p16, p48, mu) = (
        f("audio/pcm", 16_000),
        f("audio/pcm", 48_000),
        f("audio/pcmu", 0),
    );
    let (a8, p0) = (
        f("audio/pcma", 8_000),
        json!({"type": "audio/pcm", "rate": 0}),
    );
    let cases = [
        (io(p16.clone(), p16), f16, f16),
        (io(mu, p48), Some(G711Mu), Some(pcm_48k)),
        (json!({"output": {"format": a8}}), None, Some(G711A)),
        (io(p0, f("audio/pcm", 0)), None, None),
        (io(f("audio/pcmu", 16_000), json!("pcm16")), None, None),
    ];
    for (audio, input, output) in cases {
        let m = crate::providers::xai::live::new(setup()).with_audio_format(pcm_16k);
        let mut bench = Bench::open(m);
        bench.feed("conv:created delta:early:960");
        bench.read([json!({"type": "session.updated", "session": {"audio": audio}})]);
        assert_eq!(
            bench.told(),
            [ready_ev(None, String::new(), input, output)],
            "{audio}"
        );
        let (input, output) = (input.or(f16), output.or(f16));
        let m = bench.session.machine();
        assert_eq!((Some(m.input_format()), m.held()), (input, 0));
        bench.feed("created:a delta:a:960");
        bench.read([json!({"type": "session.updated", "session": {"audio": {"output": {"format": f("audio/pcm", 8_000)}}}})]);
        let chunk = bench.told().into_iter().find_map(|e| match e {
            LiveEvent::Audio(c) => Some(c.format),
            _ => None,
        });
        let out_fmt = bench.session.machine().output_format();
        assert_eq!((chunk, Some(out_fmt)), (output, output));
    }
}

#[test]
fn transcripts_carry_their_item_part_and_whether_they_are_whole() {
    let mut bench = open_ready(Realtime::new(setup()).with_raw_events(true));
    let heard = [
        ("delta", "one", Some("Same ")),
        ("delta", "two", Some("Same")),
        ("delta", "one", Some("words")),
        ("completed", "one", Some("Same words.")),
        ("completed", "one", Some("Same words.")),
        ("completed", "two", Some("")),
        ("completed", "three", None),
        ("delta", "", Some("?")),
    ];
    bench.read(heard.map(|(k, item, text)| {
        let f = if k == "delta" { "delta" } else { "transcript" };
        json!({"type": format!("conversation.item.input_audio_transcription.{k}"), "item_id": item, "content_index": 0, f: text})
    }));
    let said = |k: &str, s: &str, r: &str, t: &str| {
        let f = if s == "done" { "transcript" } else { "delta" };
        json!({"type": format!("response.{k}.{s}"), "response_id": r, "item_id": "out", f: t})
    };
    let (o, l) = ("output_audio_transcript", "audio_transcript");
    bench.feed("created:r1");
    bench.read([said(o, "delta", "r1", "Hi"), said(l, "delta", "r1", "!")]);
    bench.feed("ok:r1");
    bench.read([said(o, "delta", "r1", "late")]);
    bench.feed("created:r2");
    bench.read([
        said(o, "done", "r1", "Hi there!"),
        said(l, "done", "gone", "Lost."),
    ]);
    let mut told = Vec::new();
    for e in bench.told() {
        match e {
            LiveEvent::Heard {
                item,
                content_index: i,
                text,
                done,
            } => told.push(format!("h {item:?} {i:?} {text:?} {done}")),
            LiveEvent::Said {
                reply: r,
                item,
                content_index: i,
                text,
                done,
            } => told.push(format!("s {r} {item:?} {i:?} {text:?} {done}")),
            LiveEvent::Raw(raw) => told.push(format!("raw {}", raw.kind)),
            _ => {}
        }
    }
    let m = "raw conversation.item.input_audio_transcription.delta";
    let want = [
        r#"h Some("one") Some(0) "Same " false"#,
        m,
        r#"h Some("two") Some(0) "Same" false"#,
        m,
        r#"h Some("one") Some(0) "words" false"#,
        m,
        r#"h Some("one") Some(0) "Same words." true"#,
        r#"h Some("one") Some(0) "Same words." true"#,
        r#"h Some("two") Some(0) "" true"#,
        r#"h None Some(0) "?" false"#,
        m,
        r#"s 1 Some("out") None "Hi" false"#,
        r#"s 1 Some("out") None "!" false"#,
        r#"s 1 Some("out") None "Hi there!" true"#,
        "raw response.output_audio_transcript.done",
        "raw response.audio_transcript.done",
    ];
    assert_eq!(told, want);
}

#[test]
fn a_repeated_speech_start_touches_no_newer_reply() {
    let starts = |b: &mut Bench<Realtime>| -> Vec<Option<String>> {
        b.told()
            .into_iter()
            .filter_map(|e| match e {
                LiveEvent::PersonStarted { item } => Some(item),
                _ => None,
            })
            .collect()
    };
    let mut bench = ready(false);
    bench.feed("created:a delta:a:9600 speech:A cancel:a created:b delta:b:9600 speech:A");
    assert_eq!(starts(&mut bench), [Some("A".to_owned())]);
    bench.cut(2, 50);
    assert_eq!(bench.count_sent("response.cancel"), 1);
    bench.feed("created:c delta:c:9600 speech:B");
    bench.cut(3, 50);
    assert_eq!(bench.count_sent("response.cancel"), 1);
    bench.feed("speech speech:");
    assert_eq!(starts(&mut bench), [Some("B".to_owned()), None, None]);
    let fill: String = (0..64).map(|n| format!("speech:n{n} ")).collect();
    bench.feed(&fill);
    bench.feed("speech:A");
    assert_eq!(starts(&mut bench).last(), Some(&Some("A".to_owned())));
}
#[test]
fn done_only_after_text_negotiation_reaches_one_sink() {
    let mut peer = open_ready(Realtime::new(setup_extra(
        json!({"output_modalities":["text"]}),
    )));
    let frames = peer.sent();
    assert_eq!(
        frames
            .first()
            .and_then(|f| f.pointer("/session/output_modalities")),
        Some(&json!(["text"]))
    );
    peer.feed("created:a");
    peer.read([json!({"type":"response.output_text.done","response_id":"a","text":"one"})]);
    peer.feed("ok:a created:b");
    peer.read([
        json!({"type":"response.output_text.done","response_id":"a","text":"stale"}),
        json!({"type":"response.output_text.delta","response_id":"b","delta":"tw"}),
        json!({"type":"response.output_text.done","response_id":"b","text":"two"}),
    ]);
    let events = peer.told();
    let spoken: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            LiveEvent::Said {
                reply,
                text,
                done: true,
                ..
            } => Some((*reply, text.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(spoken, [(1, "one"), (2, "two")]);
}
#[test]
fn reply_modality_survives_session_changes_and_overrides() {
    let mut peer = ready(false);
    peer.feed("created:a");
    peer.read([
        json!({"type":"session.updated","session":{"output_modalities":["text"]}}),
        json!({"type":"response.created","response":{"id":"b"}}),
        json!({"type":"response.created","response":{"id":"c","output_modalities":["audio"]}}),
        json!({"type":"response.output_text.done","response_id":"a","text":"preview"}),
        json!({"type":"response.output_audio_transcript.done","response_id":"a","transcript":"spoken"}),
        json!({"type":"response.output_text.done","response_id":"c","text":"preview"}),
        json!({"type":"response.output_audio_transcript.done","response_id":"c","transcript":"override"}),
        json!({"type":"session.updated","session":{"output_modalities":["audio"]}}),
        json!({"type":"response.output_text.done","response_id":"b","text":"read"}),
    ]);
    let events = peer.told();
    let finals: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            LiveEvent::Said {
                reply,
                text,
                done: true,
                ..
            } => Some((*reply, text.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(finals, [(1, "spoken"), (3, "override"), (2, "read")]);
}

#[test]
fn ordinary_raw_opt_in_does_not_expose_terminal_output() {
    let mut peer = open_ready(Realtime::new(setup()).with_raw_events(true));
    peer.feed("created:a");
    peer.read([json!({"type":"response.done","response":{"id":"a","status":"completed","output":[{"text":"synthetic-canary"}],"usage":{"total_tokens":9}}})]);
    assert!(
        !peer
            .told()
            .iter()
            .any(|event| matches!(event,LiveEvent::Raw(frame) if frame.kind == "response.done"))
    );
}

#[test]
fn appending_history_cannot_answer_a_live_call() {
    let history = || {
        RealtimeControl::Append(ConversationItem::FunctionCallOutput {
            call_id: "c".into(),
            output: "old".into(),
        })
    };
    let mut peer = Bench::open(Realtime::new(setup()));
    let early = peer.native(history());
    assert_eq!(peer.told(), [refused(early, LiveError::NotReady)]);
    peer.feed("session:created session:updated created:r call:r:c");
    let before = peer.sent().len();
    let collision = peer.native(history());
    peer.drain();
    assert_eq!(peer.sent().len(), before);
    assert!(
        peer.told()
            .iter()
            .any(|e| matches!(e, LiveEvent::Refused { command, .. } if *command == collision))
    );
    peer.answer(1, "c");
    peer.feed("ok:r");
    peer.assert_kinds(before, &["conversation.item.create", "response.create"]);
    assert_eq!(peer.ptr(before, "/item/output"), Some(json!("sunny")));
}

#[test]
fn text_output_requires_the_openai_dialect() {
    let machine = crate::providers::xai::live::new(LiveSetup::default()).text_output();
    assert_setup_err(machine.validate_setup(), "output_modalities", "xAI");
}

#[test]
fn text_replies_exclude_track_playback_and_raw_audio() {
    let created =
        json!({"type":"response.created","response":{"id":"t","output_modalities":["text"]}});
    let mut peer = open_ready(Realtime::new(setup()).with_raw_events(true));
    peer.read([created.clone()]);
    peer.feed("delta:t:24");
    assert!(
        !peer
            .told()
            .iter()
            .any(|e| matches!(e, LiveEvent::Audio(_) | LiveEvent::Raw(_)))
    );
    let mut track = call();
    track.read([created]);
    track.feed("started:t");
    track.media(frame());
    track.feed("ok:t");
    assert_eq!(
        track.told(),
        [LiveEvent::ReplyStarted { reply: 1 }, reply_end(1, false)]
    );
}

#[test]
fn terminal_calls_join_deltas_without_a_second_tool_round() {
    let mut peer = open_ready(Realtime::new(setup()).manual_turns().with_terminal_calls());
    peer.feed("created:a call:a:c1");
    let done = json!({"type":"response.done","response":{"id":"a","status":"completed","output":[
        {"type":"function_call","call_id":"c1","name":"get_weather","arguments":"{}"},
        {"type":"function_call","call_id":"c2","name":"get_weather","arguments":"{}"}
    ]}});
    peer.read([done.clone(), done]);
    let events = peer.told();
    let calls: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            LiveEvent::ToolCall { reply: 1, call, .. } => Some(call.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(calls, ["c1", "c2"]);
    peer.answer(1, "c1");
    assert_eq!(peer.count_sent("response.create"), 0);
    peer.answer(1, "c2");
    assert_eq!(peer.count_sent("response.create"), 1);
    assert_eq!(peer.count_sent("conversation.item.create"), 2);
}

/// The provider's recordings name every call, so the frame without a name is written here.
#[test]
fn a_call_its_argument_event_leaves_unnamed_is_named_by_the_final_report() {
    let named = |mut peer: Bench<Realtime>| {
        peer.feed("created:a");
        peer.read([
            json!({"type":"response.function_call_arguments.done","response_id":"a",
                "call_id":"c1","arguments":"{}"}),
            json!({"type":"response.done","response":{"id":"a","status":"completed","output":[
                {"type":"function_call","call_id":"c1","name":"get_weather","arguments":"{}"}
            ]}}),
        ]);
        let called = |event| match event {
            LiveEvent::ToolCall { name, .. } => Some(name),
            _ => None,
        };
        let names: Vec<_> = peer.told().into_iter().filter_map(called).collect();
        peer.answer(1, "c1");
        assert_eq!(peer.count_sent("conversation.item.create"), 1);
        names
    };
    let machine = Realtime::new(setup()).with_terminal_calls();
    assert_eq!(named(open_ready(machine)), ["get_weather"]);
    // Where no report is read, the call is still told: the model waits for a result.
    assert_eq!(named(ready(false)), [""]);
}

#[test]
fn identical_words_need_different_playback_and_usage_belongs_to_one_reply() {
    let mut peer = ready(true);
    peer.feed("created:a");
    peer.read([
        json!({"type":"response.created","response":{"id":"b","output_modalities":["text"]}}),
        json!({"type":"response.output_text.done","response_id":"b","text":"same"}),
        json!({"type":"response.output_audio_transcript.done","response_id":"a","transcript":"same"}),
        json!({"type":"response.done","response":{"id":"b","status":"completed","usage":{"total_tokens":9,"input_tokens":6,"output_tokens":0}}}),
        json!({"type":"response.done","response":{"id":"b","status":"completed","usage":{"total_tokens":11}}}),
    ]);
    let mut synthesized = Vec::new();
    let mut billed = Vec::new();
    for event in peer.told() {
        let machine = peer.session.machine();
        match event {
            LiveEvent::Said {
                reply,
                done: true,
                text,
                ..
            } if machine.reply_output(reply) == Some(ReplyOutput::Text) => {
                synthesized.push((reply, text))
            }
            LiveEvent::ReplyEnded { reply, .. } => billed.push((reply, machine.reply_usage(reply))),
            _ => (),
        }
    }
    assert_eq!(synthesized, [(2, "same".to_owned())]);
    assert_eq!(
        billed,
        [(
            2,
            Some(ReplyUsage {
                total_tokens: Some(9),
                input_tokens: Some(6),
                output_tokens: Some(0)
            })
        )]
    );
    let machine = peer.session.machine();
    assert_eq!(machine.reply_output(1), Some(ReplyOutput::Audio));
    assert_eq!(machine.reply_output(99), None);
    assert_eq!(machine.reply_usage(1), None);
}

/// A session that skips what it cannot read goes on also where that was the start of a
/// reply. No recording holds such a frame.
#[test]
fn a_reply_whose_start_was_skipped_begins_at_its_next_frame() {
    let open_with = |machine: Realtime| {
        let options = LiveOptions {
            skip_unreadable: true,
            ..LiveOptions::default()
        };
        open_ready(machine.with_options(options))
    };
    let open = || open_with(Realtime::new(setup()));
    let skip = |bench: &mut Bench<Realtime>| {
        let frame = r#"{"type":"response.created","response":"#.to_owned();
        let frame = crate::link::Recv::Frame(LiveLane::Control, frame);
        bench.link.script().inbound.push_back(frame);
        let _turned = bench.turn();
        let told = bench.told();
        let [LiveEvent::Error(LiveError::Unreadable { .. })] = told.as_slice() else {
            panic!("{told:?}");
        };
    };
    let asked = || {
        let mut bench = open();
        bench.say("hello");
        skip(&mut bench);
        bench
    };
    let next = ["conversation.item.create", "response.create"];

    let mut bench = asked();
    bench.feed("delta:a:480 call:a:c1 ok:a");
    let told = bench.told();
    assert_eq!(told.first(), Some(&LiveEvent::ReplyStarted { reply: 1 }));
    assert_eq!(audio(&told), [(1, 0, 480)]);
    let called = |event: &LiveEvent| matches!(event, LiveEvent::ToolCall { reply: 1, .. });
    assert_eq!(count(&told, called), 1);
    assert_eq!(told.last(), Some(&reply_end(1, false)));
    bench.answer(1, "c1");
    bench.assert_kinds(3, &next);

    // Where its end is all that is left of it, what waits still goes.
    let mut bench = asked();
    bench.say("and then");
    bench.assert_kinds(3, &[]);
    bench.feed("ok:a");
    bench.assert_kinds(3, &next);

    // What the provider refused during it is asked for once it has ended.
    let mut bench = open_with(Realtime::new(setup()).manual_turns());
    bench.say("hello");
    bench.media(LiveMedia::EndOfSpeech);
    skip(&mut bench);
    bench.feed("busy delta:a:480");
    bench.assert_kinds(5, &[]);
    bench.feed("ok:a");
    bench.assert_kinds(5, &["response.create"]);
    bench.feed("created:b ok:b");
    bench.assert_kinds(6, &[]);

    // Also where a request was owed already: they spoke on after one that was refused.
    let mut bench = open_with(Realtime::new(setup()).manual_turns());
    bench.feed("created:a");
    bench.media(LiveMedia::EndOfSpeech);
    bench.feed("busy");
    bench.media(LiveMedia::Activity(Activity::Started));
    bench.feed("ok:a");
    bench.media(LiveMedia::EndOfSpeech);
    bench.told();
    skip(&mut bench);
    bench.media(LiveMedia::EndOfSpeech);
    bench.feed("busy delta:b:480");
    bench.assert_kinds(7, &[]);
    bench.feed("ok:b");
    bench.assert_kinds(7, &["response.create"]);

    // What it refused during an earlier one is answered by this one.
    let mut bench = open();
    bench.feed("created:a call:a:c1 ok:a");
    bench.answer(1, "c1");
    bench.feed("created:b busy speech cancel:b");
    bench.read([json!({"type": "input_audio_buffer.speech_stopped"})]);
    bench.told();
    skip(&mut bench);
    bench.feed("delta:c:480 ok:c");
    bench.assert_kinds(1, &next);

    // A skipped frame brings back no reply that is known.
    let mut bench = open();
    bench.feed("created:a delta:a:480");
    bench.cut(1, 0);
    bench.feed("cancel:a");
    bench.told();
    skip(&mut bench);
    bench.feed("delta:a:480 cancel:a");
    assert_eq!(bench.told(), []);
}

#[test]
fn a_repeated_member_nobody_asked_for_cannot_end_the_session() {
    for frame in [
        r#"{"type":"response.done","response":{"id":"a","status":"completed","usage":{"total_tokens":1,"total_tokens":2}}}"#,
        r#"{"type":"response.done","response":{"id":"a","status":"completed","usage":{},"usage":{}}}"#,
        r#"{"type":"response.done","response":{"id":"a","status":"completed","output":[],"output":[]}}"#,
        r#"{"type":"conversation.item.added","item":{"type":"message","status":"a","status":"b"}}"#,
        r#"{"type":"conversation.item.done","item":{"type":"function_call","name":"a","name":"b","arguments":"","arguments":""}}"#,
    ] {
        let mut peer = ready(true);
        peer.feed("created:a");
        let inbound = crate::link::Recv::Frame(crate::live::LiveLane::Control, frame.to_owned());
        peer.link.script().inbound.push_back(inbound);
        let turn = peer.turn();
        assert!(
            matches!(
                turn,
                std::task::Poll::Ready(Ok(std::ops::ControlFlow::Continue(())))
            ),
            "{frame}: {turn:?}"
        );
    }
}

#[test]
fn a_malformed_call_neither_hides_usage_nor_ends_a_reply_that_takes_no_calls() {
    let bad = |status: &str| {
        format!(
            r#"{{"type":"response.done","response":{{"id":"a","status":"{status}","usage":{{"total_tokens":3}},"output":[{{"type":"function_call","name":"f","name":"g"}}]}}}}"#
        )
    };
    for (terminal, status, survives) in [
        (false, "completed", true),
        (true, "cancelled", true),
        (true, "completed", false),
    ] {
        let machine = Realtime::new(setup()).manual_turns();
        let mut peer = open_ready(if terminal {
            machine.with_terminal_calls()
        } else {
            machine
        });
        peer.feed("created:a");
        let inbound = crate::link::Recv::Frame(crate::live::LiveLane::Control, bad(status));
        peer.link.script().inbound.push_back(inbound);
        let turn = peer.turn();
        let went_on = matches!(&turn, std::task::Poll::Ready(Ok(_)));
        assert_eq!(went_on, survives, "{terminal} {status}: {turn:?}");
        let usage = peer.session.machine().reply_usage(1);
        assert_eq!(usage.and_then(|u| u.total_tokens), Some(3));
    }
}

#[test]
fn a_session_that_wants_reported_calls_fails_on_a_report_it_cannot_read() {
    let mut peer = open_ready(Realtime::new(setup()).manual_turns().with_terminal_calls());
    peer.feed("created:a");
    let frame = r#"{"type":"response.done","response":{"id":"a","status":"completed","output":[],"output":[]}}"#;
    let inbound = crate::link::Recv::Frame(crate::live::LiveLane::Control, frame.to_owned());
    peer.link.script().inbound.push_back(inbound);
    assert!(matches!(peer.turn(), std::task::Poll::Ready(Err(_))));
}

#[test]
fn a_repeated_report_adds_no_call_while_the_track_still_plays_the_reply() {
    let mut peer = open_ready(for_call_8k(setup()).0.with_terminal_calls());
    peer.feed("created:a started:a");
    let done = |id: &str| {
        json!({"type":"response.done","response":{"id":"a","status":"completed","output":[
            {"type":"function_call","call_id":id,"name":"get_weather","arguments":"{}"}
        ]}})
    };
    peer.read([done("first"), done("late")]);
    let calls = peer.told().into_iter().filter_map(|event| match event {
        LiveEvent::ToolCall { call, .. } => Some(call),
        _ => None,
    });
    assert_eq!(calls.collect::<Vec<_>>(), ["first"]);
}

/// Without a playback position the provider keeps what the reply said.
#[test]
fn a_cancel_stops_a_reply_and_erases_none_of_it() {
    let mut bench = Bench::open(Realtime::new(LiveSetup {
        model: "m".into(),
        ..LiveSetup::default()
    }));
    bench.feed("session:created session:updated created:r1 delta:r1:4800 call:r1:c1");
    let _started = bench.told();
    let before = bench.sent().len();
    bench.native(RealtimeControl::Cancel { reply: 1 });
    bench.native(RealtimeControl::Cancel { reply: 1 });
    bench.assert_kinds(before, &["response.cancel"]);
    let told = bench.told();
    assert!(
        matches!(told.as_slice(), [
            LiveEvent::ToolCallEnded { call, .. },
            LiveEvent::NotTruncated { reply: 1 }
        ] if call == "c1"),
        "{told:?}"
    );
    // The rest of the reply is held back, and it ends as cut.
    bench.feed("delta:r1:4800 cancel:r1 created:r2 ok:r2");
    let told = bench.told();
    assert!(
        !told.iter().any(|e| matches!(e, LiveEvent::Audio(_))),
        "{told:?}"
    );
    let cut = |e: &LiveEvent| {
        matches!(
            e,
            LiveEvent::ReplyEnded {
                reply: 1,
                status: ReplyStatus::Cut,
                ..
            }
        )
    };
    assert_eq!(told.iter().filter(|e| cut(e)).count(), 1);
    // One that finished generating needs no cancel.
    let before = bench.sent().len();
    bench.native(RealtimeControl::Cancel { reply: 2 });
    bench.native(RealtimeControl::Cancel { reply: 9 });
    assert_eq!(bench.sent().len(), before);
    assert!(matches!(
        bench.told().last(),
        Some(LiveEvent::Refused {
            error: LiveError::UnknownReply(9),
            ..
        })
    ));

    let mut side = Bench::open(Realtime::sideband(LiveSetup::default()));
    side.feed("session:updated");
    let _ready = side.told();
    side.native(RealtimeControl::Cancel { reply: 1 });
    assert!(matches!(
        side.told().as_slice(),
        [LiveEvent::Refused {
            error: LiveError::Unsupported(_),
            ..
        }]
    ));
}

/// The clock runs only while the provider owes a reply: a person may be quiet, and a
/// tool slow, for as long as they like.
#[test]
fn a_provider_that_falls_silent_on_a_reply_it_owes_ends_the_session() {
    let limit = Duration::from_secs(20);
    let short = limit - Duration::from_millis(1);
    let open = || open_ready(Realtime::new(setup()).with_reply_timeout(limit));
    let lives = |bench: &mut Bench<Realtime>, wait: Duration| {
        bench.clock.advance(wait);
        let turn = bench.turn();
        assert!(!matches!(turn, Poll::Ready(Err(_))), "{turn:?}");
    };
    let stalls = |bench: &mut Bench<Realtime>| {
        bench.clock.advance(Duration::from_millis(1));
        let turn = bench.turn();
        let stalled = matches!(&turn, Poll::Ready(Err(ProviderError::Stalled(at))) if *at == limit);
        assert!(stalled, "{turn:?}");
    };
    let mut bench = open();
    lives(&mut bench, limit * 9);
    bench.feed("speech created:a call:a:c1");
    // Each event it sends starts the clock again.
    lives(&mut bench, short);
    bench.feed("ok:a");
    lives(&mut bench, limit * 9);
    bench.answer(1, "c1");
    lives(&mut bench, short);
    bench.feed("created:b delta:b:4800");
    lives(&mut bench, short);
    // What this side sends meanwhile does not.
    bench.frames(1);
    stalls(&mut bench);
    let told = bench.told();
    let ended = |event: &LiveEvent| matches!(event, LiveEvent::ReplyEnded { reply: 2, .. });
    assert_eq!(count(&told, ended), 1, "{told:?}");

    // Asked for, and never begun. One that was refused is not waited for.
    let mut bench = open();
    bench.say("hello");
    lives(&mut bench, short);
    stalls(&mut bench);
    let mut bench = open();
    bench.say("hello");
    bench.read([json!({"type": "error", "error": {"code": "invalid_value", "message": "no"}})]);
    lives(&mut bench, limit * 9);

    // Off by default.
    let mut bench = ready(false);
    bench.feed("created:a");
    lives(&mut bench, limit * 99);
}

/// Where the app ends the turns, the provider answers them only when asked, and it refuses
/// to while it still makes a reply. Nobody else asks for that answer.
#[test]
fn a_turn_the_provider_refused_to_answer_is_asked_for_again_when_its_reply_ends() {
    let turn = ["input_audio_buffer.commit", "response.create"];
    let again = ["response.create"];
    let result = ["conversation.item.create", "response.create"];
    let refused = || {
        let mut bench = ready(true);
        bench.feed("created:a call:a:c1");
        bench.media(LiveMedia::Activity(Activity::Started));
        bench.answer(1, "c1");
        bench.media(LiveMedia::Activity(Activity::Ended));
        bench.media(LiveMedia::EndOfSpeech);
        bench.feed("busy");
        bench.assert_kinds(1, &turn);
        bench
    };
    let mut bench = refused();
    bench.feed("done:a:failed");
    bench.assert_kinds(3, &again);
    // What waits for the answer to them does not stand before it.
    bench.feed("created:b");
    bench.assert_kinds(4, &[]);
    bench.feed("ok:b");
    bench.assert_kinds(4, &result);

    // One request answers them and the results of the reply that was in the way.
    let mut bench = refused();
    bench.feed("call:a:c2 ok:a");
    bench.assert_kinds(3, &[]);
    bench.answer(1, "c2");
    let both = [
        "conversation.item.create",
        "conversation.item.create",
        "response.create",
    ];
    bench.assert_kinds(3, &both);
    bench.feed("created:b ok:b");
    bench.assert_kinds(6, &[]);

    // They do not wait for a slow tool.
    let mut bench = refused();
    bench.feed("call:a:c2 ok:a");
    bench.clock.advance(Duration::from_secs(5));
    let _turned = bench.turn();
    bench.assert_kinds(3, &result);

    // Nor where that reply went on for longer than anyone waits for an answer.
    let mut bench = refused();
    bench.clock.advance(Duration::from_secs(8));
    let _turned = bench.turn();
    bench.feed("call:a:c2 ok:a");
    bench.assert_kinds(3, &[]);
    bench.answer(1, "c2");
    bench.assert_kinds(3, &both);

    // A reply that was asked for before they spoke may begin once they stopped. It is not
    // the answer to them either.
    let late = || {
        let mut bench = ready(true);
        bench.say("hello");
        bench.media(LiveMedia::Activity(Activity::Started));
        bench.media(LiveMedia::Activity(Activity::Ended));
        bench.media(LiveMedia::EndOfSpeech);
        bench.feed("created:a busy");
        let sent = [result, turn].concat();
        bench.assert_kinds(1, &sent);
        bench
    };
    let mut bench = late();
    bench.feed("call:a:c1 ok:a");
    bench.assert_kinds(5, &[]);
    bench.answer(1, "c1");
    bench.assert_kinds(5, &result);
    bench.feed("created:b ok:b");
    bench.assert_kinds(7, &[]);
    let mut bench = late();
    bench.feed("call:a:c1 ok:a");
    bench.clock.advance(Duration::from_secs(5));
    let _turned = bench.turn();
    bench.assert_kinds(5, &again);
    let mut bench = late();
    bench.say("and then");
    bench.feed("ok:a");
    bench.assert_kinds(5, &again);
    bench.feed("created:b ok:b");
    bench.assert_kinds(6, &result);

    // They speak on: the end of that turn asks for the answer.
    let mut bench = refused();
    bench.media(LiveMedia::Activity(Activity::Started));
    bench.feed("ok:a");
    bench.assert_kinds(3, &[]);
    bench.media(LiveMedia::EndOfSpeech);
    bench.assert_kinds(3, &turn);
    bench.feed("created:b ok:b");
    bench.assert_kinds(5, &result);
}

/// The model does not begin to tell a result over the person, and not before it has
/// answered them.
#[test]
fn a_result_waits_while_the_person_speaks() {
    let stopped = || json!({"type": "input_audio_buffer.speech_stopped"});
    let result = ["conversation.item.create", "response.create"];
    let called = |machine: Realtime| {
        let mut bench = open_ready(machine);
        bench.feed("created:a call:a:c1 ok:a speech");
        bench.answer(1, "c1");
        bench
    };
    let pass = |bench: &mut Bench<Realtime>, time: u64| {
        bench.clock.advance(Duration::from_secs(time));
        let _turned = bench.turn();
    };
    let mut bench = called(Realtime::new(setup()));
    bench.assert_kinds(1, &[]);
    bench.read([stopped()]);
    bench.feed("created:b");
    bench.assert_kinds(1, &[]);
    bench.feed("ok:b");
    bench.assert_kinds(1, &result);

    // They speak on over the answer.
    let mut bench = called(Realtime::new(setup()));
    bench.read([stopped()]);
    bench.feed("created:b speech cancel:b");
    bench.assert_kinds(1, &[]);
    bench.read([stopped()]);
    bench.feed("created:c ok:c");
    bench.assert_kinds(1, &result);

    // Nothing answers a cough, and a stop may never be told.
    let mut bench = called(Realtime::new(setup()));
    pass(&mut bench, 45);
    bench.assert_kinds(1, &[]);
    bench.read([stopped()]);
    pass(&mut bench, 4);
    bench.assert_kinds(1, &[]);
    pass(&mut bench, 1);
    bench.assert_kinds(1, &result);
    let mut bench = called(Realtime::new(setup()));
    pass(&mut bench, 120);
    bench.assert_kinds(1, &result);

    // Where the app ends their turns, it is the one that knows.
    let mut bench = ready(true);
    bench.feed("created:a call:a:c1 ok:a");
    bench.media(LiveMedia::Activity(Activity::Started));
    bench.answer(1, "c1");
    bench.assert_kinds(1, &[]);
    bench.media(LiveMedia::Activity(Activity::Ended));
    bench.media(LiveMedia::EndOfSpeech);
    let turn = ["input_audio_buffer.commit", "response.create"];
    bench.assert_kinds(1, &turn);
    bench.feed("created:b ok:b");
    bench.assert_kinds(3, &result);

    // Where the app asks for each reply itself, nothing else will answer them.
    let own = json!({"audio": {"input": {"turn_detection": {"create_response": false}}}});
    called(Realtime::new(setup_extra(own))).assert_kinds(1, &result);
}
