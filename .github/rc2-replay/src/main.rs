use futures_util::{StreamExt, stream};
use rig_core::completion::CompletionRequest;
use rig_core::decision::{ChoiceOption, DecisionRequest, Question, ScoreLevel};
use rig_core::driver::{Backoff, PolicyClock, RetryPolicy, StallPolicy};
use rig_core::http_client::{BoxedStream, Bytes, DynHttpClient, Error, HttpClientExt, RequestBody};
use rig_core::kit::{Manual, Memory};
use rig_core::link::Recv;
use rig_core::live::{HistoryItem, LiveEvent, LiveLane, LiveSetup, LiveSocket, Voice};
use rig_core::providers::openai::gpt_live::{
    ContextChannel, Delegation, GptLive, GptLiveControl, GptLiveEvent,
};
use rig_core::providers::openai::{OpenAIConfig, realtime::Realtime};
use rig_core::session::{Clock, LinkSession};
use rig_core::test_utils::RecordingHttpClient;
use rig_core::wasm_compat::WasmBoxedFuture;
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Waker};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

type Sent = Result<http::Response<BoxedStream>, Error>;

fn api() -> OpenAIConfig {
    OpenAIConfig::new("fixture")
}

fn setup(model: &str) -> LiveSetup {
    LiveSetup { model: model.into(), ..Default::default() }
}

/// Sends headers and the start of a body, then never finishes the body.
#[derive(Clone)]
struct Partial(u16, Arc<AtomicUsize>);

impl HttpClientExt for Partial {
    fn send(&self, req: http::Request<RequestBody>) -> impl Future<Output = Sent> + Send + 'static {
        let Self(status, count) = self.clone();
        async move {
            assert_eq!(req.method(), "POST");
            count.fetch_add(1, Ordering::SeqCst);
            let (mime, prefix) = if status == 200 {
                ("text/event-stream", ": ping\n\n")
            } else {
                ("application/json", "{\"error\":")
            };
            let first = stream::iter([Ok(Bytes::from_static(prefix.as_bytes()))]);
            let body: BoxedStream = Box::pin(first.chain(stream::pending()));
            http::Response::builder().status(status).header("content-type", mime)
                .body(body).map_err(Error::Protocol)
        }
    }
}

/// A complete 429 with a `retry-after` header.
#[derive(Clone)]
struct Limited(&'static str);

impl HttpClientExt for Limited {
    fn send(&self, _: http::Request<RequestBody>) -> impl Future<Output = Sent> + Send + 'static {
        let retry_after = self.0;
        async move {
            let body: BoxedStream = Box::pin(stream::iter([Ok(Bytes::from_static(b"{}"))]));
            http::Response::builder().status(429).header("retry-after", retry_after).body(body).map_err(Error::Protocol)
        }
    }
}

/// A clock that starts at the Unix epoch and jumps to whatever it is asked to wait for.
#[derive(Default)]
struct Jump(Mutex<Duration>);

impl PolicyClock for Jump {
    fn now(&self) -> Duration {
        *self.0.lock().unwrap()
    }
    fn system_time(&self) -> SystemTime {
        UNIX_EPOCH + self.now()
    }
    fn sleep_until(&self, at: Duration) -> WasmBoxedFuture<'static, ()> {
        *self.0.lock().unwrap() = at;
        Box::pin(async {})
    }
}

type Live = LinkSession<GptLive>;

fn turn(session: &mut Live, clock: &Manual) {
    let _ = session.poll_turn(&mut Context::from_waker(Waker::noop()), clock);
}

fn feed(session: &mut Live, link: &Memory<LiveSocket>, clock: &Manual, frame: Value) {
    link.script().inbound.push_back(Recv::Frame(LiveLane::Control, frame.to_string()));
    turn(session, clock);
}

/// A GPT Live session on a memory link, after `session.started`.
fn open(machine: GptLive) -> (Live, Memory<LiveSocket>, Manual) {
    let (link, clock) = (Memory::<LiveSocket>::default(), Manual::default());
    let mut session = LinkSession::from_opened(machine, link.folded());
    turn(&mut session, &clock);
    let started = json!({"type":"session.started","session":{"id":"s","model":"gpt-live-1.1"}});
    feed(&mut session, &link, &clock, started);
    while session.event().is_some() {}
    (session, link, clock)
}

fn append(session: &mut Live, link: &Memory<LiveSocket>, clock: &Manual) -> Value {
    let thinking = GptLiveControl::Context {
        channel: ContextChannel::Thinking, text: "Test".into(), about: None,
    };
    let _ = session.native(clock.now(), thinking).unwrap();
    turn(session, clock);
    serde_json::from_str(&link.script().sent.last().unwrap().1).unwrap()
}

fn receipt(id: &Value) -> Value {
    json!({"type":"session.thinking.appended","client_event_id":id,"event_id":"receipt"})
}

/// 1. A refusal whose body stalls is sent again.
async fn stalled_refusals() {
    println!("== 1. POSTs after a response whose body stalls");
    for status in [200, 401, 429] {
        for (resend, retries) in [(1, 0), (0, 1), (1, 1)] {
            let count = Arc::new(AtomicUsize::new(0));
            let http = DynHttpClient::new(Partial(status, count.clone()));
            let model = api().connect(http).responses("gpt-4o")
                .layer(StallPolicy::new(Duration::from_millis(100)).with_resend_before_output(resend))
                .layer(RetryPolicy::new(retries).with_backoff(Backoff::fixed(Duration::ZERO)));
            let error = model.stream(CompletionRequest::new("Ping")).unwrap().finish().await.unwrap_err();
            println!("HTTP {status}, stall resends {resend}, retries {retries}: {} POSTs, reported status {:?}",
                count.load(Ordering::SeqCst), error.report().http_status);
        }
    }
}

/// 2. The same `Retry-After` waits differently on two operations.
async fn retry_clock() {
    println!("== 2. Wait before one retry, on a clock that starts at the Unix epoch");
    for header in ["5", "Thu, 01 Jan 1970 00:00:05 GMT"] {
        for decisions in [false, true] {
            let clock = Arc::new(Jump::default());
            let client = api().connect(DynHttpClient::new(Limited(header)));
            let retry = RetryPolicy::new(1).with_backoff(Backoff::fixed(Duration::from_secs(1)));
            if decisions {
                let question = Question::predicate(None, "Ready?");
                let model = client.decisions("gpt-6-luna").with_clock(clock.clone()).layer(retry);
                let _ = model.call(DecisionRequest::new("Test", vec![question])).await;
            } else {
                let model = client.chat("gpt-4o").with_clock(clock.clone()).layer(retry);
                let _ = model.call(CompletionRequest::new("Test")).await;
            }
            let operation = if decisions { "decisions" } else { "chat" };
            println!("retry-after {header:?}, {operation}: waited {:?}", clock.now());
        }
    }
}

/// 3. What the typed Decisions result keeps.
async fn decisions_evidence() {
    println!("== 3. Typed Decisions result for the same answers under two array keys");
    let choice = Question::choice(None, "Which?", vec![ChoiceOption::new(true), ChoiceOption::new("true")]);
    let score = Question::score(None, "Rate", vec![ScoreLevel::new(1), ScoreLevel::new(2)]);
    for key in ["probabilities", "distribution"] {
        let body = json!({"answers":[
            {"type":"choice","choice":true,"confidence":0.8,"extension":42,
             (key):[{"value":true,"probability":0.8},{"value":"true","probability":0.2}]},
            {"type":"score","score":1,(key):[
                {"level":1,"label":"low","probability":0.9},
                {"level":2,"label":"high","probability":0.1}]},
            {"type":"refusal","reason":"policy"}],
            "extra_field":42,
            "usage":{"input_tokens":18,"output_tokens":4,"total_tokens":22,
                "input_tokens_details":{"cached_tokens":2,"cache_write_tokens":3},
                "output_tokens_details":{"reasoning_tokens":2}}});
        let model = api().connect(RecordingHttpClient::new(body.to_string())).decisions("gpt-6-luna");
        let questions = vec![choice.clone(), score.clone(), Question::predicate(None, "Ready?")];
        let reply = model.call(DecisionRequest::new("Pick", questions)).await.unwrap();
        println!("{key}: {:?}\n  usage {:?}\n  extra {:?}", reply.answers, reply.usage, reply.extra);
    }
    let body = json!({"answers":[{"type":"score","score":1,"distribution":[
        {"level":1,"probability":0.1},{"level":1,"probability":0.9}]}]});
    let model = api().connect(RecordingHttpClient::new(body.to_string())).decisions("gpt-6-luna");
    let reply = model.call(DecisionRequest::new("Rate", vec![score])).await;
    println!("score level 1 listed twice: {:?}", reply.map(|reply| reply.answers));
}

/// 4. One reply through standalone HTTP Decisions and through a GPT Live delegation.
async fn decisions_paths() {
    println!("== 4. The same questions and reply over HTTP and over GPT Live");
    let ready = Question::predicate(Some("q".into()), "Ready?");
    let red = Question::predicate(Some("r".into()), "Red?");
    let flag = Question::choice(Some("q".into()), "Which?",
        vec![ChoiceOption::new(true), ChoiceOption::new(false)]);
    let predicate = |name: &str, probability: f64| json!({"name":name,"type":"predicate","probability":probability});
    let cases = [
        ("valid, delivered twice on Live", vec![ready.clone()], json!([predicate("q", 1.0)])),
        ("probability 1.2", vec![ready.clone()], json!([predicate("q", 1.2)])),
        ("no answer", vec![ready.clone()], json!([])),
        ("answer for another question", vec![ready.clone()], json!([predicate("other", 0.6)])),
        ("choice answer to a predicate", vec![ready.clone()], json!([{"name":"q","type":"choice","choice":true}])),
        ("choice outside the alternatives", vec![flag.clone()], json!([{"name":"q","type":"choice","choice":"third"}])),
        ("named answers in reverse order", vec![ready, red], json!([predicate("r", 0.9), predicate("q", 0.1)])),
        ("string \"true\" for Boolean choices", vec![flag], json!([{"name":"q","type":"choice","choice":"true"}])),
    ];
    for (case, questions, answers) in cases {
        let reply = json!({"model":"gpt-6-luna","answers":answers});
        let model = api().connect(RecordingHttpClient::new(reply.to_string())).decisions("gpt-6-luna");
        let http = match model.call(DecisionRequest::new("Test", questions.clone())).await {
            Ok(reply) => format!("{:?}", reply.answers),
            Err(error) => format!("rejected: {error}"),
        };
        let delegation = Delegation::Decisions { model: "gpt-6-luna".into(), questions };
        let (mut session, link, clock) = open(GptLive::new(setup("gpt-live-1.1")).with_delegation(delegation));
        let created = json!({"type":"session.delegation.created","delegation":{"id":"d","target":"decisions"}});
        feed(&mut session, &link, &clock, created);
        let completed = json!({"type":"decision.event","delegation_id":"d",
            "event":{"type":"decision.completed","decision":reply}});
        for _ in 0..if case.starts_with("valid") { 2 } else { 1 } {
            feed(&mut session, &link, &clock, completed.clone());
        }
        let mut live = Vec::new();
        while let Some(event) = session.event() {
            match event {
                LiveEvent::Native(GptLiveEvent::Decided { decision, .. }) => {
                    live.push(format!("Decided {:?}", decision.answers));
                }
                LiveEvent::Native(GptLiveEvent::DecisionFailed { .. }) => live.push("DecisionFailed".into()),
                _ => {}
            }
        }
        println!("{case}\n  HTTP: {http}\n  Live: {live:?}");
    }
}

/// 5. How a pending GPT Live command settles.
fn live_receipts() {
    println!("== 5. GPT Live command receipts");
    let deadline = Duration::from_millis(500);
    for strict in [true, false] {
        let (mut session, link, clock) = open(GptLive::new(setup("gpt-live-1.1")).with_receipt_deadline(Some(deadline)));
        let frame = append(&mut session, &link, &clock);
        let id = frame.get("event_id").or_else(|| if strict { None } else { frame.get("client_event_id") });
        if let Some(id) = id {
            feed(&mut session, &link, &clock, receipt(id));
        }
        clock.advance(deadline + Duration::from_millis(1));
        turn(&mut session, &clock);
        let events: Vec<_> = std::iter::from_fn(|| session.event()).collect();
        println!("peer reads only event_id = {strict}: sent {frame}\n  {events:?}");
    }
    for deadline in [None, Some(deadline)] {
        let (mut session, link, clock) = open(GptLive::new(setup("gpt-live-1.1")).with_receipt_deadline(deadline));
        let ids: Vec<Value> = (0..257)
            .map(|_| append(&mut session, &link, &clock)["client_event_id"].clone())
            .collect();
        let frames = link.script().sent.len() - 1;
        for id in ids.iter().take(2) {
            feed(&mut session, &link, &clock, receipt(id));
        }
        let events: Vec<_> = std::iter::from_fn(|| session.event()).collect();
        println!("257 appends, deadline {deadline:?}: {frames} frames sent, then receipts for the first two\n  {events:?}");
    }
}

/// 6. Setup and route facts.
fn setup_and_routes() {
    println!("== 6. Setup and routes");
    let question = Question::choice(None, "Which?", vec![ChoiceOption::new("luna"), ChoiceOption::new("sol")]);
    let delegation = Delegation::Decisions { model: "gpt-6-luna".into(), questions: vec![question] };
    let live = GptLive::new(setup("gpt-live-1.1")).with_delegation(delegation);
    println!("delegation: {}", live.startup().unwrap()["delegation"]);
    let mut realtime = setup("gpt-realtime-mini");
    Realtime::validate(&realtime).unwrap();
    realtime.history.push(HistoryItem::Person("Hola".into()));
    println!("Realtime with history: {:?}", Realtime::validate(&realtime));
    println!("reject: {}", api().live_sip_reject("fixture", 486).unwrap().uri().path());
    println!("sideband id with a slash accepted: {}", api().live_sideband("id/segment").is_ok());
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    stalled_refusals().await;
    retry_clock().await;
    decisions_evidence().await;
    decisions_paths().await;
    live_receipts();
    setup_and_routes();
}
