use std::{sync::{Arc, Mutex}, task::{Context, Waker}, time::Duration};
use futures_util::{StreamExt, stream};
use rig_core::{
    completion::CompletionRequest,
    decision::{Answer, DecisionRequest, Question},
    http_client::{BoxedStream, Bytes, DynHttpClient, Error, HttpClientExt, RequestBody},
    kit::{Manual, Memory}, link::Recv, live::{LiveEvent, LiveLane, LiveSetup, LiveSocket},
    observer::{Observation, Observed, Observer, observing},
    providers::openai::{OpenAIConfig, GPT_LIVE_1_1, gpt_live::{Delegation, GptLive, GptLiveEvent}},
    session::{Input, LinkSession, Machine, Turn, Tx}, streaming::{Item, StreamEvent},
};
use serde_json::{Value, json};

#[derive(Clone)]
struct Http(&'static str, Vec<Bytes>);
impl HttpClientExt for Http {
    fn send(&self, _: http::Request<RequestBody>) -> impl std::future::Future<Output=Result<http::Response<BoxedStream>, Error>> + Send + 'static {
        let Self(mime, chunks) = self.clone();
        async move {
            let body: BoxedStream = Box::pin(stream::iter(chunks.into_iter().map(Ok)));
            http::Response::builder().header("content-type", mime).body(body).map_err(Error::Protocol)
        }
    }
}
fn tickets() -> [Http; 2] {
    [("billing", 0.92, "Duplicate invoice"), ("technical", 0.54, "Unclear symptoms")].map(|(category, probability, reason)| {
        let body = json!({"answers":[{"type":"predicate","category":category,"probability":probability,"reason":reason}]});
        Http("application/json", vec![body.to_string().into()])
    })
}
fn sessions() -> [Memory<LiveSocket>; 3] {
    let slot = |date: &str| json!({"type":"predicate","probability":1,"date":date,"minutes":30,"note":"Morning preferred"});
    [slot("2028-02-29"), slot("2027-02-29"), json!({"type":"refusal","reason":"Insufficient scheduling information"})].map(|answer| {
        let link = Memory::<LiveSocket>::default();
        for frame in [json!({"type":"session.started"}),
            json!({"type":"session.delegation.created","delegation":{"id":"d","target":"decisions"}}),
            json!({"type":"decision.completed","delegation_id":"d","answers":[answer]})] {
            link.script().inbound.push_back(Recv::Frame(LiveLane::Control, frame.to_string()));
        }
        link
    })
}
fn chats() -> [Http; 3] {
    [[r#"{"sku":"A7","delta":"#, r#"-3,"reason":"Damage"}"#],
     [r#"{"sku":"A7","delta":-"#, r#"12,"reason":"Count correction"}"#],
     [r#"{"refusal":"Cannot verify"#, r#" inventory"}"#]].map(|parts| {
        let mut chunks = Vec::new();
        for (delta, finish) in [(json!({"role":"assistant","content":parts[0]}), Value::Null),
            (json!({"content":parts[1]}), Value::Null), (json!({}), json!("stop"))] {
            let data = json!({"id":"chatcmpl-x","object":"chat.completion.chunk","model":"gpt-4o-mini","created":1,
                "choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
            chunks.push(format!("data: {data}\n\n").into());
        }
        chunks.push(Bytes::from_static(b"data: [DONE]\n\n"));
        Http("text/event-stream", chunks)
    })
}

// Answer lacks provider-specific fields. Scope the byte capture to one request.
#[derive(Default)]
struct Capture(Mutex<Vec<u8>>);
impl Observer for Capture {
    fn observe(&self, event: Observation<'_>) {
        if let Observation::Chunk { bytes, .. } = event { self.0.lock().unwrap().extend_from_slice(bytes); }
    }
}
async fn routing() {
    let mut log = Vec::new();
    for http in tickets() {
        let model = OpenAIConfig::new("offline").connect(DynHttpClient::new(Observed::new(http))).decisions("gpt-6-luna");
        let capture = Arc::new(Capture::default());
        let req = DecisionRequest::new("Support ticket", vec![Question::predicate(None, "Does the proposed category fit?")]);
        let response = observing(capture.clone(), async { model.call(req).await }).await.unwrap();
        let [Answer::Predicate { probability, .. }] = response.answers.as_slice() else { panic!() };
        let body: Value = serde_json::from_slice(&capture.0.lock().unwrap()).unwrap();
        let raw = body["answers"][0].clone();
        assert_eq!(raw["probability"], *probability);
        let route = if *probability >= 0.80 { raw["category"].as_str().unwrap() } else { "manual" };
        log.push((route.to_owned(), raw));
    }
    assert_eq!(log[0], ("billing".into(), json!({"type":"predicate","category":"billing","probability":0.92,"reason":"Duplicate invoice"})));
    assert_eq!(log[1], ("manual".into(), json!({"type":"predicate","category":"technical","probability":0.54,"reason":"Unclear symptoms"})));
    println!("TRANSFER routing hack retained=2");
}

// Intercept inbound frames at the machine boundary, not in the scripted peer.
struct Tap(GptLive, Option<Value>);
impl Machine for Tap {
    type Link = LiveSocket;
    type Command = <GptLive as Machine>::Command;
    type Event = <GptLive as Machine>::Event;
    fn step(&mut self, now: Duration, input: Input<Self::Command, LiveSocket>, out: &mut Tx<LiveSocket, Self::Event>) -> Turn {
        if let Input::Frame(_, frame) = &input {
            let v: Value = serde_json::from_str(frame).unwrap();
            if v["type"] == "decision.completed" && v["delegation_id"] == "d" { self.1 = Some(v["answers"][0].clone()); }
        }
        self.0.step(now, input, out)
    }
    fn deadline(&self) -> Option<Duration> { self.0.deadline() }
}
fn calendar(date: &str) -> bool {
    if date.len() != 10 || !date.bytes().enumerate().all(|(i,b)| if i == 4 || i == 7 { b == b'-' } else { b.is_ascii_digit() }) { return false; }
    let y: u32 = date[..4].parse().unwrap();
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let days = match &date[5..7] {
        "02" if leap => 29, "02" => 28, "04"|"06"|"09"|"11" => 30,
        "01"|"03"|"05"|"07"|"08"|"10"|"12" => 31, _ => return false,
    };
    y > 0 && (1..=days).contains(&date[8..].parse::<u32>().unwrap())
}
fn intake() {
    let mut appointments = Vec::new();
    let mut log = Vec::new();
    for link in sessions() {
        let setup = LiveSetup { model: GPT_LIVE_1_1.into(), instructions: "Schedule appointments.".into(), voice: Some("marin".into()), ..Default::default() };
        let live = GptLive::new(setup).with_delegation(Delegation::Decisions { model: "gpt-6-luna".into(),
            questions: vec![Question::predicate(None, "Is an appointment requested?")] });
        let mut session = LinkSession::from_opened(Tap(live, None), link.folded());
        let clock = Manual::default();
        let mut tracked = false;
        let mut answer = None;
        for _ in 0..16 {
            let _ = session.poll_turn(&mut Context::from_waker(Waker::noop()), &clock);
            while let Some(event) = session.event() {
                match event {
                    LiveEvent::Native(GptLiveEvent::Delegated { delegation, .. }) => tracked = delegation == "d",
                    LiveEvent::Native(GptLiveEvent::Decided { delegation, mut decision, .. }) => {
                        assert!(tracked && delegation.as_deref() == Some("d"));
                        assert_eq!(decision.answers.len(), 1);
                        answer = decision.answers.pop();
                    }
                    _ => {}
                }
            }
            if answer.is_some() { break; }
        }
        let raw = session.into_machine().1.unwrap();
        let status = match answer.unwrap() {
            Answer::Refusal { reason, .. } => { assert_eq!(reason.as_deref(), raw["reason"].as_str()); "refused" }
            Answer::Predicate { probability, .. } if probability == 1.0 => {
                let date = raw["date"].as_str().unwrap();
                let minutes = raw["minutes"].as_u64().unwrap();
                if !calendar(date) { "invalid date" } else if !(15..=120).contains(&minutes) { "invalid duration" }
                else { appointments.push((date.to_owned(), minutes)); "accepted" }
            }
            _ => panic!(),
        };
        log.push((status, raw));
    }
    assert_eq!(appointments, [(String::from("2028-02-29"), 30)]);
    for (i, status, date) in [(0,"accepted","2028-02-29"),(1,"invalid date","2027-02-29")] {
        assert_eq!(log[i], (status,json!({"type":"predicate","probability":1,"date":date,"minutes":30,"note":"Morning preferred"})));
    }
    assert_eq!(log[2], ("refused",json!({"type":"refusal","reason":"Insufficient scheduling information"})));
    println!("TRANSFER intake hack appointments=1 invalid=1 refused=1 retained=3");
}
async fn warehouse() {
    let mut stock = 10_i64;
    let mut log = Vec::new();
    for http in chats() {
        let model = OpenAIConfig::new("offline").connect(DynHttpClient::new(http)).chat("gpt-4o-mini");
        let mut stream = model.stream(CompletionRequest::new("Report inventory adjustment")).unwrap();
        let before = stock;
        let mut parts = Vec::new();
        while let Some(item) = stream.next().await {
            if let Item::Event(StreamEvent::Text { text, .. }) = item.unwrap() { parts.push(text); }
            assert_eq!(stock, before);
        }
        let completed = stream.finish().await.unwrap();
        assert_eq!(parts.len(), 2);
        let raw = parts.concat();
        assert_eq!(completed.text(), raw);
        let result: Value = serde_json::from_str(&raw).unwrap();
        let status = if result["refusal"].is_string() { "refused" } else {
            assert_eq!(result["sku"], "A7");
            let next = stock.checked_add(result["delta"].as_i64().unwrap()).unwrap();
            if next < 0 { "rejected" } else { stock = next; "accepted" }
        };
        log.push((status, raw, stock));
    }
    assert_eq!(log[0], ("accepted", r#"{"sku":"A7","delta":-3,"reason":"Damage"}"#.into(), 7));
    assert_eq!(log[1], ("rejected", r#"{"sku":"A7","delta":-12,"reason":"Count correction"}"#.into(), 7));
    assert_eq!(log[2], ("refused", r#"{"refusal":"Cannot verify inventory"}"#.into(), 7));
    assert_eq!(stock, 7);
    println!("TRANSFER warehouse worked accepted=1 rejected=1 refused=1 stock={stock} retained=3");
}
#[tokio::main(flavor = "current_thread")]
async fn main() {
    routing().await;
    intake();
    warehouse().await;
}
