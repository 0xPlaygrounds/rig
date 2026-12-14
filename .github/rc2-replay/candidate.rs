use futures_util::StreamExt;
use rig_core::{
    completion::CompletionRequest,
    decision::{Answer, DecisionRequest, Question},
    kit::{Manual, Memory},
    link::Recv,
    live::{LiveEvent, LiveLane, LiveSetup, LiveSocket},
    providers::openai::{OpenAIConfig, gpt_live::{Delegation, GptLive, GptLiveEvent}},
    session::LinkSession,
    streaming::{Item, StreamEvent},
    test_utils::{MockStreamingClient, RecordingHttpClient},
};
use serde_json::{Value, json};

mod fixtures {
    use super::*;

    pub fn tickets() -> [RecordingHttpClient; 2] {
        [json!({"type":"predicate","category":"billing","probability":0.92,"reason":"Duplicate invoice"}),
         json!({"type":"predicate","category":"technical","probability":0.54,"reason":"Unclear symptoms"})]
            .map(|answer| RecordingHttpClient::new(json!({"answers":[answer]}).to_string()))
    }

    pub fn live() -> Vec<Value> {
        let mut frames = vec![json!({"type":"session.started","session":{"id":"s","model":"gpt-live-1"}})];
        let offer = |date: &str| json!({"type":"predicate","probability":1,"date":date,
            "minutes":30,"note":"Morning preferred"});
        for (id, answer) in [("a", offer("2028-02-29")), ("b", offer("2027-02-29")),
            ("c", json!({"type":"refusal","reason":"Insufficient scheduling information"}))] {
            frames.push(json!({"type":"session.delegation.created","delegation":{"id":id,"target":"decisions"}}));
            frames.push(json!({"type":"decision.event","delegation_id":id,
                "event":{"type":"decision.completed","decision":{"answers":[answer]}}}));
        }
        frames
    }

    pub fn inventory() -> [MockStreamingClient; 3] {
        [(r#"{"sku":"A7","delta":"#, r#"-3,"reason":"Damage"}"#),
         (r#"{"sku":"A7","delta":-"#, r#"12,"reason":"Count correction"}"#),
         (r#"{"refusal":"Cannot verify"#, r#" inventory"}"#)].map(|(first, second)| {
            let mut body = String::new();
            for (delta, finish) in [(json!({"role":"assistant","content":first}), None),
                (json!({"content":second}), None), (json!({}), Some("stop"))] {
                let chunk = json!({"id":"chatcmpl-stock","object":"chat.completion.chunk","created":1,
                    "model":"gpt-4o-mini","choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
                body.push_str(&format!("data: {chunk}\n\n"));
            }
            body.push_str("data: [DONE]\n\n");
            MockStreamingClient { sse_bytes: body.into() }
        })
    }
}

async fn tickets() {
    let mut log = Vec::new();
    for (transport, input) in fixtures::tickets().into_iter().zip(["Charged twice", "Something broke"]) {
        let model = OpenAIConfig::new("offline").connect(transport).decisions("gpt-6-luna");
        let mut request = DecisionRequest::new(input, vec![Question::predicate(None, "Is the proposed category correct?")]);
        request.source_limit = 4096;
        let answers = model.call(request).await.unwrap().answers;
        let [Answer::Predicate { probability, extra: _, .. }] = &*answers else { panic!("expected predicate") };
        let original: Value = answers.sources().unwrap().read(0).unwrap();
        let route = if *probability >= 0.80 { original["category"].as_str().unwrap() } else { "manual" };
        log.push((route.to_owned(), original));
    }
    assert_eq!(log.len(), 2);
    assert!(log[0].0 == "billing" && log[1].0 == "manual");
    assert!(log[0].1 == json!({"type":"predicate","category":"billing","reason":"Duplicate invoice","probability":0.92}));
    assert!(log[1].1 == json!({"type":"predicate","category":"technical","reason":"Unclear symptoms","probability":0.54}));
    println!("TRANSFER tickets worked routed=1 manual=1 retained=2");
}

fn real_date(s: &str) -> bool {
    if s.len() != 10 || !s.is_ascii() || &s[4..5] != "-" || &s[7..8] != "-" { return false; }
    let number = |part: &str| if part.bytes().all(|b| b.is_ascii_digit()) {
        part.parse::<u32>().ok()
    } else { None };
    let (Some(y), Some(m), Some(d)) = (number(&s[..4]), number(&s[5..7]), number(&s[8..])) else { return false };
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let days = match m {
        2 if leap => 29, 2 => 28, 4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31, _ => 0,
    };
    y > 0 && (1..=days).contains(&d)
}

#[derive(PartialEq)]
struct Appointment { date: String, minutes: u64 }

fn validate(answer: &Answer, source: &Value) -> Result<Appointment, &'static str> {
    match answer {
        Answer::Refusal { .. } => return Err("refused"),
        Answer::Predicate { probability, .. } if *probability == 1.0 => (),
        _ => return Err("not confirmed"),
    }
    let date = source["date"].as_str().filter(|s| real_date(s)).ok_or("invalid date")?;
    let minutes = source["minutes"].as_u64().filter(|n| (15..=120).contains(n)).ok_or("invalid duration")?;
    Ok(Appointment { date: date.into(), minutes })
}

async fn intake() {
    let machine = GptLive::new(LiveSetup {
        model: "gpt-live-1".into(), voice: Some("marin".into()), ..LiveSetup::default()
    }).with_decision_source_limit(4096).with_delegation(Delegation::Decisions {
        model: "gpt-6-luna".into(), questions: vec![Question::predicate(None, "Is the appointment confirmed?")],
    });
    let link = Memory::<LiveSocket>::default();
    let clock = Manual::default();
    let mut session = LinkSession::from_opened(machine, link.folded());
    assert!(session.turn(&clock).await.unwrap().is_continue());
    let mut log = Vec::new();
    let mut pending = None;
    for frame in fixtures::live() {
        link.script().inbound.push_back(Recv::Frame(LiveLane::Control, frame.to_string()));
        assert!(session.turn(&clock).await.unwrap().is_continue());
        while let Some(event) = session.event() {
            match event {
                LiveEvent::Native(GptLiveEvent::Delegated { delegation, .. }) => {
                    assert!(pending.replace(delegation).is_none());
                }
                LiveEvent::Native(GptLiveEvent::Decided { decision, delegation, .. }) => {
                    assert!(delegation.is_some() && delegation == pending.take());
                    let answers = decision.answers;
                    assert!(answers.is_matched() && answers.len() == 1);
                    let original: Value = answers.sources().unwrap().read(0).unwrap();
                    log.push((validate(&answers[0], &original), original));
                }
                LiveEvent::Native(GptLiveEvent::DecisionFailed { .. }) => panic!("wire failure"),
                _ => (),
            }
        }
    }
    assert!(pending.is_none() && log.len() == 3);
    assert!(log[0].0 == Ok(Appointment { date: "2028-02-29".into(), minutes: 30 }));
    assert!(log[1].0 == Err("invalid date") && log[2].0 == Err("refused"));
    for (i, date) in ["2028-02-29", "2027-02-29"].into_iter().enumerate() {
        assert!(log[i].1 == json!({"type":"predicate","probability":1,"date":date,"minutes":30,"note":"Morning preferred"}));
    }
    assert!(log[2].1 == json!({"type":"refusal","reason":"Insufficient scheduling information"}));
    println!("TRANSFER intake worked accepted=1 invalid=1 refused=1 retained=3");
}

fn apply(stock: &mut i64, text: &str) -> &'static str {
    let v: Value = serde_json::from_str(text).unwrap();
    if v["refusal"].is_string() { return "refused"; }
    assert!(v["sku"] == "A7");
    let next = stock.checked_add(v["delta"].as_i64().unwrap());
    if let Some(n) = next.filter(|n| *n >= 0) {
        *stock = n;
        "accepted"
    } else { "rejected" }
}

async fn warehouse() {
    let mut stock = 10;
    let mut log = Vec::new();
    for transport in fixtures::inventory() {
        let model = OpenAIConfig::new("offline").connect(transport).chat("gpt-4o-mini");
        let mut stream = model.stream(CompletionRequest::new("Reconcile A7")).unwrap();
        let before = stock;
        let mut fragments = Vec::new();
        while let Some(item) = stream.next().await {
            if let Item::Event(StreamEvent::Text { text, .. }) = item.unwrap() { fragments.push(text); }
            assert_eq!(stock, before);
        }
        let text = stream.finish().await.unwrap().text();
        assert!(fragments.len() == 2 && fragments.concat() == text);
        log.push((apply(&mut stock, &text), text));
        assert_eq!(stock, 7);
    }
    assert!(log[0].0 == "accepted" && log[0].1 == r#"{"sku":"A7","delta":-3,"reason":"Damage"}"#);
    assert!(log[1].0 == "rejected" && log[1].1 == r#"{"sku":"A7","delta":-12,"reason":"Count correction"}"#);
    assert!(log[2].0 == "refused" && log[2].1 == r#"{"refusal":"Cannot verify inventory"}"#);
    println!("TRANSFER warehouse worked accepted=1 rejected=1 refused=1 stock={stock} retained=3");
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    tickets().await;
    intake().await;
    warehouse().await;
}
