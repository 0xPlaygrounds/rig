//! Public client probes. All transports are in-process; no provider credentials or network.
#![cfg(feature = "kit")]
use anyhow::Context as _;
use rig_core::decision::{ChoiceOption, DecisionRequest, Question};
use rig_core::http_client::{Error, HttpClientExt, RequestBody, ResponseBody};
use rig_core::kit::{Manual, Memory};
use rig_core::link::Recv;
use rig_core::live::{LiveEvent, LiveLane, LiveSetup, LiveSocket};
use rig_core::providers::openai::{
    OpenAIConfig,
    gpt_live::{GptLive, GptLiveControl},
};
use rig_core::session::{Clock, LinkSession};
use rig_core::wasm_compat::WasmCompatSend;
use serde_json::{Value, json};
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex};
use std::task::{Context, Waker};
use std::time::Duration;

#[derive(Clone, Default)]
struct Peer(Arc<Mutex<Vec<Value>>>);
impl HttpClientExt for Peer {
    fn send(
        &self,
        req: http::Request<RequestBody>,
    ) -> impl Future<Output = Result<http::Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        assert_eq!(req.method(), http::Method::POST);
        assert_eq!(req.uri().path(), "/v1/decisions");
        let seen = self.0.clone();
        async move {
            let RequestBody::Bytes(bytes) = req.into_body() else {
                return Err(Error::permanent("JSON required"));
            };
            let body =
                serde_json::from_slice(&bytes).map_err(|_| Error::permanent("invalid JSON"))?;
            seen.lock()
                .map_err(|_| Error::permanent("peer poisoned"))?
                .push(body);
            Ok(http::Response::new(ResponseBody::Complete(
                r#"{"answers":[{"type":"choice","name":"route","choice":true,"confidence":0.75}]}"#
                    .into(),
            )))
        }
    }
}
fn typed_choices(values: &Value) -> bool {
    values == &json!([{"value":true},{"value":"true"},{"value":"more","description":"other"}])
}
#[tokio::test]
async fn choices_on_one_post() -> anyhow::Result<()> {
    let peer = Peer::default();
    let model = OpenAIConfig::new("synthetic")
        .with_base_url("https://unit.invalid/v1")
        .connect(peer.clone())
        .decisions("synthetic");
    let req = DecisionRequest::new(
        "example",
        vec![Question::choice(
            Some("route".into()),
            "choose",
            vec![
                ChoiceOption::new(true),
                ChoiceOption::new("true"),
                ChoiceOption::with_description("more", json!("other")),
            ],
        )],
    );
    let response = model.call(req).await;
    let seen = peer
        .0
        .lock()
        .map_err(|_| anyhow::anyhow!("peer poisoned"))?;
    let [request] = seen.as_slice() else {
        anyhow::bail!("exactly one POST")
    };
    let values = request
        .pointer("/questions/0/choices")
        .context("missing choices")?;
    anyhow::ensure!(
        typed_choices(values),
        "typed object choices required; observed {values}"
    );
    response.context("independent peer response must decode")?;
    Ok(())
}
#[test]
fn bare_choice_mutant_is_detected() {
    assert!(!typed_choices(
        &json!([true,"true",{"value":"more","description":"other"}])
    ));
    assert!(!typed_choices(
        &json!([{"value":"true"},{"value":true},{"value":"more","description":"other"}])
    ));
}

struct World {
    wire: Memory<LiveSocket>,
    clock: Manual,
    client: LinkSession<GptLive>,
}
impl World {
    fn open() -> Self {
        let wire = Memory::<LiveSocket>::default();
        let client = LinkSession::from_opened(
            GptLive::new(LiveSetup {
                model: "gpt-live-1".into(),
                ..Default::default()
            })
            .with_receipt_deadline(Some(Duration::from_millis(10))),
            wire.folded(),
        );
        let mut w = Self {
            wire,
            clock: Manual::default(),
            client,
        };
        w.step();
        w.feed(json!({"type":"session.started","session":{"id":"s"}}));
        assert!(matches!(w.client.event(), Some(LiveEvent::Ready { .. })));
        w
    }
    fn step(&mut self) {
        let result = self
            .client
            .poll_turn(&mut Context::from_waker(Waker::noop()), &self.clock);
        assert!(!matches!(result, std::task::Poll::Ready(Err(_))));
    }
    fn feed(&mut self, value: Value) {
        self.wire
            .script()
            .inbound
            .push_back(Recv::Frame(LiveLane::Control, value.to_string()));
        self.step();
    }
    fn accepted(&mut self) -> Vec<u64> {
        std::iter::from_fn(|| self.client.event())
            .filter_map(|e| match e {
                LiveEvent::Accepted { command, .. } => Some(command.get()),
                _ => None,
            })
            .collect()
    }
    fn send(&mut self, control: GptLiveControl) -> anyhow::Result<(u64, String)> {
        let before = self.wire.script().sent.len();
        let ControlFlow::Continue(id) = self.client.native(self.clock.now(), control)? else {
            anyhow::bail!("link ended")
        };
        self.step();
        let script = self.wire.script();
        anyhow::ensure!(script.sent.len() == before + 1);
        let sent: Value = serde_json::from_str(&script.sent.last().context("no frame")?.1)?;
        Ok((
            id.get(),
            sent.get("event_id")
                .and_then(Value::as_str)
                .context("numbered command")?
                .to_owned(),
        ))
    }
}
#[test]
fn only_matching_mute_receipts_settle_once() -> anyhow::Result<()> {
    let mut w = World::open();
    let mut previous = None;
    for (prefix, muted) in [
        ("session", true),
        ("session.input_audio", false),
        ("session.input_audio", true),
        ("session", false),
    ] {
        let (command, id) = w.send(GptLiveControl::Mute(muted))?;
        anyhow::ensure!(w.accepted().is_empty());
        let ack = |state: bool, wire: &str| json!({"type":format!("{prefix}.{}",if state {"muted"} else {"unmuted"}),"client_event_id":wire});
        if let Some(late) = previous.take() {
            w.feed(late);
            anyhow::ensure!(w.accepted().is_empty());
        }
        w.feed(ack(!muted, &id));
        anyhow::ensure!(w.accepted().is_empty(), "wrong state settled");
        w.feed(ack(muted, "c-999"));
        anyhow::ensure!(w.accepted().is_empty(), "wrong id settled");
        let correct = ack(muted, &id);
        w.feed(correct.clone());
        anyhow::ensure!(w.accepted() == [command]);
        w.feed(correct.clone());
        anyhow::ensure!(w.accepted().is_empty(), "duplicate settled");
        previous = Some(correct);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Input {
    Short,
    Long,
    Reversed,
    Unrelated,
    Advance,
    Expire,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Terminal {
    Accepted(u64),
    TimedOut(u64),
}

impl World {
    fn terminals(&mut self) -> anyhow::Result<Vec<Terminal>> {
        let mut seen = Vec::new();
        while let Some(event) = self.client.event() {
            match event {
                LiveEvent::Accepted { command, .. } => seen.push(Terminal::Accepted(command.get())),
                LiveEvent::Refused {
                    command,
                    error: rig_core::live::LiveError::ReceiptTimedOut,
                } => seen.push(Terminal::TimedOut(command.get())),
                LiveEvent::Native(_) => (),
                _ => anyhow::bail!("unexpected event in receipt trace"),
            }
        }
        Ok(seen)
    }
}

fn run_case(script: &[Input], duplicate_sink: bool) -> anyhow::Result<Option<&'static str>> {
    let mut w = World::open();
    let (id, wire) = w.send(GptLiveControl::Mute(true))?;
    anyhow::ensure!(w.terminals()?.is_empty());
    let mut pending = true;
    let mut elapsed = 0;
    for input in script.iter().chain([Input::Long].iter()) {
        let mut expected = Vec::new();
        match input {
            Input::Advance | Input::Expire => {
                let ms = if matches!(input, Input::Advance) {
                    3
                } else {
                    10
                };
                elapsed += ms;
                w.clock.advance(Duration::from_millis(ms));
                w.step();
                if pending && elapsed >= 10 {
                    expected.push(Terminal::TimedOut(id));
                }
            }
            _ => {
                let kind = match input {
                    Input::Long => "session.input_audio.muted",
                    Input::Reversed => "session.unmuted",
                    _ => "session.muted",
                };
                let echo = if matches!(input, Input::Unrelated) {
                    "c-999"
                } else {
                    &wire
                };
                w.feed(json!({"type":kind,"client_event_id":echo}));
                if pending && matches!(input, Input::Short | Input::Long) {
                    expected.push(Terminal::Accepted(id));
                }
            }
        }
        pending &= expected.is_empty();
        let mut observed = w.terminals()?;
        if duplicate_sink && !observed.is_empty() {
            observed.extend_from_within(..);
        }
        if observed != expected {
            return Ok(Some("terminal multiplicity or identity"));
        }
    }
    let (next, next_wire) = w.send(GptLiveControl::Mute(false))?;
    anyhow::ensure!(next != id && wire != next_wire && w.terminals()?.is_empty());
    for echo in [&wire, &next_wire] {
        w.feed(json!({"type":"session.unmuted","client_event_id":echo}));
        let expected: Vec<_> = (echo == &next_wire)
            .then_some(Terminal::Accepted(next))
            .into_iter()
            .collect();
        if w.terminals()? != expected {
            return Ok(Some("continuation"));
        }
    }
    Ok(None)
}

#[test]
fn receipt_histories_and_duplicate_sink_control() -> anyhow::Result<()> {
    use Input::*;
    let actions = [Short, Long, Reversed, Unrelated, Advance, Expire];
    for seed in 0..actions.len().pow(4) {
        let mut n = seed;
        let mut script = Vec::new();
        for _ in 0..4 {
            script.push(*actions.get(n % actions.len()).context("action")?);
            n /= actions.len();
        }
        anyhow::ensure!(
            run_case(&script, false)?.is_none(),
            "case {seed}: {script:?}"
        );
    }
    let mut mutant = vec![Advance, Reversed, Unrelated, Short];
    let cause = run_case(&mutant, true)?.context("missed duplicate")?;
    for at in (0..mutant.len()).rev() {
        let mut shorter = mutant.clone();
        shorter.remove(at);
        if run_case(&shorter, true)? == Some(cause) {
            mutant = shorter;
        }
    }
    anyhow::ensure!(
        mutant.is_empty(),
        "mandatory matching receipt alone distinguishes duplicate delivery"
    );
    Ok(())
}
#[tokio::test]
async fn decisions_loopback_observes_each_post_once() -> anyhow::Result<()> {
    use rig_live_fakes::{Clock, Fake, Protocol, Script};
    for status in [200, 401, 429, 503] {
        let reply = if status == 200 {
            json!({"answers":[{"type":"choice","name":"route","choice":true,"confidence":0.75}]})
        } else {
            json!({"error":{"message":"synthetic-canary-17"}})
        };
        let script = Script::new()
            .expect_open(json!({"method":"POST","path":"/v1/decisions"}))
            .respond(status, reply);
        let fake = Fake::start(Protocol::Http, script, &Clock::new()).await?;
        let model = OpenAIConfig::new("synthetic")
            .with_base_url(format!("{}/v1", fake.http_url()))
            .connect(rig_reqwest::shared())
            .decisions("synthetic");
        let request = DecisionRequest::new(
            "example",
            vec![Question::choice(
                Some("route".into()),
                "choose",
                vec![
                    ChoiceOption::new(true),
                    ChoiceOption::new("true"),
                    ChoiceOption::with_description("more", json!("other")),
                ],
            )],
        );
        let response = tokio::time::timeout(Duration::from_secs(5), model.call(request)).await?;
        let frames = fake.finish().await?;
        let [frame] = frames.as_slice() else {
            anyhow::bail!("expected one POST for {status}")
        };
        let values = frame
            .value
            .pointer("/body/questions/0/choices")
            .context("missing choices")?;
        anyhow::ensure!(typed_choices(values), "unexpected wire choices: {values}");
        if status == 200 {
            response?;
        } else {
            let error = response.err().context("non-success accepted")?;
            anyhow::ensure!(!format!("{error} {error:?}").contains("synthetic-canary-17"));
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_raw_decisions_post_is_sent_once_and_returns_its_reply() -> anyhow::Result<()> {
    let peer = Peer::default();
    let client = OpenAIConfig::new("synthetic")
        .with_base_url("https://unit.invalid/v1")
        .connect(peer.clone());
    let payload =
        br#"{"model":"m","input":"short","questions":[{"type":"predicate","instructions":"ok?"}]}"#;
    let reply = client.post_decisions_once(payload.to_vec()).await?;
    anyhow::ensure!(reply.status() == 200);
    let body: Value = serde_json::from_slice(&reply.into_body().read_all().await?)?;
    anyhow::ensure!(body.pointer("/answers/0/choice") == Some(&json!(true)));
    let seen = peer.0.lock().map_err(|_| anyhow::anyhow!("peer"))?;
    anyhow::ensure!(*seen == [serde_json::from_slice::<Value>(payload)?]);
    Ok(())
}

/// A peer that answers 503, or fails before or during its reply.
#[derive(Clone, Copy)]
struct Broken(&'static str);
impl HttpClientExt for Broken {
    fn send(
        &self,
        _: http::Request<RequestBody>,
    ) -> impl Future<Output = Result<http::Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let secret = "https://user:canary@host";
        let reply = match self.0 {
            "reset" => Err(Error::transient(secret)),
            "refused" => Err(Error::permanent(secret)),
            how => {
                let cut = (how == "cut").then(|| Err(Error::transient(secret)));
                let chunks = [Ok("busy".into())].into_iter().chain(cut);
                let mut reply =
                    http::Response::new(ResponseBody::stream(futures::stream::iter(chunks)));
                *reply.status_mut() = http::StatusCode::SERVICE_UNAVAILABLE;
                Ok(reply)
            }
        };
        std::future::ready(reply)
    }
}

#[tokio::test]
async fn a_raw_decisions_post_tells_unsent_from_unknown_without_leaking() -> anyhow::Result<()> {
    use futures::StreamExt as _;
    use rig_core::ProviderError;
    let connect = |url: &str, how| {
        let config = OpenAIConfig::new("synthetic").with_base_url(url);
        config.connect(Broken(how))
    };
    let unsent = connect("ftp://unit.invalid", "ok")
        .post_decisions_once("{}")
        .await;
    anyhow::ensure!(matches!(unsent, Err(ProviderError::Request(_))));
    for (how, transient) in [("reset", true), ("refused", false)] {
        let failed = connect("https://unit.invalid", how)
            .post_decisions_once("{}")
            .await;
        let error = failed.err().context("no reply came")?;
        anyhow::ensure!(!matches!(error, ProviderError::Request(_)));
        anyhow::ensure!(error.failure_class().is_transient() == transient);
        anyhow::ensure!(!format!("{error} {error:?}").contains("canary"));
    }
    for (how, chunks) in [("busy", 1), ("cut", 2)] {
        let reply = connect("https://unit.invalid", how)
            .post_decisions_once("{}")
            .await?;
        anyhow::ensure!(reply.status() == 503);
        let body: Vec<_> = reply.into_body().collect().await;
        anyhow::ensure!(body.len() == chunks);
        anyhow::ensure!(matches!(body.first(), Some(Ok(chunk)) if &**chunk == b"busy"));
        anyhow::ensure!(!format!("{body:?}").contains("canary"));
    }
    Ok(())
}
