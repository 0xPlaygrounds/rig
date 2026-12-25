//! The laws of a voice call, on calls that go wrong: a refused command, then
//! an orderly end, a dropped link or a server's error close, all in the middle
//! of a reply that waits for a tool. One application plays every provider.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{Result, ensure};
use base64::Engine as _;
use base64::prelude::BASE64_STANDARD;
use rig_core::http_client::{NoBody, Request};
use rig_core::kit::call::{Asked, Fact, Timeline, Verdict};
use rig_core::link::{Ordered, Protocol as Link, socket::Sockets};
use rig_core::live::{LiveControl, LiveError, LiveEvent, LiveLane, LiveMachine, LiveSetup};
use rig_core::providers::gemini::{GeminiConfig, live::GeminiLive};
use rig_core::providers::openai::{OpenAIConfig, gpt_live::GptLive, realtime::Realtime};
use rig_core::session::{Clock as SessionClock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;
use rig_live_fakes::{Clock, Fake, Protocol, Script};
use serde_json::{Value, json};

#[derive(Clone)]
struct FakeClock(Clock);

impl SessionClock for FakeClock {
    fn now(&self) -> Duration {
        self.0.now()
    }

    fn wait_until(&self, at: Duration) -> rig_core::wasm_compat::WasmBoxedFuture<'static, ()> {
        let clock = self.0.clone();
        Box::pin(async move {
            clock.reach(at).await;
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum End {
    Orderly,
    Dropped,
    ErrorClose,
}

fn setup(model: &str) -> LiveSetup {
    LiveSetup {
        model: model.into(),
        ..LiveSetup::default()
    }
}

/// 100 ms of sound.
fn sound() -> String {
    BASE64_STANDARD.encode([1; 4_800])
}

/// Ask for `cmd`, on the timeline too.
fn ask<M>(
    session: &mut LinkSession<M>,
    call: &mut Timeline,
    now: Duration,
    cmd: LiveControl<M::NativeControl>,
) -> Result<()>
where
    M: LiveMachine,
    M::NativeControl: std::fmt::Debug,
    M::Link: Link<Up = String, Down = String, Lane = LiveLane, Mode = Ordered>,
{
    let what = Asked::of(&cmd);
    let ControlFlow::Continue(id) = session.control(now, cmd)? else {
        anyhow::bail!("the session was over before {what:?}");
    };
    call.asked(now, id, what);
    Ok(())
}

/// The first sound and a tool call; the application sends text and a result
/// that nothing asked for; `refusal` and a second sound; then `end`.
async fn play<M>(
    machine: M,
    dial: impl FnOnce(&Fake) -> Result<Request<NoBody>>,
    protocol: Protocol,
    script: Script,
    end: End,
) -> Result<Timeline>
where
    M: LiveMachine,
    M::NativeControl: std::fmt::Debug,
    M::Link:
        Link<Dial = Request<NoBody>, Up = String, Down = String, Lane = LiveLane, Mode = Ordered>,
{
    let script = match end {
        End::ErrorClose => script.close(1011, "internal error"),
        End::Orderly | End::Dropped => script,
    };
    let clock = Clock::new();
    let mut fake = Some(Fake::start(protocol, script, &clock).await?);
    let clock = FakeClock(clock);
    let request = match &fake {
        Some(fake) => dial(fake)?,
        None => anyhow::bail!("no fake"),
    };
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut session = LinkSession::open(machine, &sockets, request);
    let (mut call, mut sounds) = (Timeline::default(), 0);
    loop {
        let turn = tokio::time::timeout(Duration::from_secs(5), session.turn(&clock)).await?;
        let now = clock.now();
        while let Some(event) = session.event() {
            let event = event.into_common();
            call.told(now, event.clone());
            match event {
                LiveEvent::ToolCall { reply, .. } => {
                    let (call_id, output) = ("nobody_asked".to_owned(), "{}".to_owned());
                    let result = LiveControl::ToolResult {
                        reply,
                        call: call_id,
                        output,
                    };
                    ask(&mut session, &mut call, now, result)?;
                    ask(
                        &mut session,
                        &mut call,
                        now,
                        LiveControl::Text("hello".into()),
                    )?;
                }
                LiveEvent::Audio(_) => {
                    sounds += 1;
                    match end {
                        End::Orderly if sounds == 2 => {
                            ask(&mut session, &mut call, now, LiveControl::Close)?;
                        }
                        // Its sockets go with it, and send no close frame.
                        End::Dropped if sounds == 2 => drop(fake.take()),
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        match turn {
            Ok(ControlFlow::Continue(())) => {}
            Ok(ControlFlow::Break(())) => {
                call.over(now, None);
                return Ok(call);
            }
            Err(error) => {
                call.over(now, Some(error.to_string()));
                return Ok(call);
            }
        }
    }
}

/// Every law holds, and the call put to the test those it was made for. A
/// refusal is told with its command, or as an error where none is named.
fn check(who: &str, end: End, refusals: usize, call: &Timeline) -> Result<()> {
    for (law, verdict) in call.judge() {
        ensure!(
            !verdict.is_broken(),
            "{who} {end:?}: {}: {verdict:?}\n{call:#?}",
            law.id
        );
        let made_for = [
            "call-ends-once",
            "command-told-once",
            "refusal-is-local",
            "one-end",
        ];
        ensure!(
            !made_for.contains(&law.id) || verdict == Verdict::Kept,
            "{who} {end:?} never tested {}\n{call:#?}",
            law.id
        );
    }
    let count = |test: fn(&Fact) -> bool| call.0.iter().filter(|(_, fact)| test(fact)).count();
    let refused = count(|fact| {
        matches!(
            fact,
            Fact::Told(LiveEvent::Refused { .. } | LiveEvent::Error(LiveError::Provider { .. }))
        )
    });
    ensure!(
        refused == refusals,
        "{who} {end:?}: {refused} refusals\n{call:#?}"
    );
    let sounds = count(|fact| matches!(fact, Fact::Told(LiveEvent::Audio(_))));
    ensure!(sounds == 2, "{who} {end:?}: {sounds} sounds\n{call:#?}");
    let failed = count(|fact| {
        matches!(
            fact,
            Fact::Told(LiveEvent::Error(LiveError::Closed { .. })) | Fact::Over(Some(_))
        )
    });
    ensure!(
        (failed > 0) == (end != End::Orderly),
        "{who} {end:?}: {failed} errors\n{call:#?}"
    );
    Ok(())
}

const ENDS: [End; 3] = [End::Orderly, End::Dropped, End::ErrorClose];

#[tokio::test]
async fn gemini_keeps_the_laws_when_a_call_goes_wrong() -> Result<()> {
    let audio = || {
        let data = json!({"mimeType": "audio/pcm;rate=24000", "data": sound()});
        json!({"serverContent": {"modelTurn": {"parts": [{"inlineData": data}]}}})
    };
    for end in ENDS {
        let script = Script::new()
            .expect_open(json!({"upgrade": "websocket"}))
            .expect(json!({"setup": {}}))
            .send([
                json!({"setupComplete": {}}),
                audio(),
                json!({"toolCall": {"functionCalls": [{"id": "c1", "name": "weather", "args": {}}]}}),
            ])
            .expect(json!({}))
            .send([audio()]);
        let dial = |fake: &Fake| {
            Ok(GeminiConfig::new("key")
                .with_base_url(fake.http_url())
                .live_socket()?)
        };
        let machine = GeminiLive::new(setup("gemini-4-live"));
        let call = play(machine, dial, Protocol::GeminiLive, script, end).await?;
        // Gemini refuses no command: only the unasked result is refused, here.
        check("Gemini", end, 1, &call)?;
    }
    Ok(())
}

fn openai(fake: &Fake) -> OpenAIConfig {
    OpenAIConfig::new("key").with_base_url(format!("{}/v1", fake.http_url()))
}

#[tokio::test]
async fn realtime_keeps_the_laws_when_a_call_goes_wrong() -> Result<()> {
    let audio = |response: &str| {
        json!({"type": "response.output_audio.delta", "response_id": response, "item_id": "i",
            "content_index": 0, "delta": sound()})
    };
    let session: Value = json!({"id": "sess_1", "model": "gpt-realtime-mini"});
    for end in ENDS {
        let script = Script::new()
            .ignore(json!({"type": "response.create"}))
            .expect_open(json!({"upgrade": "websocket"}))
            .send([json!({"type": "session.created", "session": session})])
            .expect(json!({"type": "session.update"}))
            .send([
                json!({"type": "session.updated", "session": session}),
                json!({"type": "response.created", "response": {"id": "r"}}),
                audio("r"),
                json!({"type": "response.function_call_arguments.done", "response_id": "r",
                    "call_id": "c1", "name": "weather", "arguments": "{}"}),
                // The text waits for this.
                json!({"type": "response.done", "response": {"id": "r", "status": "completed"}}),
            ])
            .expect(json!({"type": "conversation.item.create"}))
            .send([
                json!({"type": "error", "error": {"type": "invalid_request_error",
                    "code": "invalid_value", "message": "no"}}),
                json!({"type": "response.created", "response": {"id": "s"}}),
                audio("s"),
            ]);
        let dial = |fake: &Fake| Ok(openai(fake).realtime_socket("gpt-realtime-mini")?);
        let machine = Realtime::new(setup("gpt-realtime-mini"));
        let call = play(machine, dial, Protocol::OpenAiRealtime, script, end).await?;
        check("Realtime", end, 2, &call)?;
    }
    Ok(())
}

#[tokio::test]
async fn gpt_live_keeps_the_laws_when_a_call_goes_wrong() -> Result<()> {
    let audio = || json!({"type": "session.output_audio.delta", "delta": sound()});
    for end in ENDS {
        let mut script = Script::new()
            .expect_open(json!({"upgrade": "websocket"}))
            .expect(json!({"type": "session.start"}))
            .send([
                json!({"type": "session.started", "session": {"id": "l", "model": "gpt-live-1"}}),
                audio(),
                json!({"type": "session.delegation.created",
                    "delegation": {"id": "c1", "target": "client"}}),
            ])
            .expect(json!({"type": "response.item.create"}))
            .send([
                json!({"type": "error", "error": {"client_event_id": "c-2",
                    "code": "content_filter", "message": "no", "param": "item.content"}}),
                audio(),
            ]);
        if end == End::Orderly {
            script = script
                .expect(json!({"type": "session.close"}))
                .send([json!({"type": "session.closed", "reason": "done"})])
                .close(1000, "");
        }
        let dial = |fake: &Fake| Ok(openai(fake).live_socket()?);
        let machine = GptLive::new(setup("gpt-live-1"));
        let call = play(machine, dial, Protocol::GptLive, script, end).await?;
        check("GPT Live", end, 2, &call)?;
    }
    Ok(())
}
