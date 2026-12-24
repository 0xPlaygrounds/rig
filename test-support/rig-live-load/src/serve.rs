//! The fakes, in a process of their own so that their work is not counted.

use std::io::Write as _;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rig_live_fakes::{Audio, Clock, Fake, Protocol, Script};
use serde_json::json;

/// A provider that speaks without a pause for `seconds`, in real time.
fn script(provider: Protocol, seconds: u32) -> Script {
    let opened = Script::new().expect_open(json!({"upgrade": "websocket"}));
    let speech = || Audio::speech(seconds * 10);
    match provider {
        Protocol::OpenAiRealtime => {
            let session = json!({"id": "sess_1", "model": "gpt-realtime"});
            opened
                .ignore(json!({"type": "input_audio_buffer.append"}))
                .send([json!({"type": "session.created", "session": session})])
                .expect(json!({"type": "session.update"}))
                .send([
                    json!({"type": "session.updated", "session": session}),
                    json!({"type": "response.created", "response": {"id": "resp_1"}}),
                ])
                .audio(speech())
                .send([json!({"type": "response.done",
                    "response": {"id": "resp_1", "status": "completed"}})])
        }
        Protocol::GeminiLive => opened
            .ignore(json!({"realtimeInput": {"audio": {}}}))
            .expect(json!({"setup": {}}))
            .send([json!({"setupComplete": {}})])
            .audio(speech())
            .send([json!({"serverContent": {"turnComplete": true}})]),
        _ => opened
            .ignore(json!({"type": "session.input_audio.append"}))
            .expect(json!({"type": "session.start"}))
            .send([json!({"type": "session.started",
                "session": {"id": "live_1", "model": "gpt-live-1.1"}})])
            .audio(speech()),
    }
}

/// Serves as many calls as it is told, one fake for each, until its input ends.
pub fn run(args: Vec<String>) -> Result<()> {
    let [provider, calls, seconds] = args.as_slice() else {
        anyhow::bail!("serve PROVIDER CALLS SECONDS");
    };
    let (provider, calls) = (crate::provider(provider)?, calls.parse::<usize>()?);
    let seconds = seconds.parse::<u32>()?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime
        .block_on(async {
            let (clock, mut fakes) = (Clock::new(), Vec::with_capacity(calls));
            for _ in 0..calls {
                let fake = Fake::start(provider, script(provider, seconds), &clock).await?;
                println!("{}", fake.http_url());
                fakes.push(fake);
            }
            std::io::stdout().flush()?;
            let start = Instant::now();
            let mut ticks = tokio::time::interval(Duration::from_millis(5));
            loop {
                ticks.tick().await;
                clock.advance(start.elapsed().saturating_sub(clock.now()));
            }
            #[allow(unreachable_code, reason = "the loop ends with the process")]
            anyhow::Ok(())
        })
        .context("the fakes")
}
