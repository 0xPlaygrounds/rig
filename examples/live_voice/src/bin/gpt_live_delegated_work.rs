//! Full delegated voice-helper example using OpenAI GPT Live (`gpt-live-1.1`),
//! native Decisions delegation (`gpt-6-luna`), wall-time paced 16 kHz input,
//! duplex reply boundaries, `Utterances`, `DecisionItem` + `Thinking` receipts,
//! an observed helper Responses turn with `OutputSchema` + `StallPolicy` +
//! in-memory form tool, `Commentary`, `Usage`, `Mute`, and clean `Close`.
//!
//! Requires `OPENAI_API_KEY`.
//!
//! ```sh
//! cargo run -p live_voice --bin gpt_live_delegated_work [CLIP.wav]
//! ```

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use bytes::Bytes;
use rig::completion::{CompletionRequest, OutputSchema, ToolDefinition};
use rig::decision::{Answer, ChoiceOption, ChoiceValue, Question};
use rig::driver::StallPolicy;
use rig::http_client::DynHttpClient;
use rig::link::socket::Sockets;
use rig::live::{
    Activity, AudioFormat, CaptionAdmission, ContextChannel, DecisionItem, Delegation, HistoryItem,
    InputTrack, LinkObservation, LinkObserver, LiveControl, LiveEvent, LiveMedia, LiveOptions,
    LiveSetup, Pacing, ReplyBoundary, Utterances, VoiceId,
};
use rig::message::Message;
use rig::observer::{Observation, Observed, Observer, observing};
use rig::providers::openai::gpt_live::GptLive;
use rig::providers::openai::{GPT_LIVE_1_1, OpenAIConfig};
use rig::rig_reqwest::ReqwestClient;
use rig::rig_tungstenite::TungsteniteClient;
use rig::session::{Clock, LinkSession};
use serde_json::{Value, json};

#[derive(Default)]
struct CountingLiveObserver {
    frames: Mutex<usize>,
}

impl LinkObserver for CountingLiveObserver {
    fn observe(&self, event: LinkObservation<'_>) {
        if matches!(
            event,
            LinkObservation::Startup { .. }
                | LinkObservation::Sent { .. }
                | LinkObservation::Received { .. }
        ) && let Ok(mut n) = self.frames.lock()
        {
            *n = n.saturating_add(1);
        }
    }
}

#[derive(Default)]
struct CountingHttpObserver {
    attempts: Mutex<usize>,
}

impl Observer for CountingHttpObserver {
    fn observe(&self, event: Observation<'_>) {
        if matches!(event, Observation::Request { .. })
            && let Ok(mut n) = self.attempts.lock()
        {
            *n = n.saturating_add(1);
        }
    }
}

fn read_wav_pcm16_16k(path: &std::path::Path) -> Result<Vec<u8>> {
    let wav = live_voice::wav::Wav::read(path)?;
    let samples = wav.at_rate(AudioFormat::PCM_16K.rate());
    Ok(samples.into_iter().flat_map(i16::to_le_bytes).collect())
}

#[tokio::main]
async fn main() -> Result<()> {
    let clip = std::env::args().nth(1).map_or_else(
        || PathBuf::from("crates/rig-cassette/fixtures/clips/name_sam_rivera.wav"),
        PathBuf::from,
    );
    let config = OpenAIConfig::from_env()?;
    let voice_model = std::env::var("OPENAI_LIVE_MODEL").unwrap_or_else(|_| GPT_LIVE_1_1.into());
    let helper_model =
        std::env::var("OPENAI_HELPER_MODEL").unwrap_or_else(|_| "gpt-6.2-sol".into());

    let setup = LiveSetup {
        model: voice_model,
        instructions: "You are a concise form-filling assistant. Collect the caller's full name \
            and mailing address. Delegate form saves to the backend."
            .into(),
        voice: Some(VoiceId::Named("marin".into())),
        delegation: Delegation::Decisions {
            model: "gpt-6-luna".into(),
            questions: vec![Question::choice(
                Some("helper".into()),
                "Choose whether this turn needs LIGHT or HEAVY helper work.",
                vec![ChoiceOption::new("LIGHT"), ChoiceOption::new("HEAVY")],
            )],
        },
        history: vec![
            HistoryItem::Person("Hi, I would like to fill out the intake form.".into()),
            HistoryItem::Assistant("Of course. What is your full name?".into()),
        ],
        store: Some(false),
        ..LiveSetup::default()
    };

    let track = InputTrack {
        format: AudioFormat::PCM_16K,
        pacing: Pacing::WallTime {
            tick: Duration::from_millis(100),
            max_per_tick: Duration::from_millis(110),
            fill_silence: false,
        },
        stale_after: None,
        backlog_report: Some(Duration::from_millis(500)),
        capacity_bytes: AudioFormat::PCM_16K.bytes_for(Duration::from_secs(30)),
    };
    let boundary = ReplyBoundary {
        silence_ends_after: Duration::from_millis(600),
        hold_for_backend: true,
        ..ReplyBoundary::default()
    };
    let utterances = Utterances {
        admission: CaptionAdmission::Every,
        ..Utterances::default()
    };

    let machine = GptLive::new(setup)
        .with_options(LiveOptions::gpt_live())
        .with_input_track(track)?
        .with_reply_boundary(boundary)
        .with_utterances(utterances);

    let live_observer = Arc::new(CountingLiveObserver::default());
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut session = LinkSession::open(machine, &sockets, config.live_socket()?)
        .with_observer(Arc::clone(&live_observer) as Arc<dyn LinkObserver>);
    let clock = Instant::now();

    // 1. Wait until Ready.
    let mut ready = false;
    while !ready {
        if session.turn(&clock).await?.is_break() {
            bail!("session ended before Ready");
        }
        while let Some(ev) = session.event() {
            if matches!(ev, LiveEvent::Ready { .. }) {
                ready = true;
            }
        }
    }

    // 2. Add decision item + thinking append and wait for both receipts.
    let ControlFlow::Continue(item_cmd) = session.control(
        clock.now(),
        LiveControl::AddDecisionItem(DecisionItem::user(
            "Workspace: the form shows the Name field.",
        )),
    )?
    else {
        bail!("session ended before decision item");
    };
    let ControlFlow::Continue(think_cmd) = session.control(
        clock.now(),
        LiveControl::Context {
            channel: ContextChannel::Thinking,
            text: "Workspace: the form shows the Name field.".into(),
            about: None,
        },
    )?
    else {
        bail!("session ended before thinking append");
    };
    let (mut item_ack, mut think_ack) = (false, false);
    while !(item_ack && think_ack) {
        if session.turn(&clock).await?.is_break() {
            bail!("session ended awaiting setup receipts");
        }
        while let Some(ev) = session.event() {
            if let LiveEvent::Accepted { command, .. } = ev {
                if command == item_cmd {
                    item_ack = true;
                }
                if command == think_cmd {
                    think_ack = true;
                }
            }
        }
    }

    // 3. Stream clip (resampled to 16 kHz PCM16) with speech activity marks.
    let pcm = read_wav_pcm16_16k(&clip)?;
    let _ = session.media(clock.now(), LiveMedia::Activity(Activity::Started))?;
    let chunk_size = AudioFormat::PCM_16K.bytes_for(Duration::from_millis(100));
    for chunk in pcm.chunks(chunk_size.max(2)) {
        let _ = session.media(clock.now(), LiveMedia::Audio(Bytes::copy_from_slice(chunk)))?;
    }
    let _ = session.media(clock.now(), LiveMedia::Activity(Activity::Ended))?;

    // 4. Drive loop: on Delegated + Decided, run observed helper turn and send Commentary.
    let http_observer = Arc::new(CountingHttpObserver::default());
    let observed_http = Observed::new(ReqwestClient::default());
    let helper_client = config.connect(DynHttpClient::new(observed_http));
    let helper = helper_client
        .completion(helper_model)
        .layer(StallPolicy::new(Duration::from_secs(30)));
    let mut form: BTreeMap<String, String> = BTreeMap::new();
    let mut active_delegation: Option<String> = None;

    while matches!(session.turn(&clock).await?, ControlFlow::Continue(())) {
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::PersonSaid { text, .. } => println!("caller: {text}"),
                LiveEvent::Delegated { delegation, .. } => active_delegation = Some(delegation),
                LiveEvent::Decided {
                    delegation,
                    decision,
                    ..
                } => {
                    let chosen = decision.answers.iter().find_map(|ans| match ans {
                        Answer::Choice {
                            choice: ChoiceValue::String(label),
                            ..
                        } => Some(label.clone()),
                        _ => None,
                    });
                    println!("decided helper tier: {chosen:?}");

                    let save_tool = ToolDefinition::new(
                        "save_answer".try_into()?,
                        "Save one form field value.",
                        json!({
                            "type": "object",
                            "properties": {
                                "field": {"type": "string"},
                                "value": {"type": "string"}
                            },
                            "required": ["field", "value"],
                            "additionalProperties": false
                        }),
                    );
                    let schema: schemars::Schema = serde_json::from_value(json!({
                        "type": "object",
                        "properties": {"status": {"type": "string"}},
                        "required": ["status"],
                        "additionalProperties": false
                    }))?;
                    let mut req = CompletionRequest::new(Message::user(
                        "Save the caller's full name Sam Rivera into the `name` field.",
                    ));
                    req.tools = vec![save_tool.into()];
                    req.output_schema = Some(OutputSchema::named("helper_result", schema));
                    let reply = observing(
                        Arc::clone(&http_observer) as Arc<dyn Observer>,
                        helper.call(req),
                    )
                    .await?;
                    if let Some(call) = reply.tool_calls().next()
                        && let Some(field) =
                            call.function.arguments.get("field").and_then(Value::as_str)
                        && let Some(val) =
                            call.function.arguments.get("value").and_then(Value::as_str)
                    {
                        form.insert(field.to_owned(), val.to_owned());
                    }
                    let about = delegation.or_else(|| active_delegation.take());
                    let _ = session.control(
                        clock.now(),
                        LiveControl::Context {
                            channel: ContextChannel::Commentary,
                            text: "The name Sam Rivera was saved. Ask for the address.".into(),
                            about,
                        },
                    )?;
                }
                LiveEvent::Said { text, .. } => println!("assistant: {text}"),
                LiveEvent::Usage { usage, .. } => {
                    println!("usage: {usage:?}");
                    let _ = session.control(clock.now(), LiveControl::Mute(true))?;
                    let _ = session.control(clock.now(), LiveControl::Mute(false))?;
                    let _ = session.control(clock.now(), LiveControl::Close)?;
                }
                LiveEvent::Ended(reason) => println!("ended: {reason}"),
                _ => {}
            }
        }
    }

    println!(
        "saved form={form:?}, observed_live_frames={:?}, observed_http_attempts={:?}",
        live_observer.frames.lock().ok().as_deref(),
        http_observer.attempts.lock().ok().as_deref()
    );
    Ok(())
}
