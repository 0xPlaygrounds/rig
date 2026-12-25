//! Full delegated voice-helper example using OpenAI GPT Live (`gpt-live-1.1`),
//! native Decisions delegation (`gpt-6-luna`), wall-time paced 16 kHz input,
//! duplex reply boundaries, `Utterances`, `DecisionItem` + `Thinking` receipts,
//! an observed streaming Responses helper turn with `OutputSchema` +
//! `Deadline` + `StallPolicy` + in-memory form tool, `Commentary`, `Usage`,
//! `Mute`, and clean `Close`.
//!
//! Requires `OPENAI_API_KEY`.
//!
//! ```sh
//! cargo run -p live_voice --bin gpt_live_delegated_work [CLIP.wav]
//! ```

use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use bytes::Bytes;
use futures::future::{Either, select};
use rig::completion::{CompletionRequest, OutputSchema, ToolDefinition};
use rig::decision::{Answer, ChoiceOption, ChoiceValue, Question};
use rig::driver::{Deadline, StallPolicy};
use rig::http_client::DynHttpClient;
use rig::link::socket::Sockets;
use rig::live::{
    Activity, AudioFormat, CaptionAdmission, CommandId, HistoryItem, InputTrack, LinkObservation,
    LinkObserver, LiveControl, LiveEvent, LiveMedia, LiveSetup, Pacing, ReplyBoundary, Utterances,
    VoiceId,
};
use rig::message::Message;
use rig::observer::{Observation, Observed, Observer, observing};
use rig::providers::openai::gpt_live::{
    ContextChannel, DecisionItem, Delegation, GptLive, GptLiveControl, GptLiveEvent,
};
use rig::providers::openai::{GPT_LIVE_1_1, OpenAIConfig};
use rig::rig_reqwest::ReqwestClient;
use rig::session::{Clock, LinkSession};
use rig::tungstenite::TungsteniteClient;
use serde_json::{Value, json};
use tokio::sync::mpsc;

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

enum ShutdownStage {
    Running,
    AwaitUsageAfterCommentary,
    AwaitMuted {
        cmd: CommandId,
        ack: bool,
        muted: bool,
    },
    AwaitUnmuted {
        cmd: CommandId,
        ack: bool,
        unmuted: bool,
    },
    Closing,
}

struct HelperResult {
    delegation: Option<String>,
    saved: Option<(String, String)>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let clip = std::env::args().nth(1).map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../crates/rig-cassette/fixtures/clips/name_sam_rivera.wav")
        },
        PathBuf::from,
    );
    let config = OpenAIConfig::from_env()?;
    let voice_model = std::env::var("OPENAI_LIVE_MODEL").unwrap_or_else(|_| GPT_LIVE_1_1.into());
    let helper_model =
        std::env::var("OPENAI_HELPER_MODEL").unwrap_or_else(|_| "gpt-6.2-sol".into());

    let setup = LiveSetup {
        model: voice_model,
        instructions: "You are a concise form-filling assistant. Collect the caller's full name \
            and mailing address. Each time the caller gives an answer, delegate it before you \
            reply."
            .into(),
        voice: Some(VoiceId::Named("marin".into())),
        history: vec![
            HistoryItem::Person("Hi, I would like to fill out the intake form.".into()),
            HistoryItem::Assistant("Of course. What is your full name?".into()),
        ],
        ..LiveSetup::default()
    };

    let track = InputTrack {
        format: AudioFormat::PCM_16K,
        pacing: Pacing::WallTime {
            tick: Duration::from_millis(100),
            max_per_tick: Duration::from_millis(110),
            // Context is added as the audio goes on: with none, it is never
            // confirmed and the session expires after 30 seconds.
            fill_silence: true,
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
        .with_delegation(Delegation::Decisions {
            model: "gpt-6-luna".into(),
            questions: vec![Question::choice(
                Some("helper".into()),
                "Choose whether this turn needs LIGHT or HEAVY helper work.",
                vec![ChoiceOption::new("LIGHT"), ChoiceOption::new("HEAVY")],
            )],
        })
        .with_store(false)
        .with_options(GptLive::default_options())
        .with_input_track(track)?
        .with_reply_boundary(boundary)
        .with_utterances(utterances);

    let live_observer = Arc::new(CountingLiveObserver::default());
    let sockets = Sockets::new(TungsteniteClient::new());
    let mut session = LinkSession::open_validated(machine, &sockets, config.live_socket()?)?
        .with_observer(Arc::clone(&live_observer) as Arc<dyn LinkObserver>);
    let clock = Instant::now();
    let deadline = Duration::from_secs(90);

    // 1. Wait until Ready.
    let mut ready = false;
    while !ready {
        if clock.now() >= deadline {
            bail!("timed out waiting for Ready");
        }
        if session.turn(&clock).await?.is_break() {
            bail!("session ended before Ready");
        }
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Ready { .. } => ready = true,
                LiveEvent::Error(err) => bail!("live error before Ready: {err}"),
                _ => {}
            }
        }
    }

    // 2. Add decision item + thinking append and wait for both receipts.
    let ControlFlow::Continue(item_cmd) = session.native(
        clock.now(),
        GptLiveControl::AddDecisionItem(DecisionItem::user(
            "Workspace: the form shows the Name field.",
        )),
    )?
    else {
        bail!("session ended before decision item");
    };
    let ControlFlow::Continue(think_cmd) = session.native(
        clock.now(),
        GptLiveControl::Context {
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
        if clock.now() >= deadline {
            bail!("timed out waiting for setup receipts");
        }
        if session.turn(&clock).await?.is_break() {
            bail!("session ended awaiting setup receipts");
        }
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::Accepted { command, .. } => {
                    if command == item_cmd {
                        item_ack = true;
                    }
                    if command == think_cmd {
                        think_ack = true;
                    }
                }
                LiveEvent::Refused { command, error } => {
                    bail!("setup command {command:?} refused: {error}");
                }
                LiveEvent::Error(err) => bail!("live error awaiting receipts: {err}"),
                _ => {}
            }
        }
    }

    // 3. Stream clip paced at 100 ms intervals while driving session turns,
    //    then emit Activity::Ended once the clip finishes.
    let pcm = read_wav_pcm16_16k(&clip)?;
    let chunk_size = AudioFormat::PCM_16K
        .bytes_for(Duration::from_millis(100))
        .max(2);
    let mut audio_chunks = pcm
        .chunks(chunk_size)
        .map(Bytes::copy_from_slice)
        .collect::<std::collections::VecDeque<_>>();
    let _ = session.media(clock.now(), LiveMedia::Activity(Activity::Started))?;
    let mut next_frame = Some(clock.now());

    // 4. Concurrent helper worker channel so `session.turn` never blocks during HTTP calls.
    let http_observer = Arc::new(CountingHttpObserver::default());
    let (helper_tx, mut helper_rx) = mpsc::channel::<Result<HelperResult>>(4);

    let mut form: BTreeMap<String, String> = BTreeMap::new();
    let mut active_delegation: Option<String> = None;
    let mut latest_transcript = String::new();
    let mut commentary_cmd: Option<CommandId> = None;
    let mut stage = ShutdownStage::Running;
    let mut helper_started = false;

    loop {
        if clock.now() >= deadline {
            bail!("example exceeded 90 s deadline");
        }

        // Handle any completed helper turn before polling the next session tick.
        while let Ok(res) = helper_rx.try_recv() {
            let HelperResult { delegation, saved } = res?;
            let text = if let Some((field, val)) = saved {
                form.insert(field.clone(), val);
                format!("The {field} field was saved. Ask for the mailing address.")
            } else {
                "No form field was extracted yet. Ask the caller to repeat their name.".into()
            };
            let about = delegation.or_else(|| active_delegation.take());
            if let ControlFlow::Continue(cmd) = session.native(
                clock.now(),
                GptLiveControl::Context {
                    channel: ContextChannel::Commentary,
                    text,
                    about,
                },
            )? {
                commentary_cmd = Some(cmd);
            }
        }

        let wake_at = next_frame.unwrap_or(deadline).min(deadline);
        let turned = {
            let turn = pin!(session.turn(&clock));
            let tick = clock.wait_until(wake_at);
            match select(tick, turn).await {
                Either::Left(((), _)) => None,
                Either::Right((flow, _)) => Some(flow?),
            }
        };

        if turned.is_none() && next_frame.is_some() {
            if let Some(chunk) = audio_chunks.pop_front() {
                let _ = session.media(clock.now(), LiveMedia::Audio(chunk))?;
                next_frame = Some(clock.now() + Duration::from_millis(100));
            } else {
                let _ = session.media(clock.now(), LiveMedia::Activity(Activity::Ended))?;
                next_frame = None;
            }
        }

        let over = turned.is_some_and(|f| f.is_break());
        while let Some(ev) = session.event() {
            match ev {
                LiveEvent::PersonSaid { text, .. } => {
                    if !latest_transcript.is_empty() {
                        latest_transcript.push(' ');
                    }
                    latest_transcript.push_str(&text);
                }
                LiveEvent::Native(GptLiveEvent::Delegated { delegation, .. }) => {
                    active_delegation = Some(delegation);
                }
                LiveEvent::Native(GptLiveEvent::Decided {
                    delegation,
                    decision,
                    ..
                }) if !helper_started => {
                    helper_started = true;
                    let chosen = decision.answers.iter().find_map(|ans| match ans {
                        Answer::Choice {
                            choice: ChoiceValue::String(label),
                            ..
                        } => Some(label.clone()),
                        _ => None,
                    });
                    println!("decided helper tier: {chosen:?}");

                    let cfg = config.clone();
                    let model_name = helper_model.clone();
                    let obs = Arc::clone(&http_observer) as Arc<dyn Observer>;
                    let tx = helper_tx.clone();
                    let transcript = latest_transcript.clone();
                    tokio::spawn(async move {
                        let outcome =
                            run_helper(cfg, model_name, obs, delegation, transcript).await;
                        let _ = tx.send(outcome).await;
                    });
                }
                LiveEvent::Accepted { command, .. } => {
                    if commentary_cmd == Some(command) {
                        commentary_cmd = None;
                        stage = ShutdownStage::AwaitUsageAfterCommentary;
                    } else if let ShutdownStage::AwaitMuted { cmd, ack, muted } = &mut stage
                        && *cmd == command
                    {
                        *ack = true;
                        if *muted
                            && let ControlFlow::Continue(next) =
                                session.native(clock.now(), GptLiveControl::Mute(false))?
                        {
                            stage = ShutdownStage::AwaitUnmuted {
                                cmd: next,
                                ack: false,
                                unmuted: false,
                            };
                        }
                    } else if let ShutdownStage::AwaitUnmuted { cmd, ack, unmuted } = &mut stage
                        && *cmd == command
                    {
                        *ack = true;
                        if *unmuted {
                            let _ = session.control(clock.now(), LiveControl::Close)?;
                            stage = ShutdownStage::Closing;
                        }
                    }
                }
                LiveEvent::Refused { command, error } => {
                    bail!("command {command:?} refused: {error}");
                }
                LiveEvent::Usage { usage, .. } => {
                    println!(
                        "usage: input={:?} output={:?}",
                        usage.input_tokens, usage.output_tokens
                    );
                    if matches!(stage, ShutdownStage::AwaitUsageAfterCommentary)
                        && let ControlFlow::Continue(cmd) =
                            session.native(clock.now(), GptLiveControl::Mute(true))?
                    {
                        stage = ShutdownStage::AwaitMuted {
                            cmd,
                            ack: false,
                            muted: false,
                        };
                    }
                }
                LiveEvent::Native(GptLiveEvent::Muted(true)) => {
                    if let ShutdownStage::AwaitMuted { ack, muted, .. } = &mut stage {
                        *muted = true;
                        if *ack
                            && let ControlFlow::Continue(next) =
                                session.native(clock.now(), GptLiveControl::Mute(false))?
                        {
                            stage = ShutdownStage::AwaitUnmuted {
                                cmd: next,
                                ack: false,
                                unmuted: false,
                            };
                        }
                    }
                }
                LiveEvent::Native(GptLiveEvent::Muted(false)) => {
                    if let ShutdownStage::AwaitUnmuted { ack, unmuted, .. } = &mut stage {
                        *unmuted = true;
                        if *ack {
                            let _ = session.control(clock.now(), LiveControl::Close)?;
                            stage = ShutdownStage::Closing;
                        }
                    }
                }
                LiveEvent::Ended(reason) => println!("ended: {reason}"),
                LiveEvent::Error(err) => bail!("live error: {err}"),
                _ => {}
            }
        }
        if over {
            break;
        }
    }

    println!(
        "saved_fields={:?}, observed_live_frames={:?}, observed_http_attempts={:?}",
        form.keys().collect::<Vec<_>>(),
        live_observer.frames.lock().ok().as_deref(),
        http_observer.attempts.lock().ok().as_deref()
    );
    Ok(())
}

async fn run_helper(
    config: OpenAIConfig,
    helper_model: String,
    observer: Arc<dyn Observer>,
    delegation: Option<String>,
    transcript: String,
) -> Result<HelperResult> {
    let observed_http = Observed::new(ReqwestClient::default());
    let helper = config
        .connect(DynHttpClient::new(observed_http))
        .completion(helper_model)
        .layer(Deadline::total(Duration::from_secs(30)))
        .layer(StallPolicy::new(Duration::from_secs(15)));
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
    let prompt = if transcript.is_empty() {
        "Extract and save any caller name mentioned into the `name` field.".to_owned()
    } else {
        format!("Caller said: {transcript}\nSave the caller's full name into the `name` field.")
    };
    let mut req = CompletionRequest::new(Message::user(prompt));
    req.tools = vec![save_tool.into()];
    req.output_schema = Some(OutputSchema::named("helper_result", schema));
    let reply = observing(observer, async move { helper.stream(req)?.finish().await }).await?;
    let saved = reply
        .tool_calls()
        .find(|call| call.function.name == "save_answer")
        .and_then(|call| {
            let field = call
                .function
                .arguments
                .get("field")
                .and_then(Value::as_str)?;
            let val = call
                .function
                .arguments
                .get("value")
                .and_then(Value::as_str)?;
            Some((field.to_owned(), val.to_owned()))
        });
    Ok(HelperResult { delegation, saved })
}
