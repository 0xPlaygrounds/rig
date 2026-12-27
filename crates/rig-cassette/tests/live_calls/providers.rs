//! The models that are checked, and one call to each: to its provider or its fake.

use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rig_core::completion::ToolDefinition;
use rig_core::live::{HistoryItem, LiveControl, LiveSetup};
use rig_core::providers::gemini::GeminiConfig;
use rig_core::providers::gemini::live::{GeminiLive, GeminiLiveControl};
use rig_core::providers::openai::OpenAIConfig;
use rig_core::providers::openai::gpt_live::{ContextChannel, GptLive, GptLiveControl};
use rig_core::providers::openai::realtime::{
    ConversationItem, MessageContent, MessageRole, Realtime, RealtimeControl,
};
use rig_live_fakes::calls::{Moment, Provider, Scene};
use rig_live_fakes::{Clock, Fake, Script};
use serde_json::json;

use super::call::{Call, NOTE, Subject, play};

fn setup(model: &str, scene: Scene) -> Result<LiveSetup> {
    let city =
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]});
    Ok(LiveSetup {
        model: model.to_owned(),
        instructions: "Speak English. When asked for a story, tell a long one. Answer any other question in one short \
            sentence. For any question about the weather, call get_weather without saying anything first, and then say what it answers. Never go back to a story that was interrupted."
            .to_owned(),
        tools: vec![ToolDefinition::new("get_weather".try_into()?, "The weather in a city right now.", city)],
        history: match scene {
            Scene::Remembers | Scene::Resumes => vec![
                HistoryItem::Person(NOTE.into()),
                HistoryItem::Assistant("Noted.".into()),
            ],
            _ => Vec::new(),
        },
        ..LiveSetup::default()
    })
}

fn realtime(
    config: &OpenAIConfig,
    model: &str,
    scene: Scene,
    bound: Duration,
) -> Result<Subject<Realtime>> {
    Ok(Subject {
        machine: match scene {
            Scene::Pressed | Scene::PressedOver | Scene::PressedAtTool => {
                Realtime::new(setup(model, scene)?).manual_turns()
            }
            _ => Realtime::new(setup(model, scene)?),
        }
        .with_reply_timeout(bound),
        dial: config.realtime_socket(model)?,
        resumes: None,
        hears_the_person: true,
        note: LiveControl::Native(RealtimeControl::Append(ConversationItem::Message {
            role: MessageRole::User,
            content: vec![MessageContent::InputText { text: NOTE.into() }],
        })),
        refusals: vec![
            (
                "sends a malformed item",
                LiveControl::Native(RealtimeControl::Append(ConversationItem::Message {
                    role: MessageRole::Assistant,
                    content: vec![MessageContent::InputText {
                        text: "hello".into(),
                    }],
                })),
            ),
            (
                "answers no call",
                LiveControl::Native(RealtimeControl::Append(
                    ConversationItem::FunctionCallOutput {
                        call_id: "call_nobody".into(),
                        output: "{}".into(),
                    },
                )),
            ),
        ],
    })
}

fn gpt_live(
    config: &OpenAIConfig,
    model: &str,
    scene: Scene,
    bound: Duration,
) -> Result<Subject<GptLive>> {
    let mut setup = setup(model, scene)?;
    setup.instructions = "Speak English. When asked for a story, tell a long one. Answer any other question in one short \
        sentence. For any question about the weather, delegate to the client, and say what it answers. Never go back to a story that was interrupted.".into();
    setup.tools.clear();
    Ok(Subject {
        machine: GptLive::new(setup).with_silent_timeout(bound),
        dial: config.live_socket()?,
        resumes: None,
        hears_the_person: false,
        note: LiveControl::Native(GptLiveControl::Context {
            channel: ContextChannel::Thinking,
            text: NOTE.into(),
            about: None,
        }),
        refusals: vec![
            (
                "removes no item",
                LiveControl::Native(GptLiveControl::RemoveDecisionItem("item_nobody".into())),
            ),
            (
                "sends a malformed item",
                LiveControl::Native(GptLiveControl::BackendItem(json!({"type": "nonsense"}))),
            ),
            (
                "answers no call",
                LiveControl::Native(GptLiveControl::Context {
                    channel: ContextChannel::Commentary,
                    text: "{}".into(),
                    about: Some("item_nobody".into()),
                }),
            ),
        ],
    })
}

fn gemini(
    config: &GeminiConfig,
    model: &str,
    scene: Scene,
    bound: Duration,
) -> Result<Subject<GeminiLive>> {
    let mut setup = setup(model, scene)?;
    if matches!(scene, Scene::Pressed | Scene::PressedAtTool) {
        setup.extra = Some(json!({"realtimeInputConfig": {
            "automaticActivityDetection": {"disabled": true}}}));
    }
    Ok(Subject {
        machine: GeminiLive::new(setup)
            .with_silent_timeout(bound)
            .with_resumption(scene == Scene::Resumes),
        dial: config.live_socket()?,
        resumes: Some(GeminiLive::for_reconnect),
        hears_the_person: true,
        note: LiveControl::Native(GeminiLiveControl::Append(vec![HistoryItem::Person(
            NOTE.into(),
        )])),
        refusals: Vec::new(),
    })
}

/// A model that is checked.
#[derive(Clone, Copy, Debug)]
pub struct Model {
    /// Its name, as its provider knows it.
    pub name: &'static str,
    /// The fake that plays it.
    pub fake: Provider,
    /// What a minute of these calls costs, in US dollars: an estimate from the tokens
    /// they reported in December 2026, set high.
    pub per_minute: f64,
}

/// The models a full run checks.
pub const MODELS: [Model; 7] = [
    Model {
        name: "gpt-realtime-mini",
        fake: Provider::Realtime { phases: false },
        per_minute: 0.08,
    },
    Model {
        name: "gpt-realtime-2.1",
        fake: Provider::Realtime { phases: true },
        per_minute: 0.25,
    },
    Model {
        name: "gpt-live-1.1",
        fake: Provider::GptLive,
        per_minute: 0.10,
    },
    Model {
        name: "gpt-live-1.2",
        fake: Provider::GptLive,
        per_minute: 0.10,
    },
    Model {
        name: "gemini-2.5-flash-native-audio-latest",
        fake: Provider::Gemini25,
        per_minute: 0.10,
    },
    Model {
        name: "gemini-3.8-live",
        fake: Provider::Gemini38,
        per_minute: 0.25,
    },
    Model {
        name: "gemini-4-live",
        fake: Provider::Gemini38,
        per_minute: 0.25,
    },
];

/// The virtual clock of a fake, which a call runs through faster than real time.
#[derive(Clone)]
struct Fast(Clock);

impl rig_core::session::Clock for Fast {
    fn now(&self) -> Duration {
        self.0.now()
    }

    fn wait_until(&self, at: Duration) -> rig_core::wasm_compat::WasmBoxedFuture<'static, ()> {
        let clock = self.0.clone();
        Box::pin(async move { clock.reach(at).await })
    }
}

/// How a provider is lost in the middle of a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lost {
    /// Its socket ends, with no close frame.
    Dropped,
    /// Its socket stays open, and nothing comes.
    Stalled,
    /// The same, on a session that is told to wait no longer than this for it.
    Bounded(Duration),
}

impl Model {
    /// Why `scene` tells nothing of this model, if it tells nothing. It is not checked.
    #[must_use]
    pub fn skips(&self, scene: Scene) -> Option<&'static str> {
        let both = ["gpt-realtime-2.1", "gemini-4-live"].contains(&self.name);
        match (scene, self.fake) {
            (Scene::Refusals, Provider::Gemini25 | Provider::Gemini38) => {
                Some("it refuses no command")
            }
            (Scene::TwoTools, _) if !both => Some("it calls one tool at a time"),
            (Scene::Noted, Provider::Gemini25) => {
                Some("it makes no use of what it is told in the middle of a call")
            }
            (Scene::Written | Scene::WrittenOver, Provider::GptLive) => Some("it takes no text"),
            (Scene::WrittenOver, Provider::Gemini25 | Provider::Gemini38) => {
                Some("what is written interrupts it, and the question spoken next cuts the answer")
            }
            (Scene::Resumes, Provider::Realtime { .. } | Provider::GptLive) => {
                Some("it resumes no session")
            }
            (Scene::Pressed | Scene::PressedOver | Scene::PressedAtTool, Provider::GptLive) => {
                Some("it hears all the time")
            }
            (Scene::PressedOver, Provider::Gemini25 | Provider::Gemini38) => {
                Some("it stops for whoever speaks, cut or not")
            }
            (Scene::PressedOver, Provider::Realtime { phases: true }) => {
                Some("its story mostly goes on for longer than a call may last")
            }
            (Scene::Remembers, Provider::Realtime { .. }) => Some("it starts with no history"),
            (Scene::LongSpeech, Provider::Gemini25) => {
                Some("it withdraws the tool on speech and stalls after long speech")
            }
            (Scene::UhHuhReply | Scene::UhHuhTool, Provider::Gemini25 | Provider::Gemini38) => {
                Some("it ignores the uh-huh clip")
            }
            (Scene::UhHuhReply | Scene::UhHuhTool, Provider::GptLive) => {
                Some("it ignores the uh-huh clip without app marks")
            }
            (
                Scene::UhHuhReplyMarked
                | Scene::UhHuhToolMarked
                | Scene::BystanderReplyMarked
                | Scene::BystanderToolMarked,
                Provider::Realtime { .. } | Provider::Gemini25 | Provider::Gemini38,
            ) => Some("the provider detects speech itself"),
            (Scene::BystanderTool, Provider::GptLive) if self.name == "gpt-live-1.2" => {
                Some("without app marks, it drops a tool result sent while another voice speaks")
            }
            (Scene::TvReply, _) if !["gpt-live-1.2", "gemini-4-live"].contains(&self.name) => {
                Some("a continuous television stalls its speech detector")
            }
            (Scene::TvTool, _) if self.name != "gpt-live-1.2" => {
                Some("a continuous television keeps its speech detector open")
            }
            _ => None,
        }
    }

    /// Plays the tool scene with the model's fake, which is `lost` at `moment`.
    ///
    /// # Errors
    /// When this side fails, or the fake was not played up to `moment`.
    pub async fn lost(&self, moment: Moment, lost: Lost) -> Result<Call> {
        let clock = Clock::new();
        let script = self.fake.play_until(moment);
        let fake = Fake::start(self.fake.protocol(), script, &clock).await?;
        let (key, base) = ("key".to_owned(), Some(fake.http_url()));
        let fast = Fast(clock.clone());
        let bound = match lost {
            Lost::Bounded(bound) => bound,
            Lost::Dropped | Lost::Stalled => Duration::ZERO,
        };
        let time = async {
            loop {
                tokio::time::sleep(Duration::from_millis(1)).await;
                clock.advance(Duration::from_millis(10));
            }
        };
        let leave = async {
            fake.finish().await?;
            if lost == Lost::Dropped {
                drop(fake);
            } else {
                // It is kept for as long as the call lasts.
                std::future::pending::<()>().await;
            }
            std::future::pending::<Result<()>>().await
        };
        tokio::select! {
            call = self.call(Scene::Tool, key, base, &fast, bound) => call,
            () = time => anyhow::bail!("time ended"),
            left = leave => left.and_then(|()| anyhow::bail!("the fake left the call")),
        }
    }

    /// The environment variable that holds its provider's key.
    #[must_use]
    pub const fn key(&self) -> &'static str {
        match self.fake {
            Provider::Realtime { .. } | Provider::GptLive => "OPENAI_API_KEY",
            Provider::Gemini25 | Provider::Gemini38 => "GEMINI_API_KEY",
        }
    }

    /// A `bound` of zero is none.
    async fn call(
        &self,
        scene: Scene,
        key: String,
        base: Option<String>,
        clock: &impl rig_core::session::Clock,
        bound: Duration,
    ) -> Result<Call> {
        let name = match scene {
            Scene::BadModel => format!("{}-nobody", self.name),
            _ => self.name.to_owned(),
        };
        let openai = |key, base: Option<String>| match base {
            Some(base) => OpenAIConfig::new(key).with_base_url(format!("{base}/v1")),
            None => OpenAIConfig::new(key),
        };
        match self.fake {
            Provider::Realtime { .. } => {
                Box::pin(play(
                    scene,
                    realtime(&openai(key, base), &name, scene, bound)?,
                    clock,
                ))
                .await
            }
            Provider::GptLive => {
                Box::pin(play(
                    scene,
                    gpt_live(&openai(key, base), &name, scene, bound)?,
                    clock,
                ))
                .await
            }
            Provider::Gemini25 | Provider::Gemini38 => {
                let config = GeminiConfig::new(key);
                let config = match base {
                    Some(base) => config.with_base_url(base),
                    None => config,
                };
                Box::pin(play(scene, gemini(&config, &name, scene, bound)?, clock)).await
            }
        }
    }

    /// Plays `scene` with the provider itself, which costs money.
    ///
    /// # Errors
    /// When its key is not set, or the application side fails.
    pub async fn real(&self, scene: Scene) -> Result<Call> {
        let key = std::env::var(self.key()).with_context(|| format!("no {}", self.key()))?;
        self.call(scene, key, None, &Instant::now(), Duration::ZERO)
            .await
    }

    /// Plays `scene` with the model's fake, or with it made `wrong`.
    ///
    /// # Errors
    /// When either side fails, or the fake was not played to its end.
    pub async fn faked(&self, scene: Scene, wrong: impl FnOnce(Script) -> Script) -> Result<Call> {
        let clock = Clock::new();
        let script = wrong(self.fake.play(scene));
        let fake = Fake::start(self.fake.protocol(), script, &clock).await?;
        let ticks = clock.clone();
        let time = async move {
            loop {
                tokio::time::sleep(Duration::from_millis(1)).await;
                ticks.advance(Duration::from_millis(10));
            }
        };
        let (key, base) = ("key".to_owned(), Some(fake.http_url()));
        let clock = Fast(clock);
        let whole = async {
            let call = self.call(scene, key, base, &clock, Duration::ZERO).await?;
            let played = tokio::time::timeout(Duration::from_secs(5), fake.finish()).await;
            let played = match played {
                Ok(played) => played.map(drop).map_err(anyhow::Error::from),
                Err(_) => Err(anyhow::anyhow!(
                    "it waits for more than the application did"
                )),
            };
            // What the call broke says more than which frame the fake missed.
            played.with_context(|| {
                let broken: Vec<_> = call.broken.clone();
                format!("the call broke {broken:?}")
            })?;
            anyhow::Ok(call)
        };
        let call = tokio::select! {
            call = whole => call,
            () = time => anyhow::bail!("time ended"),
        };
        call.with_context(|| format!("the fake of {} in {}", self.name, scene.name()))
    }
}
