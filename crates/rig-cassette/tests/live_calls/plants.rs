//! Fakes that are wrong on purpose. A check that does not tell each of them from the
//! real calls it was given proves nothing about the fakes it passes.

use rig_live_fakes::calls::{Provider, Scene};
use serde_json::{Value, json};

/// One mistake in one fake.
pub struct Plant {
    /// The mistake.
    pub says: &'static str,
    /// The scene it shows in.
    pub scene: Scene,
    plays: fn(Provider) -> bool,
    /// Changes the events of the script in order. False drops one.
    change: fn() -> Box<dyn FnMut(&mut Value) -> bool>,
}

impl Plant {
    /// Whether the mistake can be made in the fake of `provider`.
    #[must_use]
    pub fn fits(&self, provider: Provider) -> bool {
        (self.plays)(provider)
    }

    /// What makes a script wrong.
    #[must_use]
    pub fn change(&self) -> Box<dyn FnMut(&mut Value) -> bool> {
        (self.change)()
    }
}

fn is(event: &Value, kind: &str) -> bool {
    event.get("type").and_then(Value::as_str) == Some(kind)
}

fn set(event: &mut Value, pointer: &str, to: Value) {
    if let Some(at) = event.pointer_mut(pointer) {
        *at = to;
    }
}

const fn realtime(provider: Provider) -> bool {
    matches!(provider, Provider::Realtime { .. })
}

/// The mistakes, the first two of which our fakes once made.
pub const PLANTS: &[Plant] = &[
    Plant {
        says: "the error for an unknown tool call names the command it refuses",
        scene: Scene::Refusals,
        plays: realtime,
        change: || {
            Box::new(|event| {
                if event.pointer("/error/code") == Some(&json!("invalid_tool_call_id")) {
                    set(event, "/error/event_id", json!("rt-2"));
                }
                true
            })
        },
    },
    Plant {
        says: "the turn that calls a tool stays open until the answer",
        scene: Scene::Tool,
        plays: |provider| matches!(provider, Provider::Gemini38),
        change: || {
            let mut ends = 0;
            Box::new(move |event| {
                let of = |key: &str| event.pointer(&format!("/serverContent/{key}")).is_some();
                let end = of("generationComplete") || of("turnComplete");
                ends += u32::from(end);
                !end || ends > 2
            })
        },
    },
    Plant {
        says: "a turn completes before the tool it calls was answered",
        scene: Scene::Tool,
        plays: |provider| matches!(provider, Provider::Gemini25),
        change: || {
            Box::new(|event| {
                if let (true, Some(frame)) =
                    (event.get("toolCall").is_some(), event.as_object_mut())
                {
                    frame.insert("serverContent".into(), json!({"turnComplete": true}));
                }
                true
            })
        },
    },
    Plant {
        says: "an error names the refused command beside the error, not in it",
        scene: Scene::Refusals,
        plays: |provider| provider == Provider::GptLive,
        change: || {
            Box::new(|event| {
                let id = event.pointer_mut("/error/client_event_id");
                let id = id.map(Value::take);
                if let Some(error) = event.get_mut("error").and_then(Value::as_object_mut) {
                    error.retain(|key, _| key != "client_event_id");
                }
                if let (Some(id), Some(event)) = (id, event.as_object_mut()) {
                    event.insert("client_event_id".into(), id);
                }
                true
            })
        },
    },
    Plant {
        says: "an unknown id has an error code of its own",
        scene: Scene::Refusals,
        plays: |provider| provider == Provider::GptLive,
        change: || {
            Box::new(|event| {
                if event.pointer("/error/code") == Some(&Value::Null) {
                    set(event, "/error/code", json!("not_found"));
                }
                true
            })
        },
    },
    Plant {
        says: "an interrupted response is told as completed",
        scene: Scene::Interruption,
        plays: realtime,
        change: || {
            Box::new(|event| {
                set(event, "/response/status_details", Value::Null);
                if event.pointer("/response/status") == Some(&json!("cancelled")) {
                    set(event, "/response/status", json!("completed"));
                }
                true
            })
        },
    },
    Plant {
        says: "the end of the person's speech is not told",
        scene: Scene::Turn,
        plays: realtime,
        change: || Box::new(|event| !is(event, "input_audio_buffer.speech_stopped")),
    },
];
