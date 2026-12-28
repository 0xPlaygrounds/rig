//! Differences between a fake and its provider that are left as they are.

use rig_live_fakes::calls::Scene;

use super::compare::Drift;
use super::providers::Model;

/// One difference, and why the fake keeps it.
pub struct Known {
    /// The start of the names of the models that show it.
    pub model: &'static str,
    /// The scenes it shows in, or none for all.
    pub scenes: &'static [Scene],
    /// A part of the line that tells it.
    pub says: &'static str,
    /// Why it stays.
    pub reason: &'static str,
}

/// The differences that stay.
pub const KNOWN: &[Known] = &[
    Known {
        model: "gpt-realtime",
        scenes: &[],
        says: "only the fake: rate_limits.updated",
        reason: "how often an account is told its limits is its own: always on one, rarely on another",
    },
    Known {
        model: "gpt-realtime-2.1",
        scenes: &[
            Scene::Hangup,
            Scene::Interruption,
            Scene::UhHuhReply,
            Scene::BystanderReply,
        ],
        says: "/phase = ",
        reason: "a story is told as an answer or as commentary, and which is more frequent has changed",
    },
    Known {
        model: "gpt-realtime-mini",
        scenes: &[Scene::Hangup],
        says: "only the fake: conversation.item.input_audio_transcription.completed",
        reason: "the call may be over before it has written down the question",
    },
    Known {
        model: "gpt-realtime-mini",
        scenes: &[Scene::Meantime],
        says: "response.output_audio.delta after \"falls silent\"",
        reason: "its answer begins to sound at about the time the result comes, before it or after",
    },
    Known {
        model: "gemini-3.8",
        scenes: &[Scene::TwoInterruptions],
        says: "the fake lacks: generationComplete after \"speaks\"",
        reason: "it has often made all of a short answer before the person speaks over it",
    },
    Known {
        model: "gpt-live-1.2",
        scenes: &[Scene::LongSpeech],
        says: "the fake lacks: session.output_transcript.delta after \"answers the call\"",
        reason: "1.2 backchannels during long speech (5 of 5), where 1.1 listens silently (0 of 5)",
    },
];

/// The entry that explains `drift` of the fake of `model` in `scene`.
#[must_use]
pub fn known(model: &Model, scene: Scene, drift: &Drift) -> Option<&'static Known> {
    let says = drift.to_string();
    KNOWN.iter().find(|known| {
        model.name.starts_with(known.model)
            && (known.scenes.is_empty() || known.scenes.contains(&scene))
            && says.contains(known.says)
    })
}
