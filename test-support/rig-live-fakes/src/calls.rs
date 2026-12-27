//! Fakes of whole calls: what each provider does when a person asks, interrupts,
//! waits for a tool, sends something it refuses, or hangs up.
//!
//! A [`Provider`] plays one side of a [`Scene`], reacting to the microphone and to
//! the commands of any client. `rig-cassette`'s `live_calls` tests play the same scenes on the real
//! providers, and tells where a fake here does something else.

use std::time::Duration;

use serde_json::{Value, json};

use crate::script::Step;
use crate::{Audio, Protocol, Script};

/// A provider whose behavior in a call is known, by the family of its model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    /// OpenAI Realtime. Its newer models name the phase of each item.
    Realtime { phases: bool },
    /// OpenAI GPT Live.
    GptLive,
    /// Gemini Live 2.5: a turn that calls a tool completes once it was answered.
    Gemini25,
    /// Gemini Live 3.8 and 4: a turn that calls a tool completes at once, and the
    /// server reports voice activity and resumption handles unasked.
    Gemini38,
}

/// A call in which the person says what the scene needs, and the provider answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scene {
    /// One question and its answer.
    Turn,
    /// A second question over the answer to the first.
    Interruption,
    /// Two interruptions, the second of the answer to the first.
    TwoInterruptions,
    /// A question that is written during a spoken answer.
    Written,
    /// A tool call named `get_weather`, answered at any later time, then the answer.
    Tool,
    /// The same, with a second question while the tool runs, whose result comes while
    /// that question is answered. Gemini 2.5 withdraws the call and makes it again.
    Meantime,
    /// The same, whose result comes while the person still asks the second question.
    Overlap,
    /// One question that takes two calls of the tool, whose results come one by one, the
    /// last call's first.
    TwoTools,
    /// A fact the application gives while the model speaks, and a question about it.
    Noted,
    /// A question about what was said before the session began.
    Remembers,
    /// A question that is written during a spoken answer nobody cuts, and one that is
    /// spoken over it.
    WrittenOver,
    /// A tool whose result comes while the model talks on, as it was asked to.
    Talking,
    /// The link is lost after an answer, and resumed. Then a question about that one, and
    /// one about what was said before the first session began.
    Resumes,
    /// The application ends the person's turns itself: a question over an answer, which it
    /// cuts.
    Pressed,
    /// The same, of an answer that it does not cut. Realtime makes no second reply
    /// meanwhile, and refuses to.
    PressedOver,
    /// The same, while a tool runs, whose result comes while they speak.
    PressedAtTool,
    /// The commands the provider refuses, in order, then one question. On Realtime
    /// a malformed item and a result for no call; on GPT Live the removal of an
    /// item that is not there, a malformed backend item and commentary on no
    /// delegation. Gemini refuses none.
    Refusals,
    /// A question whose answer the client hangs up on.
    Hangup,
    /// A model that does not exist.
    BadModel,
    /// Speech longer than 30 seconds while a tool result waits.
    LongSpeech,
    /// The person cancels a slow tool by voice and asks another question; the result
    /// still arrives later.
    CancelTool,
    /// "Uh-huh" over a reply in progress.
    UhHuhReply,
    /// "Uh-huh" while a tool runs.
    UhHuhTool,
    /// "Uh-huh" over a reply, marked as speech by the application's detector.
    UhHuhReplyMarked,
    /// "Uh-huh" while a tool runs, marked as speech by the application's detector.
    UhHuhToolMarked,
    /// A second person in the room over a reply in progress.
    BystanderReply,
    /// A second person in the room while a tool runs.
    BystanderTool,
    /// A second person in the room over a reply, marked as speech by the application's detector.
    BystanderReplyMarked,
    /// A second person in the room while a tool runs, marked as speech by the application's detector.
    BystanderToolMarked,
    /// A quiet continuous television under the person's speech and over a reply.
    TvReply,
    /// A quiet continuous television under the person's speech and while a tool runs.
    TvTool,
}

impl Scene {
    /// Every scene.
    pub const ALL: [Self; 31] = [
        Self::Turn,
        Self::Interruption,
        Self::TwoInterruptions,
        Self::Written,
        Self::Tool,
        Self::Meantime,
        Self::Overlap,
        Self::TwoTools,
        Self::Noted,
        Self::Remembers,
        Self::WrittenOver,
        Self::Talking,
        Self::Resumes,
        Self::Pressed,
        Self::PressedOver,
        Self::PressedAtTool,
        Self::Refusals,
        Self::Hangup,
        Self::BadModel,
        Self::LongSpeech,
        Self::CancelTool,
        Self::UhHuhReply,
        Self::UhHuhTool,
        Self::UhHuhReplyMarked,
        Self::UhHuhToolMarked,
        Self::BystanderReply,
        Self::BystanderTool,
        Self::BystanderReplyMarked,
        Self::BystanderToolMarked,
        Self::TvReply,
        Self::TvTool,
    ];

    /// Its name, for people.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Turn => "turn",
            Self::Interruption => "interruption",
            Self::TwoInterruptions => "two-interruptions",
            Self::Written => "written",
            Self::Tool => "slow-tool",
            Self::Meantime => "meantime",
            Self::Overlap => "overlap",
            Self::TwoTools => "two-tools",
            Self::Noted => "noted",
            Self::Remembers => "remembers",
            Self::WrittenOver => "written-over",
            Self::Talking => "talking",
            Self::Resumes => "resumes",
            Self::Pressed => "pressed",
            Self::PressedOver => "pressed-over",
            Self::PressedAtTool => "pressed-at-tool",
            Self::Refusals => "refusals",
            Self::Hangup => "hangup",
            Self::BadModel => "bad-model",
            Self::LongSpeech => "long-speech",
            Self::CancelTool => "cancel-tool",
            Self::UhHuhReply => "uh-huh-reply",
            Self::UhHuhTool => "uh-huh-tool",
            Self::UhHuhReplyMarked => "uh-huh-reply-marked",
            Self::UhHuhToolMarked => "uh-huh-tool-marked",
            Self::BystanderReply => "bystander-reply",
            Self::BystanderTool => "bystander-tool",
            Self::BystanderReplyMarked => "bystander-reply-marked",
            Self::BystanderToolMarked => "bystander-tool-marked",
            Self::TvReply => "tv-reply",
            Self::TvTool => "tv-tool",
        }
    }
}

/// A moment of [`Scene::Tool`] at which a provider can be lost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moment {
    /// The session is ready, and nobody has spoken.
    Ready,
    /// The model called the tool, and waits.
    Called,
    /// The tool's result came, and nothing was said of it.
    Returned,
    /// The model is in the middle of its answer to the result.
    Speaking,
}

impl Moment {
    /// Every moment, in order.
    pub const ALL: [Self; 4] = [Self::Ready, Self::Called, Self::Returned, Self::Speaking];
}

impl Provider {
    /// Its side of [`Scene::Tool`] up to `moment`, and no further. A fake that played
    /// it keeps its socket and sends nothing; one that is dropped then takes the socket
    /// with it, without a close frame.
    #[must_use]
    pub fn play_until(self, moment: Moment) -> Script {
        let mut script = self.play(Scene::Tool);
        let kind = |event: &Value| {
            event
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        let called = |event: &Value| {
            event.get("toolCall").is_some()
                || kind(event) == "session.delegation.created"
                || event.pointer("/response/output/0/type") == Some(&json!("function_call"))
        };
        let result = |pattern: &Value| {
            pattern.get("toolResponse").is_some()
                || ["session.commentary.append", "response.create"]
                    .contains(&kind(pattern).as_str())
        };
        let at = |found: &dyn Fn(&Step) -> bool| script.steps.iter().position(found);
        let last = match moment {
            Moment::Ready => at(&|step| {
                matches!(step, Step::Send(event)
                if event.get("setupComplete").is_some()
                    || ["session.updated", "session.started"].contains(&kind(event).as_str()))
            }),
            Moment::Called => at(&|step| matches!(step, Step::Send(event) if called(event))),
            Moment::Returned => {
                at(&|step| matches!(step, Step::Expect { pattern, .. } if result(pattern)))
            }
            Moment::Speaking => at(&|step| matches!(step, Step::Audio(audio) if audio.speech)),
        };
        script.steps.truncate(last.map_or(0, |last| last + 1));
        script
    }

    /// The wire it speaks.
    #[must_use]
    pub const fn protocol(self) -> Protocol {
        match self {
            Self::Realtime { .. } => Protocol::OpenAiRealtime,
            Self::GptLive => Protocol::GptLive,
            Self::Gemini25 | Self::Gemini38 => Protocol::GeminiLive,
        }
    }

    /// Its side of `scene`, from the handshake to the end of the call.
    #[must_use]
    pub fn play(self, scene: Scene) -> Script {
        match self {
            Self::Realtime { phases } => Realtime { phases, scene }.play(),
            Self::GptLive => gpt_live(scene),
            Self::Gemini25 | Self::Gemini38 => gemini(scene, self == Self::Gemini38),
        }
    }
}

const QUESTION: &str = "What is the capital of France?";
/// Of the two questions a tool scene asks meanwhile, it answers the second.
const ANSWER: &str = "The answer is twelve.";
const PARIS: &str = "It is Paris.";
const WEATHER: &str = "It is clear and 18 degrees.";

struct Realtime {
    phases: bool,
    scene: Scene,
}

impl Realtime {
    fn play(&self) -> Script {
        let scene = self.scene;
        let opened = Script::new()
            .ignore(json!({"type": "input_audio_buffer.append"}))
            .expect_open(json!({"upgrade": "websocket"}));
        if scene == Scene::BadModel {
            let error = json!({"type": "invalid_request_error", "code": "model_not_found",
                "message": "The model does not exist.", "param": null, "event_id": null});
            return opened
                .send([json!({"type": "error", "error": error})])
                .close(4004, "");
        }
        let session = json!({"type": "realtime", "object": "realtime.session", "id": "sess_1",
            "model": "gpt-realtime"});
        let ready = opened
            .send([json!({"type": "session.created", "session": session})])
            .expect(json!({"type": "session.update"}))
            .send([json!({"type": "session.updated", "session": session})]);
        let ended = match scene {
            Scene::Turn | Scene::BadModel | Scene::Remembers | Scene::Resumes => {
                self.answers(Self::asks(ready), 1, "item_q1")
            }
            Scene::Pressed => {
                let asked = Self::pressed(ready, 1, Value::Null).send(Self::begins(1));
                let cut = self
                    .speaks(asked, 1, "item_q1")
                    .expect(json!({"type": "response.cancel", "response_id": "resp_1"}))
                    .send([self.says(1)])
                    .send(self.said(1, "client_cancelled", "item_q1"));
                let again = Self::pressed(Self::truncates(cut, 1), 2, json!("item_a1"));
                self.answers(again.send(Self::begins(2)), 2, "item_q2")
            }
            Scene::PressedOver => {
                let asked = Self::pressed(ready, 1, Value::Null).send(Self::begins(1));
                let over = self
                    .speaks(asked, 1, "item_q1")
                    .hear(true)
                    .send([self.says(1)])
                    .audio(Audio::speech(3).burst());
                let error = json!({"type": "invalid_request_error",
                    "code": "conversation_already_has_active_response", "param": null,
                    "message": "Conversation already has an active response in progress: resp_1.",
                    "event_id": null});
                // It takes the turn, and writes it down before it refuses to answer.
                let refused = Self::pressed(over, 2, json!("item_a1"))
                    .send([self.says(1)])
                    .audio(Audio::speech(3).burst())
                    .busy(Duration::from_millis(400))
                    .send([Self::piece("item_q2"), Self::transcribed("item_q2")])
                    .send([json!({"type": "error", "error": error})])
                    .send([self.says(1)])
                    .audio(Audio::speech(3).burst())
                    .busy(Duration::from_secs(1))
                    .send(self.said(1, "completed", "item_q1"));
                let again =
                    refused
                        .expect(json!({"type": "response.create"}))
                        .send([Self::response(
                            "response.created",
                            2,
                            "in_progress",
                            &json!([]),
                        )]);
                self.answers(again, 2, "item_q2")
            }
            Scene::PressedAtTool => {
                let asked = Self::pressed(ready, 1, Value::Null).send(Self::begins(1));
                let called = Self::calls(asked, &["Paris"]);
                let again = Self::pressed(called, 2, json!("item_call")).send(Self::begins(2));
                let given = self
                    .answers(again, 2, "item_q2")
                    .expect(json!({"type": "conversation.item.create",
                        "item": {"type": "function_call_output", "call_id": "call_1"}}))
                    .expect(json!({"type": "response.create"}))
                    .send(Self::result("item_a2"))
                    .send([Self::response(
                        "response.created",
                        3,
                        "in_progress",
                        &json!([]),
                    )]);
                self.answers(given, 3, "item_r")
            }
            Scene::WrittenOver => {
                let over = self
                    .speaks(Self::asks(ready), 1, "item_q1")
                    // They write, and speak a moment later.
                    .wait(Duration::from_millis(200))
                    .send([self.says(1)])
                    .hear(true)
                    .send([self.says(1)])
                    .audio(Audio::speech(3).burst())
                    .send([Self::started(2)])
                    .send(self.said(1, "cancelled", "item_q1"));
                // What it is told before this answer, it would leave out of every later one.
                let second =
                    Self::heard(over, 2, json!("item_a1")).busy(Duration::from_millis(300));
                let content = json!([{"type": "input_text", "text": QUESTION}]);
                let item = json!({"id": "item_w", "type": "message", "role": "user",
                    "status": "completed", "content": content});
                let told = self
                    .answers(second, 2, "item_q2")
                    .expect(json!({"type": "conversation.item.create",
                        "item": {"type": "message", "role": "user"}}))
                    .expect(json!({"type": "response.create"}))
                    .send(Self::item(item, json!("item_a2")))
                    .send([Self::response(
                        "response.created",
                        3,
                        "in_progress",
                        &json!([]),
                    )]);
                self.answers(told, 3, "item_w")
            }
            Scene::Interruption => {
                let cut = self.interrupted(self.speaks(Self::asks(ready), 1, "item_q1"), 1);
                self.answers(Self::heard(cut, 2, json!("item_a1")), 2, "item_q2")
            }
            Scene::TwoInterruptions => {
                let cut = self.interrupted(self.speaks(Self::asks(ready), 1, "item_q1"), 1);
                let again = self.speaks(Self::heard(cut, 2, json!("item_a1")), 2, "item_q2");
                let cut = self.interrupted(again, 2);
                self.answers(Self::heard(cut, 3, json!("item_a2")), 3, "item_q3")
            }
            Scene::Written => {
                let content = json!([{"type": "input_text", "text": QUESTION}]);
                let item = json!({"id": "item_w", "type": "message", "role": "user",
                    "status": "completed", "content": content});
                let cut = self
                    .speaks(Self::asks(ready), 1, "item_q1")
                    .expect(json!({"type": "response.cancel", "response_id": "resp_1"}))
                    .send(self.said(1, "client_cancelled", "item_q1"));
                let taken = Self::truncates(cut, 1)
                    .expect(json!({"type": "conversation.item.create",
                        "item": {"type": "message", "role": "user"}}))
                    .expect(json!({"type": "response.create"}))
                    .send(Self::item(item, json!("item_a1")))
                    .send([Self::response(
                        "response.created",
                        2,
                        "in_progress",
                        &json!([]),
                    )]);
                self.answers(taken, 2, "item_w")
            }
            Scene::Meantime
            | Scene::Overlap
            | Scene::LongSpeech
            | Scene::UhHuhTool
            | Scene::BystanderTool => {
                let called = Self::calls(Self::asks(ready), &["Paris"])
                    .hear(true)
                    .send([Self::started(2)]);
                // What is asked of it now, it says over the person.
                let called = called.busy(Duration::from_secs(1));
                // It still answers when the result is there, and would refuse to go on. The
                // newer models have not begun to speak by then.
                let asked = Self::heard(called, 2, json!("item_call"));
                let time = Duration::from_secs(2);
                let busy = match self.phases {
                    true => self.speaks(asked.busy(time), 2, "item_q2"),
                    false => {
                        let spoken = self.speaks(asked, 2, "item_q2").busy(time);
                        spoken.audio(Audio::speech(3).burst())
                    }
                };
                let busy = busy.send(self.said(2, "completed", "item_q2"));
                let answered = busy
                    .expect(json!({"type": "conversation.item.create",
                        "item": {"type": "function_call_output", "call_id": "call_1"}}))
                    .expect(json!({"type": "response.create"}))
                    .send(Self::result("item_a2"))
                    .send([Self::response(
                        "response.created",
                        3,
                        "in_progress",
                        &json!([]),
                    )]);
                self.answers(answered, 3, "item_r")
            }
            Scene::TwoTools => {
                let called = Self::calls(Self::asks(ready), &["Paris", "London"]);
                let result = |call: &str| {
                    json!({"type": "conversation.item.create",
                        "item": {"type": "function_call_output", "call_id": call}})
                };
                // Each result comes as it is given, and one reply is asked for to both.
                let answered = called
                    .expect(result("call_2"))
                    .send(Self::result_of("call_2", "item_r2", "item_call_2"))
                    .expect(result("call_1"))
                    .expect(json!({"type": "response.create"}))
                    .send(Self::result("item_r2"))
                    .send([Self::response(
                        "response.created",
                        2,
                        "in_progress",
                        &json!([]),
                    )]);
                self.answers(answered, 2, "item_r")
            }
            Scene::Noted => {
                let content = json!([{"type": "input_text", "text": "My lucky number."}]);
                let item = json!({"id": "item_n", "type": "message", "role": "user",
                    "status": "completed", "content": content});
                let noted = self
                    .speaks(Self::asks(ready), 1, "item_q1")
                    .expect(json!({"type": "conversation.item.create",
                        "item": {"type": "message", "role": "user"}}))
                    .send(Self::item(item, json!("item_a1")))
                    .send([self.says(1)]);
                let cut = self.interrupted(noted, 1);
                self.answers(Self::heard(cut, 2, json!("item_n")), 2, "item_q2")
            }
            Scene::Tool | Scene::Talking => {
                let called = Self::calls(Self::asks(ready), &["Paris"]);
                let answered = called
                    .expect(json!({"type": "conversation.item.create",
                        "item": {"type": "function_call_output", "call_id": "call_1"}}))
                    .expect(json!({"type": "response.create"}))
                    .send(Self::result("item_call"))
                    .send([Self::response(
                        "response.created",
                        2,
                        "in_progress",
                        &json!([]),
                    )]);
                self.answers(answered, 2, "item_r")
            }
            Scene::Refusals => {
                let refused = |script: Script, item: Value, code: &str, param: Value, id: Value| {
                    let error = json!({"type": "invalid_request_error", "code": code,
                        "message": "Tool call ID 'call_nobody' not found in conversation.",
                        "param": param, "event_id": id});
                    script
                        .expect(json!({"type": "conversation.item.create", "item": item}))
                        .send([json!({"type": "error", "error": error})])
                };
                let script = refused(
                    ready,
                    json!({"type": "message"}),
                    "invalid_value",
                    json!("item.content[0].type"),
                    json!("rt-1"),
                );
                let script = refused(
                    script,
                    json!({"type": "function_call_output"}),
                    "invalid_tool_call_id",
                    Value::Null,
                    Value::Null,
                );
                self.answers(Self::asks(script), 1, "item_q1")
            }
            Scene::Hangup => self.speaks(Self::asks(ready), 1, "item_q1"),
            Scene::CancelTool => {
                let called = Self::calls(Self::asks(ready), &["Paris"])
                    .hear(true)
                    .send([Self::started(2)]);
                let asked = Self::heard(called, 2, json!("item_call"));
                let answered = self
                    .answers(asked, 2, "item_q2")
                    .expect(json!({"type": "conversation.item.create",
                        "item": {"type": "function_call_output", "call_id": "call_1"}}))
                    .expect(json!({"type": "response.create"}))
                    .send(Self::result("item_a2"))
                    .send([Self::response(
                        "response.created",
                        3,
                        "in_progress",
                        &json!([]),
                    )]);
                self.answers(answered, 3, "item_r")
            }
            Scene::UhHuhReply | Scene::BystanderReply => {
                let cancelled = self
                    .speaks(Self::asks(ready), 1, "item_q1")
                    .hear(true)
                    .send([self.says(1)])
                    .audio(Audio::speech(3).burst())
                    .send([Self::started(2)])
                    .send(self.said(1, "cancelled", "item_q1"));
                self.answers(Self::heard(cancelled, 2, json!("item_a1")), 2, "item_q2")
            }
            Scene::UhHuhReplyMarked
            | Scene::UhHuhToolMarked
            | Scene::BystanderReplyMarked
            | Scene::BystanderToolMarked
            | Scene::TvReply
            | Scene::TvTool => self.answers(Self::asks(ready), 1, "item_q1"),
        };
        ended.expect_close(json!({}))
    }

    /// The person speaks over the reply of `turn`, which is cancelled, and is truncated to
    /// what they heard.
    fn interrupted(&self, script: Script, turn: u32) -> Script {
        let before = format!("item_q{turn}");
        let cancelled = script
            .hear(true)
            .send([self.says(turn)])
            .audio(Audio::speech(3).burst())
            .send([Self::started(turn + 1)])
            .send(self.said(turn, "cancelled", &before));
        Self::truncates(cancelled, turn)
    }

    fn truncates(script: Script, turn: u32) -> Script {
        let item = format!("item_a{turn}");
        script
            .expect(json!({"type": "conversation.item.truncate", "item_id": item}))
            .send([
                json!({"type": "conversation.item.truncated", "item_id": item,
                "content_index": 0, "audio_end_ms": 600}),
            ])
    }

    /// The result of `call_1` in the conversation, behind the item `before`.
    fn result(before: &str) -> [Value; 2] {
        Self::result_of("call_1", "item_r", before)
    }

    fn result_of(call: &str, id: &str, before: &str) -> [Value; 2] {
        let item = json!({"id": id, "type": "function_call_output", "call_id": call,
            "output": "{}"});
        Self::item(item, json!(before))
    }

    fn started(turn: u32) -> Value {
        json!({"type": "input_audio_buffer.speech_started", "audio_start_ms": 200,
            "item_id": format!("item_q{turn}")})
    }

    /// The person asks the first question, and a response to it begins.
    fn asks(script: Script) -> Script {
        Self::heard(script.hear(true).send([Self::started(1)]), 1, Value::Null)
    }

    /// The application ends the person's turn, `before` being the last item, and asks for a
    /// response.
    fn pressed(script: Script, turn: u32, before: Value) -> Script {
        let item = format!("item_q{turn}");
        script
            .expect(json!({"type": "input_audio_buffer.commit"}))
            .expect(json!({"type": "response.create"}))
            .send([
                json!({"type": "input_audio_buffer.committed", "item_id": item,
                "previous_item_id": before}),
            ])
            .send(Self::item(
                json!({"id": item, "type": "message", "role": "user", "status": "completed",
                    "content": [{"type": "input_audio", "transcript": null}]}),
                before,
            ))
    }

    /// A response to the question of `turn` begins.
    fn begins(turn: u32) -> [Value; 2] {
        [
            Self::response("response.created", turn, "in_progress", &json!([])),
            Self::piece(&format!("item_q{turn}")),
        ]
    }

    /// The person stops, `before` being the last item, and a response begins.
    fn heard(script: Script, turn: u32, before: Value) -> Script {
        let item = format!("item_q{turn}");
        script
            .hear(false)
            .send([
                json!({"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 2_000,
                    "item_id": item}),
                json!({"type": "input_audio_buffer.committed", "item_id": item,
                    "previous_item_id": before}),
            ])
            .send(Self::item(
                json!({"id": item, "type": "message", "role": "user", "status": "completed",
                    "content": [{"type": "input_audio", "transcript": null}]}),
                before,
            ))
            .send([
                Self::response("response.created", turn, "in_progress", &json!([])),
                Self::piece(&item),
            ])
    }

    /// A piece of what the person said.
    fn piece(question: &str) -> Value {
        json!({"type": "conversation.item.input_audio_transcription.delta",
            "item_id": question, "content_index": 0, "delta": QUESTION})
    }

    /// The whole of what the person said, which comes while the answer does.
    fn transcribed(question: &str) -> Value {
        json!({"type": "conversation.item.input_audio_transcription.completed",
            "item_id": question, "content_index": 0, "transcript": QUESTION,
            "usage": {"type": "tokens", "total_tokens": 1}})
    }

    /// An item the conversation takes whole.
    fn item(item: Value, before: Value) -> [Value; 2] {
        ["conversation.item.added", "conversation.item.done"]
            .map(|kind| json!({"type": kind, "previous_item_id": before, "item": item}))
    }

    fn response(kind: &str, turn: u32, status: &str, output: &Value) -> Value {
        let cancelled = |why: &str| ("cancelled", json!({"type": "cancelled", "reason": why}));
        let (status, details) = match status {
            "cancelled" => cancelled("turn_detected"),
            "client_cancelled" => cancelled("client_cancelled"),
            status => (status, Value::Null),
        };
        json!({"type": kind, "response": {"object": "realtime.response",
            "id": format!("resp_{turn}"), "conversation_id": "conv_1", "status": status,
            "status_details": details, "output": output, "usage": null,
            "audio": {"output": {"format": {"type": "audio/pcm", "rate": 24_000}}}}})
    }

    /// The assistant's message of `turn`.
    fn message(&self, turn: u32, status: &str, content: Value) -> Value {
        let mut item = json!({"id": format!("item_a{turn}"), "type": "message",
            "role": "assistant", "status": status, "content": content});
        if let (true, Some(fields)) = (self.phases, item.as_object_mut()) {
            fields.insert("phase".into(), json!("final_answer"));
        }
        item
    }

    fn says(&self, turn: u32) -> Value {
        let tool = matches!(
            self.scene,
            Scene::Meantime
                | Scene::Overlap
                | Scene::PressedAtTool
                | Scene::LongSpeech
                | Scene::CancelTool
                | Scene::UhHuhTool
                | Scene::BystanderTool
        );
        let words = match (self.scene, turn) {
            (_, 3) if tool => WEATHER,
            (Scene::WrittenOver, 2) => PARIS,
            (Scene::Talking, 2) => WEATHER,
            _ => ANSWER,
        };
        Self::utters(turn, words)
    }

    fn utters(turn: u32, words: &str) -> Value {
        json!({"type": "response.output_audio_transcript.delta",
            "response_id": format!("resp_{turn}"), "item_id": format!("item_a{turn}"),
            "output_index": 0, "content_index": 0, "delta": words})
    }

    /// The assistant begins to say its answer to the item `before`.
    fn speaks(&self, script: Script, turn: u32, before: &str) -> Script {
        let (response, id) = (format!("resp_{turn}"), format!("item_a{turn}"));
        let item = self.message(turn, "in_progress", json!([]));
        let talks = self.scene == Scene::Talking && turn == 2;
        // A question it refused to answer was written down then.
        let has_q = before.starts_with("item_q") && (self.scene, turn) != (Scene::PressedOver, 2);
        script
            .send((self.phases && has_q).then(|| Self::piece(before)))
            .send((self.phases && has_q).then(|| Self::transcribed(before)))
            .send([
                json!({"type": "response.output_item.added", "response_id": response,
                    "output_index": 0, "item": item}),
                json!({"type": "conversation.item.added", "item": item,
                    "previous_item_id": before}),
                json!({"type": "response.content_part.added", "response_id": response,
                    "item_id": id, "output_index": 0, "content_index": 0,
                    "part": {"type": "audio", "transcript": ""}}),
            ])
            // It is heard before it comes to what was asked.
            .send(talks.then(|| Self::utters(turn, "For that,")))
            .audio(Audio::speech(u32::from(talks)).burst())
            .send([self.says(turn)])
            .send((!self.phases && has_q).then(|| Self::transcribed(before)))
            .audio(Audio::speech(12).burst())
    }

    /// The end of what [`Self::speaks`] began.
    fn said(&self, turn: u32, status: &str, before: &str) -> [Value; 6] {
        let (response, id) = (format!("resp_{turn}"), format!("item_a{turn}"));
        let item = match status {
            "cancelled" | "client_cancelled" => "incomplete",
            status => status,
        };
        let part = json!([{"type": "output_audio", "transcript": ANSWER}]);
        // Only a later answer names what it follows.
        let before = (turn > 1).then_some(before);
        let item = self.message(turn, item, part);
        let at = |mut event: Value| {
            if let Some(fields) = event.as_object_mut() {
                fields.insert("response_id".into(), json!(response));
                fields.insert("output_index".into(), json!(0));
            }
            event
        };
        [
            at(json!({"type": "response.output_audio.done", "item_id": id, "content_index": 0})),
            at(
                json!({"type": "response.output_audio_transcript.done", "item_id": id,
                "content_index": 0, "transcript": ANSWER}),
            ),
            at(
                json!({"type": "response.content_part.done", "item_id": id, "content_index": 0,
                "part": {"type": "audio", "transcript": ANSWER}}),
            ),
            json!({"type": "conversation.item.done", "previous_item_id": before, "item": item}),
            at(json!({"type": "response.output_item.done", "item": item})),
            Self::response("response.done", turn, status, &json!([item])),
        ]
    }

    fn answers(&self, script: Script, turn: u32, before: &str) -> Script {
        let limits = json!([{"name": "tokens", "limit": 1, "remaining": 1, "reset_seconds": 0}]);
        self.speaks(script, turn, before)
            .send(self.said(turn, "completed", before))
            .send([json!({"type": "rate_limits.updated", "rate_limits": limits})])
    }

    /// The model calls `get_weather` for each of `cities`, as `call_1` and on.
    fn calls(script: Script, cities: &[&str]) -> Script {
        let limits = json!([{"name": "tokens", "limit": 1, "remaining": 1, "reset_seconds": 0}]);
        let (mut script, mut output) = (script, Vec::new());
        for (index, city) in cities.iter().enumerate() {
            let (id, call) = (Self::call_item(index), format!("call_{}", index + 1));
            let arguments = json!({"city": city}).to_string();
            let item = |status: &str, arguments: &str| {
                json!({"id": id, "type": "function_call", "status": status, "call_id": call,
                    "name": "get_weather", "arguments": arguments})
            };
            let (open, done) = (item("in_progress", ""), item("completed", &arguments));
            let before = match index {
                0 => "item_q1".to_owned(),
                index => Self::call_item(index - 1),
            };
            let at = |mut event: Value| {
                if let Some(fields) = event.as_object_mut() {
                    fields.insert("response_id".into(), json!("resp_1"));
                    fields.insert("output_index".into(), json!(index));
                }
                event
            };
            script = script.send([
                at(json!({"type": "response.output_item.added", "item": open})),
                json!({"type": "conversation.item.added", "previous_item_id": before,
                    "item": open}),
                at(
                    json!({"type": "response.function_call_arguments.delta", "item_id": id,
                    "call_id": call, "delta": arguments}),
                ),
                at(
                    json!({"type": "response.function_call_arguments.done", "item_id": id,
                    "call_id": call, "name": "get_weather", "arguments": arguments}),
                ),
                json!({"type": "conversation.item.done", "previous_item_id": null, "item": done}),
                at(json!({"type": "response.output_item.done", "item": done})),
            ]);
            output.push(done);
        }
        script.send([
            Self::response("response.done", 1, "completed", &json!(output)),
            json!({"type": "rate_limits.updated", "rate_limits": limits}),
            Self::transcribed("item_q1"),
        ])
    }

    fn call_item(index: usize) -> String {
        match index {
            0 => "item_call".to_owned(),
            index => format!("item_call_{}", index + 1),
        }
    }
}

/// GPT Live streams sound without a break, silence included, and says no more of a
/// turn than its transcripts do.
fn gpt_live(scene: Scene) -> Script {
    let started = Script::new()
        .ignore(json!({"type": "session.input_audio.append"}))
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"type": "session.start"}));
    if scene == Scene::BadModel {
        let error = json!({"type": "invalid_request_error", "code": "invalid_model",
            "message": "The model is not supported."});
        return started
            .send([json!({"type": "error", "error": error})])
            .expect_close(json!({}));
    }
    let session = json!({"id": "live_1", "model": "gpt-live-1.1", "status": "active"});
    let said = |kind: &str, start: u64, words: &str| {
        json!({"type": format!("session.{kind}_transcript.delta"), "delta": words,
            "start_ms": start, "end_ms": start + 200})
    };
    let quiet = || Audio::silence(3);
    let asks = |script: Script, start: u64| {
        script
            .hear(true)
            .audio(quiet())
            .send([said("input", start, " What is the capital")])
            .hear(false)
            .audio(quiet())
            .send([said("input", start + 1_800, " of France?")])
            .audio(quiet())
    };
    // Told every fifteen seconds, whatever happens.
    let usage = json!({"type": "session.usage.updated", "usage": {"seconds": 15},
        "context_window": {"usage_ratio": 0.01}});
    let answers = |script: Script, start: u64| {
        script
            .send([said("output", start, ANSWER)])
            .audio(Audio::speech(12))
    };
    let ready = started
        .send([json!({"type": "session.started", "session": session})])
        .audio(quiet());
    // The person speaks over it. It is not told of a cut, and speaks on.
    let interrupted = |script: Script, start: u64| {
        script
            .hear(true)
            .audio(Audio::speech(3))
            .send([
                said("output", start, " And more."),
                said("input", start + 400, " What is the capital"),
            ])
            .hear(false)
            .audio(quiet())
            .send([said("input", start + 2_200, " of France?")])
            .audio(quiet())
    };
    let ended = match scene {
        Scene::Turn
        | Scene::BadModel
        | Scene::Hangup
        | Scene::Remembers
        | Scene::Resumes
        | Scene::Pressed
        | Scene::PressedOver
        | Scene::PressedAtTool => answers(asks(ready, 1_600), 4_200),
        Scene::Talking => {
            // It talks on, and takes the result into what it says.
            let append = json!({"type": "session.commentary.append", "delegation_id": "item_1"});
            asks(ready, 1_600)
                .send([
                    json!({"type": "session.delegation.created", "offset_ms": 3_600,
                    "delegation": {"id": "item_1", "type": "delegation", "target": "client"}}),
                    said("output", 3_800, " Sure. The sea is vast."),
                ])
                .audio(Audio::speech(600).until(append.clone()))
                .expect(append)
                .audio(Audio::speech(2))
                .send([
                    said("output", 10_400, " For that,"),
                    json!({"type": "session.commentary.appended", "client_event_id": "c-1",
                    "start_ms": 10_000, "end_ms": 10_200}),
                    said("output", 10_400, WEATHER),
                ])
                .audio(Audio::speech(6))
        }
        // It takes no text.
        Scene::Interruption | Scene::TwoInterruptions | Scene::Written | Scene::WrittenOver => {
            let second = answers(
                interrupted(answers(asks(ready, 1_600), 4_200), 5_600),
                8_400,
            );
            match scene {
                Scene::TwoInterruptions => answers(interrupted(second, 9_800), 12_600),
                _ => second,
            }
        }
        Scene::Meantime | Scene::Overlap => {
            let created = json!({"type": "session.delegation.created", "offset_ms": 3_600,
                "delegation": {"id": "item_1", "type": "delegation", "target": "client"}});
            let called = asks(ready, 1_600)
                .send([created, said("output", 3_800, " Let me check.")])
                .audio(Audio::speech(3));
            let paris = called
                .hear(true)
                // It may still be at its last words when they begin.
                .send((scene == Scene::Meantime).then(|| said("output", 5_200, " One moment.")))
                .audio(Audio::silence(9))
                .send([said("input", 5_400, " What is the capital")])
                .hear(false)
                .audio(quiet())
                .send([said("output", 7_800, ANSWER)])
                .audio(Audio::speech(3))
                .audio(Audio::silence(600).until(json!({"type": "session.commentary.append"})))
                .expect(json!({"type": "session.commentary.append", "delegation_id": "item_1"}))
                .audio(Audio::speech(3));
            paris
                .send([
                    // It transcribes behind what it has understood.
                    said("input", 7_200, " of France?"),
                    said("output", 9_000, " For that,"),
                    json!({"type": "session.commentary.appended", "client_event_id": "c-1",
                        "start_ms": 9_000, "end_ms": 9_200}),
                    said("output", 9_000, WEATHER),
                ])
                .audio(Audio::speech(6))
        }
        Scene::Noted => {
            let noted = answers(asks(ready, 1_600), 4_200)
                .audio(Audio::speech(60).until(json!({"type": "session.thinking.append"})))
                .expect(json!({"type": "session.thinking.append"}))
                .audio(Audio::speech(3))
                .send([
                    json!({"type": "session.thinking.appended", "client_event_id": "c-1",
                    "start_ms": 5_600, "end_ms": 5_800}),
                    said("output", 5_800, " There is more."),
                ]);
            answers(interrupted(noted, 6_800), 9_600)
        }
        Scene::Tool | Scene::TwoTools => {
            let called = asks(ready, 1_600)
                .send([
                    json!({"type": "session.delegation.created", "offset_ms": 3_600,
                    "delegation": {"id": "item_1", "type": "delegation", "target": "client"}}),
                    said("output", 3_800, " Let me check."),
                ])
                .audio(quiet().until(json!({"type": "session.commentary.append"})))
                .expect(json!({"type": "session.commentary.append", "delegation_id": "item_1"}))
                .audio(quiet())
                .send([said("output", 10_400, " It is")])
                .send([
                    json!({"type": "session.commentary.appended", "client_event_id": "c-1",
                    "start_ms": 10_000, "end_ms": 10_200}),
                ]);
            answers(called.send([usage]), 10_800)
        }
        Scene::Refusals => {
            let refused = [
                ("decision.item.delete", Value::Null, "item_id"),
                ("response.item.create", json!("invalid_value"), "item"),
                ("session.commentary.append", Value::Null, "delegation_id"),
            ];
            let script = (1..)
                .zip(refused)
                .fold(ready, |script, (at, (kind, code, param))| {
                    let error = json!({"type": "invalid_request_error", "code": code,
                        "message": "Unknown.", "param": param,
                        "client_event_id": format!("c-{at}")});
                    script
                        .expect(json!({"type": kind}))
                        .send([json!({"type": "error", "error": error})])
                        .audio(quiet())
                });
            let asked = script.hear(true).audio(quiet()).send([usage]);
            let asked = asked
                .send([said("input", 14_000, " What is the capital")])
                .hear(false)
                .audio(quiet())
                .send([said("input", 15_800, " of France?")])
                .audio(quiet());
            answers(asked, 16_600)
        }
        Scene::LongSpeech => {
            let created = json!({"type": "session.delegation.created", "offset_ms": 3_600,
                "delegation": {"id": "item_1", "type": "delegation", "target": "client"}});
            asks(ready, 1_600)
                .send([created, said("output", 3_800, " Let me check.")])
                .audio(Audio::speech(3))
                .hear(true)
                .audio(Audio::silence(10))
                .send([said("input", 8_000, " I have been trying to plan")])
                .audio(Audio::silence(45))
                .send([said("input", 13_000, " out the rest of my week"), usage])
                .audio(quiet())
                .hear(false)
                .audio(quiet())
                .send([
                    said("input", 46_000, " what is seven plus five?"),
                    said("output", 47_000, ANSWER),
                ])
                .audio(Audio::speech(3))
                .audio(Audio::silence(600).until(json!({"type": "session.commentary.append"})))
                .expect(json!({"type": "session.commentary.append", "delegation_id": "item_1"}))
                .audio(Audio::speech(3))
                .send([
                    json!({"type": "session.commentary.appended", "client_event_id": "c-1",
                        "start_ms": 49_000, "end_ms": 49_200}),
                    said("output", 49_400, WEATHER),
                ])
                .audio(Audio::speech(6))
        }
        Scene::CancelTool => {
            let created = json!({"type": "session.delegation.created", "offset_ms": 3_600,
                "delegation": {"id": "item_1", "type": "delegation", "target": "client"}});
            asks(ready, 1_600)
                .send([created, said("output", 3_800, " Let me check.")])
                .audio(Audio::speech(3))
                .hear(true)
                .audio(Audio::silence(9))
                .send([said("input", 5_400, " Never mind the weather, what is")])
                .hear(false)
                .audio(quiet())
                .send([
                    said("input", 7_200, " seven plus five?"),
                    said("output", 7_800, ANSWER),
                ])
                .audio(Audio::speech(3))
                .audio(Audio::silence(600).until(json!({"type": "session.commentary.append"})))
                .expect(json!({"type": "session.commentary.append", "delegation_id": "item_1"}))
                .audio(quiet())
                .send([
                    json!({"type": "session.commentary.appended", "client_event_id": "c-1",
                        "start_ms": 11_000, "end_ms": 11_200}),
                    usage,
                ])
        }
        Scene::UhHuhReply | Scene::UhHuhReplyMarked => answers(asks(ready, 1_600), 4_200)
            .hear(true)
            .send([said("output", 5_600, " And more.")])
            .audio(Audio::speech(12))
            .hear(false)
            .send([said("output", 7_200, " By the sea.")])
            .audio(Audio::speech(12)),
        Scene::UhHuhTool | Scene::UhHuhToolMarked => {
            let created = json!({"type": "session.delegation.created", "offset_ms": 3_600,
                "delegation": {"id": "item_1", "type": "delegation", "target": "client"}});
            asks(ready, 1_600)
                .send([created, said("output", 3_800, " Let me check.")])
                .audio(Audio::speech(3))
                .hear(true)
                .send([said("output", 5_600, " Paris")])
                .audio(Audio::silence(6))
                .send([said("output", 6_200, ".")])
                .audio(quiet())
                .hear(false)
                .audio(Audio::silence(600).until(json!({"type": "session.commentary.append"})))
                .expect(json!({"type": "session.commentary.append", "delegation_id": "item_1"}))
                .audio(quiet())
                .send([
                    json!({"type": "session.commentary.appended", "client_event_id": "c-1",
                        "start_ms": 12_000, "end_ms": 12_200}),
                    said("output", 12_400, WEATHER),
                ])
                .audio(Audio::speech(6))
        }
        Scene::BystanderReply | Scene::BystanderReplyMarked => answers(
            interrupted(answers(asks(ready, 1_600), 4_200), 5_600),
            8_400,
        )
        .send([usage]),
        Scene::BystanderToolMarked => {
            let created = json!({"type": "session.delegation.created", "offset_ms": 3_600,
                "delegation": {"id": "item_1", "type": "delegation", "target": "client"}});
            asks(ready, 1_600)
                .send([created, said("output", 3_800, " Let me check.")])
                .audio(Audio::speech(3))
                .hear(true)
                .audio(quiet())
                .send([
                    said("output", 5_600, " now."),
                    said("input", 6_000, " Hey, I left"),
                ])
                .audio(Audio::silence(14))
                .send([said("input", 7_500, " the groceries")])
                .audio(quiet())
                .hear(false)
                .audio(quiet())
                .send([
                    said("input", 10_000, " on the kitchen counter."),
                    said("output", 10_600, " Got it."),
                    usage,
                ])
                .audio(Audio::speech(3))
                .audio(Audio::silence(600).until(json!({"type": "session.commentary.append"})))
                .expect(json!({"type": "session.commentary.append", "delegation_id": "item_1"}))
                .audio(Audio::speech(3))
                .send([
                    json!({"type": "session.commentary.appended", "client_event_id": "c-1",
                        "start_ms": 15_000, "end_ms": 15_200}),
                    said("output", 15_400, WEATHER),
                ])
                .audio(Audio::speech(6))
        }
        Scene::BystanderTool => {
            let created = json!({"type": "session.delegation.created", "offset_ms": 3_600,
                "delegation": {"id": "item_1", "type": "delegation", "target": "client"}});
            let append = json!({"type": "session.commentary.append", "delegation_id": "item_1"});
            asks(ready, 1_600)
                .send([created, said("output", 3_800, " Let me check.")])
                .audio(Audio::speech(3))
                .hear(true)
                .audio(quiet())
                .send([
                    said("output", 5_600, " now."),
                    said("input", 6_000, " Hey, I left"),
                ])
                .audio(Audio::silence(600).until(append.clone()))
                .expect(append)
                .audio(quiet())
                .send([
                    said("input", 7_200, " the groceries"),
                    json!({"type": "session.commentary.appended", "client_event_id": "c-1",
                        "start_ms": 7_500, "end_ms": 7_700}),
                ])
                .hear(false)
                .audio(quiet())
                .send([
                    said("input", 9_000, " on the kitchen counter."),
                    said("output", 9_600, WEATHER),
                ])
                .audio(Audio::speech(6))
        }
        Scene::TvReply => ready
            .wait(Duration::from_secs(2))
            .audio(quiet())
            .send([said("input", 1_600, " Please tell me a long story")])
            .wait(Duration::from_secs(3))
            .audio(quiet())
            .send([
                said("input", 4_400, " about the sea."),
                said("output", 4_800, " Long ago on a coast by the sea."),
            ])
            .audio(Audio::speech(12))
            .send([usage]),
        Scene::TvTool => {
            let created = json!({"type": "session.delegation.created", "offset_ms": 3_600,
                "delegation": {"id": "item_1", "type": "delegation", "target": "client"}});
            let append = json!({"type": "session.commentary.append", "delegation_id": "item_1"});
            ready
                .wait(Duration::from_secs(2))
                .audio(quiet())
                .send([said("input", 1_600, " What is the weather in")])
                .wait(Duration::from_secs(3))
                .audio(quiet())
                .send([
                    said("input", 4_400, " Paris right now?"),
                    created,
                    said("output", 4_800, " Let me check."),
                ])
                .audio(Audio::silence(600).until(append.clone()))
                .expect(append)
                .audio(quiet())
                .send([
                    said("input", 7_800, " Meanwhile"),
                    json!({"type": "session.commentary.appended", "client_event_id": "c-1",
                        "start_ms": 8_000, "end_ms": 8_200}),
                    said("output", 8_400, WEATHER),
                ])
                .audio(Audio::speech(6))
        }
    };
    let closed = json!({"type": "session.closed", "reason": "close_requested",
        "session": session, "usage": {"seconds": 17}});
    ended
        .audio(Audio::silence(600).until(json!({"type": "session.close"})))
        .expect(json!({"type": "session.close"}))
        .audio(Audio::silence(1).burst())
        .send([closed])
        .close(1000, "")
}

/// Gemini Live, where `newer` models are 3.8 and later.
fn gemini(scene: Scene, newer: bool) -> Script {
    let opened = Script::new()
        .ignore(json!({"realtimeInput": {"audio": {}}}))
        .expect_open(json!({"upgrade": "websocket"}))
        .expect(json!({"setup": {}}));
    if scene == Scene::BadModel {
        return opened.close(1008, "the model is not found");
    }
    let only_newer = |events: Vec<Value>| if newer { events } else { Vec::new() };
    let content = |content: Value| json!({"serverContent": content});
    let activity = |kind: &str| json!({"voiceActivity": {"type": kind, "audioOffset": "0.640s"}});
    let heard = || content(json!({"inputTranscription": {"text": QUESTION}}));
    let thinks = || {
        let thought = json!([{"text": "I should answer.", "thought": true}]);
        content(json!({"modelTurn": {"parts": thought}}))
    };
    let stops = |script: Script| {
        let script = script
            .hear(false)
            .send(only_newer(vec![json!({})]))
            .send([heard()]);
        script.send(match newer {
            true => vec![activity("ACTIVITY_END"), content(json!({})), json!({})],
            false => vec![thinks()],
        })
    };
    // The older models transcribe as the person speaks, but a short first question.
    let asks = |script: Script, early: bool| {
        let script = script
            .hear(true)
            .send(only_newer(vec![activity("ACTIVITY_START")]));
        stops(match early && !newer {
            true => script.send([heard()]),
            false => script,
        })
    };
    let complete = |done: bool| {
        let mut events = Vec::new();
        if done {
            events.push(content(json!({"generationComplete": true})));
        }
        let mut turn = content(json!({"turnComplete": true}));
        if let Some(fields) = turn.as_object_mut() {
            fields.insert("usageMetadata".into(), json!({"totalTokenCount": 1}));
        }
        events.push(turn);
        events
    };
    let speaks = |script: Script| {
        script
            .send([content(json!({"outputTranscription": {"text": ANSWER}}))])
            .audio(Audio::speech(12).burst())
            .send(only_newer(vec![json!({})]))
    };
    let answers = |script: Script| speaks(script).send(complete(true));
    // The person speaks over it, and it stops.
    let interrupted = |script: Script| {
        script
            .hear(true)
            .audio(Audio::speech(3).burst())
            .send(only_newer(vec![json!({})]))
            .send([content(
                json!({"outputTranscription": {"text": " And more."}}),
            )])
            .send(only_newer(vec![activity("ACTIVITY_START")]))
            .send([content(json!({"interrupted": true}))])
            .send(only_newer(vec![json!({})]))
            .send(complete(false))
            .send((!newer).then(heard))
    };
    // The application says when the person begins and stops.
    let pressed = |script: Script| {
        script
            .expect(json!({"realtimeInput": {"activityStart": {}}}))
            .send(only_newer(vec![activity("ACTIVITY_START")]))
            .send((!newer).then(heard))
    };
    let ended = |script: Script| {
        script
            .expect(json!({"realtimeInput": {"activityEnd": {}}}))
            .send(only_newer(vec![json!({})]))
            .send([heard()])
            .send(only_newer(vec![
                activity("ACTIVITY_END"),
                content(json!({})),
            ]))
            .send((!newer).then(thinks))
    };
    let ready = opened
        .send([json!({"setupComplete": {}})])
        .send(only_newer(vec![
            json!({"sessionResumptionUpdate": {"newHandle": "handle_1", "resumable": true}}),
        ]));
    let played = match scene {
        // It has no command to refuse.
        Scene::Turn
        | Scene::Refusals
        | Scene::BadModel
        | Scene::WrittenOver
        | Scene::PressedOver => answers(asks(ready, false)),
        Scene::Pressed => {
            // It writes down nothing of what they say until they are done.
            let over = speaks(ended(pressed(ready)))
                .expect(json!({"realtimeInput": {"activityStart": {}}}))
                .send(only_newer(vec![activity("ACTIVITY_START")]));
            let more = json!({"outputTranscription": {"text": " And more."}});
            let cut = over
                .audio(Audio::speech(3).burst())
                .send(only_newer(vec![json!({})]))
                .send([content(more), content(json!({"interrupted": true}))])
                .send(complete(false));
            answers(ended(cut))
        }
        Scene::PressedAtTool => {
            let call = |id: &str| {
                let call = json!({"id": id, "name": "get_weather", "args": {"city": "Paris"}});
                json!({"toolCall": {"functionCalls": [call]}})
            };
            let result = |id: &str| json!({"toolResponse": {"functionResponses": [{"id": id}]}});
            let told = || content(json!({"outputTranscription": {"text": WEATHER}}));
            let called = ended(pressed(ready)).send([call("call_1")]);
            if newer {
                let again = pressed(called.send(complete(true)));
                let given = answers(ended(again)).expect(result("call_1"));
                answers(given.send([told()]))
            } else {
                let withdrawn = json!({"toolCallCancellation": {"ids": ["call_1"]}});
                let again = pressed(called)
                    .send([withdrawn, content(json!({"interrupted": true}))])
                    .send(complete(false));
                let given = ended(again).send([call("call_2")]).expect(result("call_2"));
                answers(given.send([told()]).audio(Audio::speech(1).burst()))
            }
        }
        // The older models are told of it in their instructions.
        Scene::Remembers if !newer => answers(asks(ready, false)),
        Scene::Resumes => {
            let handle = |handle: &str| json!({"sessionResumptionUpdate": {"newHandle": handle, "resumable": true}});
            let first = match newer {
                true => ready.expect(json!({"clientContent": {"turnComplete": false}})),
                false => ready,
            };
            let resumed = if newer { "handle_1" } else { "handle_2" };
            // The older models cannot resume in the middle of a turn, and say so.
            let asks = |script: Script| match newer {
                true => asks(script, false),
                false => {
                    let speaks = script.hear(true);
                    asks(speaks.send([json!({"sessionResumptionUpdate": {}})]), true)
                }
            };
            let lost = answers(asks(first))
                .send((!newer).then(|| handle(resumed)))
                .expect_close(Value::Null)
                .expect_open(json!({"upgrade": "websocket"}))
                .expect(json!({"setup": {"sessionResumption": {"handle": resumed}}}))
                .send([json!({"setupComplete": {}})])
                .send(only_newer(vec![handle("handle_3")]));
            let country = json!({"outputTranscription": {"text": "You asked about France."}});
            let told = answers(asks(lost).send([content(country)]));
            answers(asks(told).audio(Audio::speech(1).burst()))
        }
        Scene::Remembers => {
            let told = ready.expect(json!({"clientContent": {"turnComplete": false}}));
            answers(asks(told, false).audio(Audio::speech(1).burst()))
        }
        Scene::Interruption | Scene::BystanderReply => {
            answers(stops(interrupted(speaks(asks(ready, true)))))
        }
        Scene::TwoInterruptions => {
            let second = speaks(stops(interrupted(speaks(asks(ready, true)))));
            answers(stops(interrupted(second)))
        }
        Scene::Written => {
            let written = speaks(asks(ready, true)).expect(json!({"realtimeInput": {}}));
            let cut = written
                .audio(Audio::speech(2).burst())
                .send([content(json!({"interrupted": true}))])
                .send(only_newer(vec![json!({})]))
                .send(complete(false))
                .send(match newer {
                    true => vec![json!({}), content(json!({}))],
                    false => vec![thinks()],
                });
            answers(cut)
        }
        Scene::Meantime | Scene::Overlap | Scene::LongSpeech | Scene::BystanderTool => {
            let call = |id: &str| {
                let call = json!({"id": id, "name": "get_weather", "args": {"city": "Paris"}});
                json!({"toolCall": {"functionCalls": [call]}})
            };
            let result = |id: &str| json!({"toolResponse": {"functionResponses": [{"id": id}]}});
            let called = asks(ready, true).send([call("call_1")]);
            if newer {
                // A result that comes before this answer is lost in the question.
                let asked = called.send(complete(true)).hear(true);
                let asked = asked.send([activity("ACTIVITY_START")]);
                let asked = asked.busy(Duration::from_secs(1)).hear(false);
                let stopped = [
                    json!({}),
                    heard(),
                    activity("ACTIVITY_END"),
                    content(json!({})),
                ];
                // It tells that they stopped a second after they did.
                let answered = asked.busy(Duration::from_millis(1_500)).send(stopped);
                let given = answers(answered).expect(result("call_1"));
                given
                    .send([
                        json!({}),
                        content(json!({})),
                        content(json!({"outputTranscription": {"text": WEATHER}})),
                    ])
                    .audio(Audio::speech(12).burst())
                    .send([json!({})])
                    .send(complete(true))
            } else {
                let withdrawn = json!({"toolCallCancellation": {"ids": ["call_1"]}});
                let again = called
                    .hear(true)
                    .send([withdrawn, content(json!({"interrupted": true}))])
                    .send(complete(false))
                    .send([heard()]);
                let told = stops(again).send([call("call_2")]).expect(result("call_2"));
                let words = |words: &str| content(json!({"outputTranscription": {"text": words}}));
                told.send([words("The weather in Paris")])
                    .audio(Audio::speech(3).burst())
                    .send([words(WEATHER), words(ANSWER)])
                    .audio(Audio::speech(9).burst())
                    .send(complete(true))
            }
        }
        Scene::TwoTools => {
            let calls = [("call_1", "Paris"), ("call_2", "London")].map(|(id, city)| {
                let call = json!({"id": id, "name": "get_weather", "args": {"city": city}});
                json!({"toolCall": {"functionCalls": [call]}})
            });
            // It takes the results in the order of its calls, whatever their ids.
            let results = json!([{"id": "call_1"}, {"id": "call_2"}]);
            let called = asks(ready, true)
                .send(calls)
                .send(only_newer(complete(true)))
                .expect(json!({"toolResponse": {"functionResponses": results}}))
                .send(only_newer(vec![json!({}), content(json!({}))]));
            answers(called)
        }
        Scene::Noted => {
            let words = content(json!({"outputTranscription": {"text": " There is more."}}));
            let noted = speaks(asks(ready, true))
                .expect(json!({"clientContent": {"turnComplete": false}}))
                .send([words]);
            answers(stops(interrupted(noted)))
        }
        Scene::Tool | Scene::Talking => {
            let call = json!({"id": "call_1", "name": "get_weather", "args": {"city": "Paris"}});
            let called = asks(ready, true)
                .send([json!({"toolCall": {"functionCalls": [call]}})])
                .send(only_newer(complete(true)))
                .expect(json!({"toolResponse": {"functionResponses": [{"id": "call_1"}]}}))
                .send(only_newer(vec![json!({}), content(json!({}))]));
            let told = json!({"outputTranscription": {"text": WEATHER}});
            let sound = Audio::speech(1).burst();
            match (scene, newer) {
                (Scene::Talking, true) => answers(called.audio(sound).send([content(told)])),
                (Scene::Talking, false) => {
                    let first = json!({"outputTranscription": {"text": " For that,"}});
                    answers(
                        called
                            .send([content(first)])
                            .audio(sound)
                            .send([content(told)]),
                    )
                }
                _ => answers(called),
            }
        }
        Scene::Hangup => speaks(asks(ready, true)),
        Scene::CancelTool => {
            let call = json!({"id": "call_1", "name": "get_weather", "args": {"city": "Paris"}});
            let called = asks(ready, true).send([json!({"toolCall": {"functionCalls": [call]}})]);
            if newer {
                let asked = called
                    .send(complete(true))
                    .hear(true)
                    .send([activity("ACTIVITY_START")])
                    .hear(false)
                    .send([
                        json!({}),
                        heard(),
                        activity("ACTIVITY_END"),
                        content(json!({})),
                    ]);
                let given = answers(asked)
                    .expect(json!({"toolResponse": {"functionResponses": [{"id": "call_1"}]}}));
                given
                    .send([
                        json!({}),
                        content(json!({})),
                        content(json!({"outputTranscription": {"text": WEATHER}})),
                    ])
                    .audio(Audio::speech(12).burst())
                    .send([json!({})])
                    .send(complete(true))
            } else {
                let withdrawn = json!({"toolCallCancellation": {"ids": ["call_1"]}});
                let cancelled = called
                    .hear(true)
                    .send([withdrawn, content(json!({"interrupted": true}))])
                    .send(complete(false))
                    .send([heard()]);
                answers(stops(cancelled))
            }
        }
        Scene::TvReply => ready
            .send([activity("ACTIVITY_START")])
            .wait(Duration::from_secs(5))
            .send([
                heard(),
                activity("ACTIVITY_END"),
                json!({}),
                content(json!({})),
                content(json!({"outputTranscription": {"text": "Once upon a time"}})),
            ])
            .audio(Audio::speech(12).burst())
            .send([
                activity("ACTIVITY_START"),
                content(json!({"interrupted": true})),
            ])
            .send(complete(false)),
        Scene::UhHuhReply
        | Scene::UhHuhTool
        | Scene::UhHuhReplyMarked
        | Scene::UhHuhToolMarked
        | Scene::BystanderReplyMarked
        | Scene::BystanderToolMarked
        | Scene::TvTool => answers(asks(ready, false)),
    };
    played.expect_close(json!({}))
}
