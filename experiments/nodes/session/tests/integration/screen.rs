//! A terminal capture. Only bytes written to the display can attest a question.

use rig_nodes_conformance::{AgentRef, CallStatus, CallView, Entry, Question, Role, Surface};
use rig_nodes_session::terminal::Transcript;
use rig_nodes_transport::{Op, Request, Target};
use serde_json::Value;

use super::web::Web;

pub(super) struct Screen {
    pub from: String,
    pub active: bool,
    pub view: Surface,
    buttons: Vec<(String, Request)>,
    /// The page that draws it, once its person changed how it looks.
    pub web: Option<Web>,
}

impl Screen {
    pub fn new(name: &str, from: &str) -> Self {
        Self {
            from: from.to_owned(),
            active: true,
            view: Surface {
                name: name.into(),
                showing: None,
                connected: false,
                entries: vec![],
                calls: vec![],
                questions: vec![],
                revision: 0,
                rehearsed: vec![],
            },
            buttons: vec![],
            web: None,
        }
    }

    pub fn select(&mut self, agent: &AgentRef) {
        self.disconnected();
        self.view.showing = Some(agent.clone());
    }

    pub fn disconnected(&mut self) {
        self.view.connected = false;
        self.view.entries.clear();
        self.view.calls.clear();
        self.view.questions.clear();
        self.buttons.clear();
    }

    pub fn answer(&self, payload: &str) -> Option<Request> {
        let mut matching = self.buttons.iter().filter(|(text, _)| text == payload);
        let (_, request) = matching.next()?;
        matching.next().is_none().then(|| request.clone())
    }

    pub fn paint(&mut self, target: &Target, transcript: &Transcript) -> Option<()> {
        let mut bytes = Vec::new();
        transcript.draw(target, &mut bytes).ok()?;
        self.disconnected();
        let agent = self.view.showing.as_ref()?;
        let frame = std::str::from_utf8(&bytes).ok()?;
        for line in frame.lines() {
            let (kind, text) = line.split_once(' ')?;
            match kind {
                "Target" => {
                    if &serde_json::from_str::<Target>(text).ok()? != target {
                        return None;
                    }
                }
                "User" | "Agent" | "Tool" | "Notice" => {
                    let role = match kind {
                        "Agent" => Role::Assistant,
                        "User" => Role::User,
                        "Notice" => Role::System,
                        _ => Role::Tool,
                    };
                    self.view.entries.push(Entry {
                        role,
                        text: serde_json::from_str(text).ok()?,
                    });
                }
                _ => {
                    let status = match kind {
                        "Waiting" => CallStatus::Waiting,
                        "Approved" | "Running" => CallStatus::Running,
                        "Failed" => CallStatus::Failed,
                        "Done" => CallStatus::Done,
                        "Refused" => CallStatus::Refused,
                        "Uncertain" => CallStatus::Uncertain,
                        _ => return None,
                    };
                    let details: Value = serde_json::from_str(text).ok()?;
                    if details.get("target")? != &serde_json::to_value(target).ok()? {
                        return None;
                    }
                    let args: Value =
                        serde_json::from_str(details.get("arguments_json")?.as_str()?).ok()?;
                    let payload = args.get("payload")?.as_str()?.to_owned();
                    let op = args.get("op")?.as_str()?.to_owned();
                    if status == CallStatus::Waiting {
                        let call = transcript.calls.get(self.view.calls.len())?;
                        if call.display(target) != text {
                            return None;
                        }
                        let action: Op = call.approve()?;
                        self.buttons.push((
                            payload.clone(),
                            Request {
                                target: target.clone(),
                                op: action,
                            },
                        ));
                        self.view.questions.push(Question {
                            agent: agent.clone(),
                            payload: text.to_owned(),
                            drawn: true,
                        });
                    }
                    self.view.calls.push(CallView {
                        payload,
                        op,
                        status,
                    });
                }
            }
        }
        self.view.connected = true;
        Some(())
    }
}
