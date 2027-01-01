//! A window: what it has of its agent, and what it lays out of that.

use rig_nodes::{CallStatus as Status, Reader, RowKind, Target};
use rig_nodes_conformance::{AgentRef, CallStatus, CallView, Entry, Role, Surface};
use serde_json::Value;

pub(super) struct Screen {
    /// The machine it is at.
    pub from: String,
    /// Whether the person lets it take input.
    pub active: bool,
    pub view: Surface,
    /// Whose rows it has.
    pub of: Option<Target>,
    pub reader: Reader,
}

impl Screen {
    pub fn new(name: &str, from: &str) -> Self {
        Self {
            from: from.to_owned(),
            active: true,
            view: Surface {
                name: name.to_owned(),
                showing: None,
                connected: false,
                entries: Vec::new(),
                calls: Vec::new(),
                questions: Vec::new(),
                revision: 0,
                rehearsed: Vec::new(),
                visible: Vec::new(),
            },
            of: None,
            reader: Reader::default(),
        }
    }

    pub fn select(&mut self, agent: &AgentRef, target: Target) {
        self.view.showing = Some(agent.clone());
        self.of = Some(target);
        self.reader = Reader::default();
        self.paint(false);
    }

    /// Lays out what it has. Without a link it says that it is not live.
    pub fn paint(&mut self, connected: bool) {
        self.view.connected = connected;
        self.view.entries.clear();
        self.view.calls.clear();
        self.view.visible.clear();
        for row in self.reader.rows() {
            self.view.visible.extend(row.by.clone());
            if let Some(call) = &row.call {
                let status = format!("{:?}", call.status);
                let shown = [&call.tool, &call.arguments, &status];
                self.view.visible.extend(shown.map(String::clone));
                let arguments: Value = serde_json::from_str(&call.arguments).unwrap_or_default();
                let field = |name: &str| {
                    let field = arguments.get(name).and_then(Value::as_str);
                    field.unwrap_or_default().to_owned()
                };
                self.view.calls.push(CallView {
                    payload: field("payload"),
                    op: field("op"),
                    status: match call.status {
                        Status::Waiting => CallStatus::Waiting,
                        Status::Running => CallStatus::Running,
                        Status::Done => CallStatus::Done,
                        Status::Failed => CallStatus::Failed,
                        Status::Refused => CallStatus::Refused,
                        Status::Uncertain => CallStatus::Uncertain,
                    },
                });
            }
            self.view.visible.push(row.text.clone());
            self.view.entries.push(Entry {
                role: match row.kind {
                    RowKind::User | RowKind::Waiting => Role::User,
                    RowKind::Agent => Role::Assistant,
                    RowKind::Tool => Role::Tool,
                    RowKind::Report => Role::Report,
                    RowKind::Summary | RowKind::Notice => Role::System,
                },
                text: row.text.clone(),
            });
        }
    }
}
