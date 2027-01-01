//! A window: what it has of its agent, and what it lays out of that.

use rig_nodes::{CallStatus as Status, Reader, Row, RowKind, Target};
use rig_nodes_conformance::{AgentRef, CallStatus, CallView, Entry, Role, Surface};
use serde_json::Value;

pub(super) struct Screen {
    /// The machine it is at.
    pub from: String,
    /// Whether the person lets it take input.
    pub active: bool,
    pub view: Surface,
    pub reader: Option<Reader>,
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
            reader: None,
        }
    }

    pub fn select(&mut self, agent: &AgentRef, target: Target) {
        self.view.showing = Some(agent.clone());
        self.reader = Some(Reader::new(target));
        self.paint(&[], false);
    }

    /// Lays out what it has. Without a link it says that it is not live.
    /// It says how many older rows it does not have.
    pub fn paint(&mut self, rows: &[Row], connected: bool) {
        self.view.connected = connected;
        self.view.entries.clear();
        self.view.calls.clear();
        self.view.visible.clear();
        let older = self.reader.as_ref().map_or(0, Reader::first);
        if older > 0 {
            let older = format!("{older} older messages");
            self.view.visible.push(older);
        }
        for row in rows {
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
                    RowKind::Waiting | RowKind::Kept if row.by.is_some() => Role::Report,
                    RowKind::User | RowKind::Waiting | RowKind::Kept => Role::User,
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
