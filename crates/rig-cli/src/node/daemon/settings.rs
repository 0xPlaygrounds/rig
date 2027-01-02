//! Calls shared by the installed page, replacement pages and shell scripts.
use super::*;
use rig_nodes::Lost;

#[derive(serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Call {
    Settings { revision: Option<String> },
}

impl Desk {
    pub(crate) async fn invoke(
        &self,
        target: Option<(Target, String)>,
        id: String,
        page: String,
        request: Value,
    ) -> Result<Value, Lost> {
        let refused = |why: &str, text: &str| Ok(json!({"error":{"text":text,"why":why}}));
        if id.is_empty() || id.len() > 128 || page.len() > 128 {
            return refused("invalid", "This call has an invalid ID or source.");
        }
        let Ok(call) = serde_json::from_value::<Call>(request) else {
            return refused(
                "invalid",
                "This version of Rig does not recognize that call.",
            );
        };
        let (target, incarnation) = match target {
            Some(pair) => pair,
            None => {
                let owners = self.owners.lock().await;
                let Some(row) = owners.values().next().map(|o| &o.row) else {
                    return refused("gone", "Start a local session to see its settings.");
                };
                (
                    Target {
                        node: self.node.id(),
                        session: row.id.clone(),
                        agent: String::new(),
                    },
                    row.incarnation.clone(),
                )
            }
        };
        let op = match call {
            Call::Settings { revision } => Op::Settings {
                incarnation,
                revision,
            },
        };
        match self.ask(Request { target, op }).await? {
            Reply::Settings(data) => Ok(json!({"ok":data})),
            Reply::Rejected(Reject::Stale | Reject::Missing) => {
                refused("gone", "This session is no longer running.")
            }
            Reply::Rejected(Reject::Invalid) => refused(
                "invalid",
                "Rig could not read settings.toml. Check the file on that machine.",
            ),
            Reply::Rejected(Reject::Busy) => Err(Lost::Unsent),
            _ => refused("refused", "This session could not provide its settings."),
        }
    }
}
