//! Calls shared by the installed page, replacement pages and shell scripts.
use super::*;
use rig_nodes::Lost;

#[derive(serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Call {
    Settings {
        revision: Option<String>,
    },
    CreateAgent {
        name: String,
        folder: String,
    },
    /// A form of its own, which is asked first.
    #[serde(skip)]
    Edit(rig_nodes::SettingsEdit),
}

/// Why a session does not answer what this build knows.
const OLDER: &str =
    "This session runs an older Rig, which cannot do that here. One that you start now can.";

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
        if let Ok(command) = serde_json::from_value::<rig_nodes::SessionCommand>(request.clone()) {
            let Some((target, incarnation)) = target else {
                return refused("gone", "Pick an agent first.");
            };
            let op = Op::Command {
                incarnation,
                id,
                command,
            };
            return match self
                .ask(Request {
                    target: target.clone(),
                    op,
                })
                .await
            {
                Ok(Reply::Command(mut data)) => {
                    if let Some(agent) = data
                        .get("ok")
                        .and_then(|ok| ok.get("show"))
                        .and_then(Value::as_str)
                    {
                        let shown = Target {
                            agent: agent.to_owned(),
                            ..target
                        };
                        data = json!({"ok":{"show":rig_nodes::Page::key_of(&shown)}});
                    }
                    Ok(data)
                }
                Ok(Reply::Rejected(Reject::Missing | Reject::Stale)) => {
                    refused("gone", "Pick the agent again.")
                }
                Ok(Reply::Rejected(Reject::Conflict)) => {
                    refused("conflict", "That request ID is already in use.")
                }
                Ok(Reply::Rejected(Reject::Uncertain)) | Err(Lost::Unknown) => {
                    refused("uncertain", "This command may have run.")
                }
                Ok(Reply::Rejected(Reject::Busy)) | Err(Lost::Unsent) => Err(Lost::Unsent),
                _ => refused("refused", OLDER),
            };
        }
        let edit = serde_json::from_value(request.clone()).map(Call::Edit);
        let Ok(call) = edit.or_else(|_| serde_json::from_value::<Call>(request)) else {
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
            Call::CreateAgent { name, folder } => {
                if target.agent.is_empty() {
                    return refused("gone", "Choose an agent to copy.");
                }
                let birth = rig_nodes::Birth {
                    incarnation,
                    name,
                    folder,
                };
                let op = Op::NewAgent {
                    id,
                    birth: Some(birth),
                };
                return match self
                    .ask(Request {
                        target: target.clone(),
                        op,
                    })
                    .await
                {
                    Ok(Reply::Agent(row)) => {
                        let made = Target {
                            agent: row.agent,
                            ..target
                        };
                        Ok(json!({"ok":{"made":rig_nodes::Page::key_of(&made)}}))
                    }
                    Ok(Reply::Rejected(Reject::Missing | Reject::Stale)) => {
                        refused("gone", "Pick an agent again.")
                    }
                    Ok(Reply::Rejected(Reject::Invalid)) => {
                        refused("invalid", "Check the name and directory on that machine.")
                    }
                    Err(Lost::Unknown) => {
                        refused("uncertain", "Check the list before making another agent.")
                    }
                    _ => refused("refused", "This session cannot make that agent."),
                };
            }
            Call::Settings { revision } => Op::Settings {
                incarnation,
                revision,
            },
            Call::Edit(edit) => Op::EditSettings {
                incarnation,
                id,
                page,
                edit,
            },
        };
        match self.ask(Request { target, op }).await? {
            Reply::Command(data) => Ok(data),
            Reply::Settings(data) => Ok(json!({"ok":data})),
            Reply::Rejected(Reject::Stale | Reject::Missing) => {
                refused("gone", "This session is no longer running.")
            }
            Reply::Rejected(Reject::Invalid) => refused(
                "invalid",
                "Rig could not read settings.toml. Check the file on that machine.",
            ),
            Reply::Rejected(Reject::Busy) => Err(Lost::Unsent),
            _ => refused("refused", OLDER),
        }
    }
}

/// Whether something answers the call `op`, whatever else it needs.
#[cfg(test)]
pub(in crate::node) fn is_answered(op: &str) -> bool {
    fn knows<T: serde::de::DeserializeOwned>(op: &str) -> bool {
        let Err(why) = serde_json::from_value::<T>(json!({"op": op})) else {
            return true;
        };
        !why.to_string().contains("unknown variant")
    }
    knows::<Call>(op)
        || knows::<rig_nodes::SettingsEdit>(op)
        || knows::<rig_nodes::SessionCommand>(op)
}
