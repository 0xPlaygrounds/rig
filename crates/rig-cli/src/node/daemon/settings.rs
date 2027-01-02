//! Calls shared by the installed page, replacement pages and shell scripts.
use super::*;
use rig_nodes::{AgentState, Lost, Page};

#[derive(serde::Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Call {
    Session(Wanted),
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
                        if let Some(show) = data.pointer_mut("/ok/show") {
                            *show = Value::String(rig_nodes::Page::key_of(&shown));
                        }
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
        let (revision, edit) = match call {
            Call::Session(wanted) => {
                let answer = session(self, target, id, wanted).await;
                return Ok(json!({"ok":answer}));
            }
            Call::CreateAgent { name, folder } => {
                let Some((target, incarnation)) = target.filter(|(it, _)| !it.agent.is_empty())
                else {
                    return refused("gone", "Choose an agent to copy.");
                };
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
            Call::Settings { revision } => (revision, None),
            Call::Edit(edit) => (None, Some(edit)),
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
        let op = match edit {
            None => Op::Settings {
                incarnation,
                revision,
            },
            Some(edit) => Op::EditSettings {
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

/// A session call names an agent by its opaque key, or a machine for a new session.
#[derive(serde::Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum Wanted {
    Choices {
        node: String,
    },
    Start {
        node: String,
        id: String,
        folder: String,
        model: Option<String>,
    },
    Started {
        node: String,
        id: String,
    },
    End {
        sure: bool,
    },
    Close,
    Fresh {
        sure: bool,
    },
}

async fn session(
    router: &Desk,
    listing: Option<(Target, String)>,
    id: String,
    wanted: Wanted,
) -> Value {
    let on = |node: String, op| rig_nodes::Request {
        target: Target {
            node: if node == "local" {
                router.node.id()
            } else {
                node
            },
            session: String::new(),
            agent: String::new(),
        },
        op,
    };
    let request = match wanted {
        Wanted::Choices { node } => on(node, Op::Choices),
        Wanted::Started { node, id } => on(node, Op::Started { id }),
        Wanted::Start {
            node,
            id,
            folder,
            model,
        } => on(
            node,
            Op::Start {
                id,
                folder,
                resume: None,
                model,
            },
        ),
        action => {
            let Some((mut target, incarnation)) = listing else {
                return json!({"failed":"Pick an agent first."});
            };
            if matches!(
                action,
                Wanted::End { sure: false } | Wanted::Fresh { sure: false }
            ) {
                let mut session = target.clone();
                let agent = std::mem::take(&mut session.agent);
                let reply = router
                    .ask(rig_nodes::Request {
                        target: session,
                        op: Op::List,
                    })
                    .await;
                let agents = match reply {
                    Ok(Reply::Agents { agents, .. }) => agents,
                    _ if matches!(action, Wanted::Fresh { .. }) => return json!({"busy":true}),
                    Ok(Reply::Rejected(reject)) => return refused(reject),
                    Ok(Reply::Failed(why)) => return json!({"failed":why}),
                    _ => {
                        return json!({"failed":"The session is not answering. Nothing was stopped."});
                    }
                };
                let mut working = agents
                    .iter()
                    .filter(|row| matches!(row.state, AgentState::Working | AgentState::Asking));
                if matches!(action, Wanted::End { .. }) {
                    return json!({"asks":{"agents":agents.len(), "work":working.count()}});
                }
                if working.any(|row| row.agent == agent) {
                    return json!({"busy":true});
                }
            }
            let op = match action {
                Wanted::End { .. } => {
                    target.agent.clear();
                    Op::Stop { id, incarnation }
                }
                Wanted::Close => Op::Attached {
                    incarnation,
                    op: Box::new(Op::CloseAgent { id }),
                },
                Wanted::Fresh { .. } => Op::NewAgent { id, birth: None },
                _ => return json!({"failed":"Invalid session action."}),
            };
            rig_nodes::Request { target, op }
        }
    };
    let mut target = request.target.clone();
    let again = matches!(request.op, Op::Started { .. });
    let reply = router.ask(request).await;
    let made = |target: &Target| json!({"made": Page::key_of(target)});
    match reply {
        Ok(Reply::Started(row)) => {
            let first = row.agents.first();
            target.agent = first.map(|it| it.agent.clone()).unwrap_or_default();
            target.session = row.id;
            made(&target)
        }
        Ok(Reply::Agent(row)) => {
            target.agent = row.agent;
            made(&target)
        }
        Ok(Reply::Failed(why)) => json!({"failed": why}),
        Ok(Reply::Rejected(Reject::Uncertain)) | Err(Lost::Unknown) => json!({"unknown": true}),
        // This one only asks, and is asked again.
        Ok(Reply::Rejected(Reject::Busy)) | Err(Lost::Unsent) if again => json!({"unknown": true}),
        Ok(Reply::Rejected(reject)) => refused(reject),
        Err(Lost::Unsent) => json!({"failed": "That machine cannot be reached. Nothing was done."}),
        Ok(Reply::Choices {
            model,
            models,
            folder,
        }) => json!({"model": model, "models": models, "folder": folder}),
        Ok(_) => json!({"taken": true}),
    }
}

fn refused(reject: Reject) -> Value {
    json!({"failed": match reject {
        Reject::Denied => "That machine does not allow it.",
        Reject::Busy => "It has too much to do. Try again.",
        Reject::Uncertain => "There was no answer. Nothing was stopped.",
        Reject::Missing => "It is not there, so nothing was done.",
        Reject::Stale => "The session restarted. Choose the agent again.",
        _ => "It was not understood there. Is Rig on that machine up to date?",
    }})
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
