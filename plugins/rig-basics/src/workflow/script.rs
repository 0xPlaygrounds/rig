//! Reply to pending probe joins in the example's completion order.

use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};

use async_channel::Sender;
use serde_json::json;

use super::{Evidence, JoinError, Limits, Port, Reply, Request, Workflow, live, lock};

pub(super) fn scripted(limits: Limits) -> (Workflow, Script) {
    let script = Script::default();
    let workflow = Workflow::new(Port::Script(script.clone()), limits);
    (workflow, script)
}

#[derive(Clone, Default)]
pub(super) struct Script(Arc<Mutex<Driver>>);

#[derive(Default)]
struct Driver {
    requests: Vec<Request>,
    pending: HashMap<String, Sender<Result<String, JoinError>>>,
}

impl Script {
    pub(super) fn requests(&self) -> Vec<Request> {
        std::mem::take(&mut lock(&self.0).requests)
    }

    pub(super) fn respond(&self, reply: Reply) -> io::Result<String> {
        let (role, answer) = match reply {
            Reply::Complete { role, text } => (
                role,
                Ok(json!({"review_desk":"complete", "text":text}).to_string()),
            ),
            Reply::Blocked { role, blocked } => (
                role,
                Ok(json!({"review_desk":"blocked", "text":blocked}).to_string()),
            ),
            Reply::Failed { role, failed } => (
                role,
                Err(JoinError::Task {
                    status: "error",
                    detail: failed,
                }),
            ),
            Reply::Malformed { role, malformed } => (role, Ok(malformed)),
        };
        lock(&self.0)
            .pending
            .remove(&role)
            .ok_or_else(|| io::Error::other(format!("No pending request for role {role:?}")))?
            .try_send(answer)
            .map_err(|_| io::Error::other(format!("The join for role {role:?} was abandoned")))?;
        Ok(role)
    }

    pub(super) async fn deliver(&self, request: Request) -> Result<Evidence, JoinError> {
        let (answer, answered) = async_channel::bounded(1);
        let role = request.role.clone();
        {
            let mut driver = lock(&self.0);
            driver.pending.insert(request.role.clone(), answer);
            driver.requests.push(request);
        }
        let text = answered
            .recv()
            .await
            .map_err(|_| JoinError::InvalidReport)??;
        let handle = format!("script:{role}");
        live::decode(role, &json!({"handle":handle,"text":text}).to_string())
    }
}
