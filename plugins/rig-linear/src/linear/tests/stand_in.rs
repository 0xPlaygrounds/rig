//! A stand-in for Linear's API on a local port: it keeps every request it
//! gets and answers each as Linear would, unless a test scripts otherwise.
//! It also posts Linear's webhooks to the run's webhook port.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, PoisonError};

use serde_json::{Value, json};

/// The session the stand-in creates.
pub(crate) const SESSION_ID: &str = "session-1";

/// Its link.
pub(crate) const SESSION_URL: &str = "https://linear.example/acme/issue/ENG-1/agent-session-1";

/// The app's own user, as `viewer` names it.
pub(crate) const APP_USER: &str = "app-user";

/// One request as the stand-in got it.
#[derive(Clone, Debug, Default)]
pub(crate) struct Request {
    /// The path, such as `/graphql`.
    pub(crate) path: String,
    /// The `authorization` header, if any.
    pub(crate) authorization: Option<String>,
    /// The `content-type` header, if any.
    pub(crate) content_type: Option<String>,
    /// The body.
    pub(crate) body: String,
}

impl Request {
    /// The body as JSON, or `null`.
    pub(crate) fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_default()
    }

    /// The GraphQL query's text.
    pub(crate) fn query(&self) -> String {
        self.json()
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    }
}

/// Workflow state and delegate returned by unscripted stand-in queries.
#[derive(Clone)]
struct IssueSnapshot {
    state: (String, String, String),
    delegate: Value,
}

/// The running stand-in.
pub(crate) struct StandIn {
    /// Its GraphQL endpoint.
    pub(crate) url: String,
    seen: Arc<Mutex<Vec<Request>>>,
}

impl StandIn {
    /// A stand-in answering as Linear would.
    pub(crate) fn start() -> Self {
        Self::scripted(|_, _| None)
    }

    /// A stand-in where `script` answers what it wants to, and Linear's
    /// answers the rest.
    pub(crate) fn scripted(
        script: impl Fn(&Request, usize) -> Option<(u16, Vec<(&'static str, String)>, String)>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let issue_state = Arc::new(Mutex::new(IssueSnapshot {
            state: (
                "state-todo".to_owned(),
                "Todo".to_owned(),
                "unstarted".to_owned(),
            ),
            delegate: Value::Null,
        }));
        let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
            return Self {
                url: "http://127.0.0.1:9/graphql".to_owned(),
                seen,
            };
        };
        let port = listener.local_addr().map(|addr| addr.port()).unwrap_or(9);
        let answer = Arc::new(script);
        let kept = Arc::clone(&seen);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (answer, kept, issue_state) = (
                    Arc::clone(&answer),
                    Arc::clone(&kept),
                    Arc::clone(&issue_state),
                );
                std::thread::spawn(move || {
                    serve(stream, &*answer, &kept, &issue_state);
                });
            }
        });
        Self {
            url: format!("http://127.0.0.1:{port}/graphql"),
            seen,
        }
    }

    /// Every request so far, in order.
    pub(crate) fn requests(&self) -> Vec<Request> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// A stand-in answering `query Session` with `session_reply(patch)`.
    pub(crate) fn with_session(patch: Value) -> Self {
        let answer = session_reply(patch);
        Self::scripted(move |request, _| {
            request
                .query()
                .starts_with("query Session")
                .then(|| answer.clone())
        })
    }

    /// The bodies of every request so far, as JSON.
    pub(crate) fn bodies(&self) -> Vec<Value> {
        self.requests().iter().map(Request::json).collect()
    }

    /// The `/variables/input` of every `issueUpdate` request so far.
    pub(crate) fn update_inputs(&self) -> Vec<Value> {
        self.requests()
            .into_iter()
            .filter(|r| r.query().contains("issueUpdate"))
            .filter_map(|r| r.json().pointer("/variables/input").cloned())
            .collect()
    }

    /// Whether any request query contains `needle`.
    pub(crate) fn has_query(&self, needle: &str) -> bool {
        self.requests().iter().any(|r| r.query().contains(needle))
    }

    /// Polls until at least `count` requests have arrived, for up to 10 s.
    pub(crate) fn wait_for_requests(&self, count: usize) {
        for _ in 0..1000 {
            if self.requests().len() >= count {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

/// Keeps `issue_state` synchronized with scripted startup snapshots and successful `issueUpdate`s.
fn sync_tracked_state(
    request: &Request,
    status: u16,
    body: &str,
    issue_state: &Mutex<IssueSnapshot>,
) {
    if status != 200 {
        return;
    }
    let query = request.query();
    let Ok(parsed) = serde_json::from_str::<Value>(body) else {
        return;
    };
    let mut snapshot = issue_state.lock().unwrap_or_else(PoisonError::into_inner);
    if parsed.pointer("/data/issueUpdate/success") == Some(&Value::Bool(true)) {
        let variables = request.json();
        if let Some(delegate) = variables.pointer("/variables/input/delegateId") {
            snapshot.delegate = json!({ "id": delegate });
        }
        let states = team_states();
        if let Some(target_id) = variables.pointer("/variables/input/stateId")
            && let Some(states) = states.as_array()
            && let Some(matched) = states
                .iter()
                .find(|state| state.get("id") == Some(target_id))
            && let Some(state) = workflow_state(matched)
        {
            snapshot.state = state;
        }
    } else if !query.contains("IssueCurrentState")
        && let Some(issue) = parsed
            .pointer("/data/agentSession/issue")
            .or_else(|| parsed.pointer("/data/issue"))
    {
        snapshot.delegate = issue.get("delegate").cloned().unwrap_or(Value::Null);
        if let Some(state) = issue.get("state").and_then(workflow_state) {
            snapshot.state = state;
        }
    }
}

fn workflow_state(state: &Value) -> Option<(String, String, String)> {
    Some((
        state.get("id")?.as_str()?.to_owned(),
        state.get("name")?.as_str()?.to_owned(),
        state
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("started")
            .to_owned(),
    ))
}

/// Answers the requests of one connection until it closes.
fn serve(
    stream: TcpStream,
    answer: &impl Fn(&Request, usize) -> Option<(u16, Vec<(&'static str, String)>, String)>,
    seen: &Mutex<Vec<Request>>,
    issue_state: &Mutex<IssueSnapshot>,
) {
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    while let Some(request) = read(&mut reader) {
        let index = {
            let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
            seen.push(request.clone());
            seen.len() - 1
        };
        let (status, headers, body) = answer(&request, index).unwrap_or_else(|| {
            let state = issue_state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            linear_with_state(&request, &state)
        });
        sync_tracked_state(&request, status, &body, issue_state);
        let mut head = format!(
            "HTTP/1.1 {status} {}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n",
            if status == 200 { "OK" } else { "Error" },
            body.len()
        );
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        if writer
            .write_all(head.as_bytes())
            .and_then(|()| writer.write_all(body.as_bytes()))
            .and_then(|()| writer.flush())
            .is_err()
        {
            return;
        }
    }
}

/// The next request on the connection, or `None` once it closed.
fn read(reader: &mut BufReader<TcpStream>) -> Option<Request> {
    let mut line = String::new();
    reader.read_line(&mut line).ok().filter(|read| *read > 0)?;
    let path = line.split_whitespace().nth(1)?.to_owned();
    let mut request = Request {
        path,
        ..Request::default()
    };
    let mut length = 0;
    loop {
        line.clear();
        reader.read_line(&mut line).ok().filter(|read| *read > 0)?;
        let header = line.trim_end();
        if header.is_empty() {
            break;
        }
        let Some((name, value)) = header.split_once(':') else {
            continue;
        };
        let value = value.trim().to_owned();
        match name.to_ascii_lowercase().as_str() {
            "content-length" => length = value.parse().unwrap_or(0),
            "authorization" => request.authorization = Some(value),
            "content-type" => request.content_type = Some(value),
            _ => {}
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).ok()?;
    request.body = String::from_utf8_lossy(&body).into_owned();
    Some(request)
}

const TEAM_STATES: &[(&str, &str, &str, f64)] = &[
    ("state-triage", "Triage", "triage", 0.0),
    ("state-todo", "Todo", "unstarted", 0.5),
    ("state-progress", "In Progress", "started", 1.0),
    ("state-waiting", "Waiting for Input", "started", 1.5),
    ("state-diagnostic", "Diagnostic Done", "started", 1.8),
    ("state-review", "In Review", "started", 2.0),
    ("state-ready", "Ready For Merge", "started", 3.0),
    ("state-done", "Done", "completed", 4.0),
    ("state-canceled", "Canceled", "canceled", 5.0),
];

pub(crate) fn team_states() -> Value {
    Value::Array(
        TEAM_STATES
            .iter()
            .map(|(id, name, kind, pos)| json!({ "id": id, "name": name, "type": kind, "position": pos }))
            .collect(),
    )
}

pub(crate) fn team_state_list() -> Vec<crate::linear::api::TeamState> {
    TEAM_STATES
        .iter()
        .map(|(id, name, kind, pos)| crate::linear::api::TeamState {
            id: (*id).to_owned(),
            name: (*name).to_owned(),
            state_type: (*kind).to_owned(),
            position: *pos,
        })
        .collect()
}

/// What Linear answers `request` with the tracked workflow state and delegate.
fn linear_with_state(
    request: &Request,
    snapshot: &IssueSnapshot,
) -> (u16, Vec<(&'static str, String)>, String) {
    if request.path == "/oauth/token" {
        let token = json!({ "access_token": "app-token", "token_type": "Bearer" });
        return (200, Vec::new(), token.to_string());
    }
    let (state_id, state_name, state_type) = &snapshot.state;
    let default_issue = || {
        json!({
            "id": "issue-uuid",
            "identifier": "ENG-1",
            "url": "https://linear.example/acme/issue/ENG-1",
            "title": "Fix widget crash",
            "description": null,
            "branchName": null,
            "priorityLabel": null,
            "delegate": snapshot.delegate,
            "state": state_json(state_id, state_name, state_type),
            "assignee": null,
            "parent": null,
            "project": { "id": "proj-1", "name": "Core" },
            "labels": { "nodes": [] },
            "attachments": { "nodes": [] },
            "comments": { "pageInfo": { "hasNextPage": false }, "nodes": [] },
            "children": { "nodes": [] },
            "relations": { "nodes": [] },
            "inverseRelations": { "nodes": [] },
            "team": { "id": "team-1", "states": { "nodes": team_states() } },
        })
    };
    let query = request.query();
    let data = if query.contains("issueUpdate") {
        json!({ "issueUpdate": { "success": true } })
    } else if query.contains("IssueCurrentState") {
        json!({
            "issue": {
                "id": "issue-uuid",
                "delegate": snapshot.delegate,
                "state": state_json(state_id, state_name, state_type),
            }
        })
    } else if query.contains("issue(id:") {
        json!({ "viewer": { "id": APP_USER }, "issue": default_issue() })
    } else if query.contains("agentSessionCreateOnIssue") {
        json!({ "agentSessionCreateOnIssue": {
            "success": true,
            "agentSession": { "id": SESSION_ID, "url": SESSION_URL },
        } })
    } else if query.contains("agentSession(id:") {
        json!({
            "viewer": { "id": APP_USER },
            "agentSession": {
                "id": SESSION_ID,
                "url": SESSION_URL,
                "sourceComment": null,
                "issue": default_issue(),
                "activities": { "nodes": [] },
                "answers": { "nodes": [] },
            },
        })
    } else if query.contains("agentSessionUpdate") {
        json!({ "agentSessionUpdate": { "success": true } })
    } else if query.contains("agentActivityCreate") {
        json!({ "agentActivityCreate": { "success": true } })
    } else {
        return (
            400,
            Vec::new(),
            json!({ "errors": [{ "message": "unknown query" }] }).to_string(),
        );
    };
    (200, Vec::new(), json!({ "data": data }).to_string())
}

/// A prompt node as the attach reads it: `id`, created at `at`, by `by`
/// (an app when `None`), saying `body`, a stop when `stop`.
pub(crate) fn prompt(id: &str, at: &str, by: Option<&str>, body: &str, stop: bool) -> Value {
    json!({
        "id": id,
        "createdAt": at,
        "signal": if stop { json!("stop") } else { Value::Null },
        "user": { "name": by.unwrap_or("Rigged Intern"), "app": by.is_none() },
        "content": { "__typename": "AgentActivityPromptContent", "body": body },
    })
}

/// The signing secret of the stand-in's webhook.
pub(crate) const WEBHOOK_SECRET: &str = "whsec";

/// A free local address for a webhook port.
pub(crate) fn free_addr() -> String {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map_or_else(|_| "127.0.0.1:9".to_owned(), |addr| addr.to_string())
}

/// The `prompted` webhook of the prompt `id` on `session`, by `by`, saying
/// `body`, a stop when `stop`, sent now.
pub(crate) fn prompted(session: &str, id: &str, by: &str, body: &str, stop: bool) -> Value {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |now| now.as_millis());
    json!({
        "type": "AgentSessionEvent",
        "action": "prompted",
        "webhookTimestamp": now as f64,
        "agentSession": { "id": session },
        "agentActivity": {
            "id": id,
            "agentSessionId": session,
            "createdAt": "2026-01-01T00:10:00.000Z",
            "signal": if stop { json!("stop") } else { Value::Null },
            "content": { "type": "prompt", "body": body },
            "user": { "name": by },
        },
    })
}

/// The hex HMAC-SHA256 of `body` with `secret`, as Linear signs it.
pub(crate) fn sign(secret: &str, body: &str) -> String {
    use hmac::{Hmac, KeyInit, Mac};
    let Ok(mut mac) = Hmac::<sha2::Sha256>::new_from_slice(secret.as_bytes()) else {
        return String::new();
    };
    mac.update(body.as_bytes());
    let tag = mac.finalize().into_bytes();
    tag.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Posts `event` to the webhook port at `addr`, signed with `secret` when
/// given, as soon as the port takes it (within 10 s): the status.
pub(crate) fn post(addr: &str, event: &Value, secret: Option<&str>) -> Option<u16> {
    let body = event.to_string();
    let signature = secret
        .map(|secret| format!("linear-signature: {}\r\n", sign(secret, &body)))
        .unwrap_or_default();
    let request = format!(
        "POST {} HTTP/1.1\r\nhost: {addr}\r\ncontent-type: application/json\r\n\
         content-length: {}\r\n{signature}connection: close\r\n\r\n{body}",
        crate::linear::webhook::PATH,
        body.len()
    );
    let mut stream = None;
    for _ in 0..1000 {
        if let Ok(open) = TcpStream::connect(addr) {
            stream = Some(open);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let mut stream = stream?;
    stream.write_all(request.as_bytes()).ok()?;
    let mut status = String::new();
    BufReader::new(stream).read_line(&mut status).ok()?;
    status.split_whitespace().nth(1)?.parse().ok()
}

/// A workflow state JSON object.
pub(crate) fn state_json(id: &str, name: &str, kind: &str) -> Value {
    json!({ "id": id, "name": name, "type": kind })
}

/// An elicitation answer node.
pub(crate) fn elicitation(at: &str, body: &str) -> Value {
    json!({
        "createdAt": at,
        "content": { "__typename": "AgentActivityElicitationContent", "body": body },
    })
}

fn merge_objects(base: &mut Value, patch: Value) {
    if let (Some(base), Value::Object(patch)) = (base.as_object_mut(), patch) {
        for (key, value) in patch {
            if value.is_object() && base.get(&key).is_some_and(Value::is_object) {
                if let Some(entry) = base.get_mut(&key) {
                    merge_objects(entry, value);
                }
            } else {
                base.insert(key, value);
            }
        }
    }
}

/// Builds a `query Session` GraphQL reply with standard defaults merged with `patch`.
pub(crate) fn session_reply(patch: Value) -> (u16, Vec<(&'static str, String)>, String) {
    let mut session = json!({
        "id": SESSION_ID,
        "url": SESSION_URL,
        "issue": {
            "id": "issue-uuid",
            "identifier": "ENG-1",
            "url": "https://linear.example/acme/issue/ENG-1",
            "title": "Sample",
            "team": { "states": { "nodes": team_states() } },
        },
        "activities": { "nodes": [] },
        "answers": { "nodes": [] },
    });
    merge_objects(&mut session, patch);
    reply(json!({ "viewer": { "id": APP_USER }, "agentSession": session }))
}

/// Extracts the value at `pointer` from `bodies[index]`.
pub(crate) fn body_pointer(bodies: &[Value], index: usize, pointer: &str) -> Option<Value> {
    bodies.get(index)?.pointer(pointer).cloned()
}

/// A whole reply of `data`.
pub(crate) fn reply(data: Value) -> (u16, Vec<(&'static str, String)>, String) {
    (200, Vec::new(), json!({ "data": data }).to_string())
}
