//! What the terminal shows and what a submitted draft means, apart from any
//! terminal or socket so it can be tested on synthetic owner states.
//!
//! Three kinds of input, never confused with each other:
//! - plain text is a message, always sent literally;
//! - `/name …` runs one of the **owner's** slash commands from the catalog
//!   it published; `//…` sends text that starts with `/`;
//! - `:name …` is a **client** operation (detach, switch the viewed agent,
//!   answer a picker, stop); `::…` sends text that starts with `:`.
//!
//! An unknown command is refused here and the draft kept: it is neither
//! guessed at nor sent as text.

use std::collections::VecDeque;

use rig_native_client::{Event, Outcome};
use rig_session_protocol::{self as wire, Agent, CommandArgs, Mode, Op, State};

use crate::draft::Draft;

/// How many request outcomes the screen keeps; older ones are forgotten.
const TRACKED: usize = 6;
/// How many local notes the screen keeps.
const NOTES: usize = 4;

/// What the client does with a submitted draft.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Send `op` to the owner; `what` describes it to the user.
    Send { op: Op, what: String },
    /// Leave the session running and quit the client.
    Detach,
    /// Say something locally; nothing is sent.
    Note(String),
    /// Nothing to do.
    Nothing,
}

/// A request this client made, followed to its outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tracked {
    pub id: String,
    pub what: String,
    pub outcome: Option<Outcome>,
}

/// The connection as last heard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Link {
    Connecting,
    Live,
    Stale(String),
}

/// The client's whole state. Nothing in it is written to disk.
pub struct Client {
    pub label: String,
    pub draft: Draft,
    pub state: Option<State>,
    pub link: Link,
    /// The agent viewed, by id; the main agent when unset or gone.
    pub agent: Option<String>,
    pub tracked: VecDeque<Tracked>,
    pub notes: VecDeque<String>,
    /// Rows scrolled up from the bottom of the transcript.
    pub scroll: usize,
    pub relayed: Option<bool>,
}

impl Client {
    pub fn new(label: String) -> Self {
        Self {
            label,
            draft: Draft::default(),
            state: None,
            link: Link::Connecting,
            agent: None,
            tracked: VecDeque::new(),
            notes: VecDeque::new(),
            scroll: 0,
            relayed: None,
        }
    }

    /// The agent shown and spoken to.
    pub fn viewed(&self) -> Option<&Agent> {
        let agents = &self.state.as_ref()?.agents;
        self.agent
            .as_ref()
            .and_then(|id| agents.iter().find(|a| &a.id == id))
            .or_else(|| agents.iter().find(|a| a.main))
            .or_else(|| agents.first())
    }

    pub fn note(&mut self, text: impl Into<String>) {
        if self.notes.len() == NOTES {
            self.notes.pop_front();
        }
        self.notes.push_back(text.into());
    }

    /// Records a request just sent, before any of its outcomes is read.
    pub fn sent(&mut self, id: String, what: String) {
        if self.tracked.len() == TRACKED {
            self.tracked.pop_front();
        }
        self.tracked.push_back(Tracked {
            id,
            what,
            outcome: None,
        });
    }

    /// Takes in what the connection reported.
    pub fn apply(&mut self, event: Event) {
        match event {
            Event::Welcome { .. } => {}
            Event::Resynced => self.link = Link::Live,
            Event::State { state, .. } => {
                self.link = Link::Live;
                self.state = Some(state);
            }
            Event::Stale { reason } => self.link = Link::Stale(reason),
            Event::Path { relayed } => self.relayed = relayed,
            Event::Outcome { request, result } => {
                // Another client's requests never reach this one; an id
                // not tracked here was forgotten as too old.
                if let Some(t) = self.tracked.iter_mut().find(|t| t.id == request) {
                    t.outcome = Some(result);
                }
            }
        }
    }

    /// What the draft asks for. The draft is emptied when it is sent or
    /// acted on, and kept when refused so it can be fixed.
    pub fn submit(&mut self) -> Action {
        let action = parse(self.draft.text(), self.state.as_ref(), self.viewed());
        match &action {
            Action::Send { .. } | Action::Detach | Action::Nothing => {
                self.draft.take();
            }
            Action::Note(_) => {}
        }
        action
    }

    /// Carries out the client operations `parse` cannot: switching agents.
    /// Returns the rest as is.
    pub fn local(&mut self, action: Action) -> Action {
        if let Action::Note(text) = &action
            && let Some(id) = text.strip_prefix(VIEW)
        {
            self.agent = Some(id.to_owned());
            self.scroll = 0;
            return Action::Note(format!("viewing {}", self.viewed().map_or(id, |a| &a.name)));
        }
        action
    }

    /// Completes a `/` command name from the owner's catalog when exactly
    /// one starts with what is typed.
    pub fn complete(&mut self) {
        let text = self.draft.text();
        let Some(prefix) = text.strip_prefix('/') else {
            return;
        };
        if prefix.contains(char::is_whitespace) || prefix.starts_with('/') {
            return;
        }
        let Some(state) = &self.state else { return };
        let mut matches = state.commands.iter().filter(|c| c.name.starts_with(prefix));
        if let (Some(only), None) = (matches.next(), matches.next()) {
            let line = format!("/{} ", only.name);
            self.draft.set(&line);
        }
    }
}

/// Marks a note that is really an agent switch for [`Client::local`].
const VIEW: &str = "\u{0}view:";

pub const HELP: &str = "Enter send · Alt-Enter/Ctrl-J newline · Tab complete /command · PgUp/PgDn scroll · \
Ctrl-D on empty draft or :detach leave (the session keeps running) · :agent NAME · :stop · \
:pick N[,M] [TEXT] · :close · :invoke scope/name@revision [JSON] · //text and ::text send literally";

/// What `text` asks for, given the owner's `state` and the viewed `agent`.
pub fn parse(text: &str, state: Option<&State>, agent: Option<&Agent>) -> Action {
    if text.trim().is_empty() {
        return Action::Nothing;
    }
    if let Some(rest) = text.strip_prefix(':') {
        if rest.starts_with(':') {
            return message(rest, agent);
        }
        return client_op(rest.trim(), state, agent);
    }
    if let Some(rest) = text.strip_prefix('/') {
        if rest.starts_with('/') {
            return message(rest, agent);
        }
        return command(rest.trim(), state, agent);
    }
    message(text, agent)
}

fn message(text: &str, agent: Option<&Agent>) -> Action {
    let Some(agent) = agent else {
        return Action::Note("not attached yet; the draft is kept".into());
    };
    Action::Send {
        what: format!("message to {}", agent.name),
        op: Op::Message {
            agent: agent.id.clone(),
            text: text.to_owned(),
            literal: true,
            mode: Mode::Steer,
        },
    }
}

fn command(line: &str, state: Option<&State>, agent: Option<&Agent>) -> Action {
    let (Some(state), Some(agent)) = (state, agent) else {
        return Action::Note("not attached yet; the draft is kept".into());
    };
    let (name, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let Some(cmd) = state.commands.iter().find(|c| c.name == name) else {
        return Action::Note(format!(
            "this session has no /{name}; //{line} sends it as text, :help lists client commands"
        ));
    };
    if cmd.args == CommandArgs::None && !args.trim().is_empty() {
        return Action::Note(format!("/{name} takes no arguments"));
    }
    Action::Send {
        what: format!("/{name}"),
        op: Op::Command {
            agent: agent.id.clone(),
            line: line.to_owned(),
        },
    }
}

fn client_op(line: &str, state: Option<&State>, agent: Option<&Agent>) -> Action {
    let (name, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let args = args.trim();
    match name {
        "detach" | "q" => Action::Detach,
        "help" | "h" => Action::Note(HELP.into()),
        "agent" => {
            let agents = state.map(|s| s.agents.as_slice()).unwrap_or_default();
            let found: Vec<_> = agents
                .iter()
                .filter(|a| a.id == args || a.name == args)
                .collect();
            match found.as_slice() {
                [one] => Action::Note(format!("{VIEW}{}", one.id)),
                [] => Action::Note(format!(
                    "no agent {args:?}; agents: {}",
                    agents
                        .iter()
                        .map(|a| a.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
                _ => Action::Note(format!("{args:?} names several agents; use its id")),
            }
        }
        "invoke" => match (state, agent) {
            (Some(state), Some(agent)) => match state.invoke(&agent.id, args) {
                Ok(op) => Action::Send {
                    what: format!(
                        ":invoke {}",
                        args.split_whitespace().next().unwrap_or_default()
                    ),
                    op,
                },
                Err(why) => Action::Note(why.to_string()),
            },
            _ => Action::Note("not attached yet; the draft is kept".into()),
        },
        "stop" => match agent {
            Some(a) if a.working => Action::Send {
                what: format!("stop {}", a.name),
                op: Op::Stop {
                    agent: a.id.clone(),
                    turn: a.turn.clone(),
                },
            },
            Some(a) => Action::Note(format!("{} is not working", a.name)),
            None => Action::Note("not attached yet".into()),
        },
        "pick" | "close" => {
            let Some(picker) = open_picker(state, agent) else {
                return Action::Note("no picker is open".into());
            };
            if name == "close" {
                return Action::Send {
                    what: format!("close {}", picker.title),
                    op: Op::ClosePicker {
                        picker: picker.id.clone(),
                        revision: picker.revision,
                    },
                };
            }
            pick(picker, args)
        }
        _ => Action::Note(format!(
            "no client command :{name}; ::{line} sends it as text, :help lists them"
        )),
    }
}

/// A typed result as one line: its `fallback` text when it has one, else
/// compact JSON.
pub fn returned_text(value: &serde_json::Value) -> String {
    match value.get("fallback").and_then(serde_json::Value::as_str) {
        Some(text) => text.to_owned(),
        None => match value {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        },
    }
}

/// The picker the user is answering: the oldest one for the viewed agent,
/// else the oldest open.
pub fn open_picker<'a>(
    state: Option<&'a State>,
    agent: Option<&Agent>,
) -> Option<&'a wire::Picker> {
    let pickers = &state?.pickers;
    pickers
        .iter()
        .find(|p| p.agent.is_some() && p.agent.as_deref() == agent.map(|a| a.id.as_str()))
        .or_else(|| pickers.first())
}

fn pick(picker: &wire::Picker, args: &str) -> Action {
    if picker.truncated {
        return Action::Note("this picker is too large to show; :close it".into());
    }
    let (numbers, text) = match args.split_once(char::is_whitespace) {
        Some((n, t)) if n.split(',').all(|x| x.parse::<usize>().is_ok()) => (n, t.trim()),
        _ if args.split(',').all(|x| x.parse::<usize>().is_ok()) => (args, ""),
        _ => ("", args),
    };
    let mut items = Vec::new();
    for n in numbers.split(',').filter(|n| !n.is_empty()) {
        match n.parse::<usize>() {
            Ok(n) if (1..=picker.items.len()).contains(&n) => items.push(n - 1),
            _ => return Action::Note(format!("no choice {n}; choose 1 to {}", picker.items.len())),
        }
    }
    if items.len() > 1 && !picker.multiple {
        return Action::Note("this picker takes one choice".into());
    }
    if !text.is_empty() && !picker.free_text {
        return Action::Note("this picker takes no typed text".into());
    }
    if items.is_empty() && text.is_empty() {
        return Action::Note("give a choice number, text, or both".into());
    }
    Action::Send {
        what: if picker.secret {
            format!("pick in {}", picker.title)
        } else {
            format!("pick {args} in {}", picker.title)
        },
        op: Op::Pick {
            picker: picker.id.clone(),
            revision: picker.revision,
            items,
            text: (!text.is_empty()).then(|| text.to_owned()),
        },
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::indexing_slicing, clippy::panic)]
    use super::*;
    use rig_session_protocol::{Command, Picker, PickerItem};

    fn agent(id: &str, name: &str, main: bool) -> Agent {
        Agent {
            id: id.into(),
            name: name.into(),
            parent: None,
            main,
            working: false,
            turn: None,
            model: None,
            queued: vec![],
            items: vec![],
            earlier: 0,
            live: None,
        }
    }

    fn state() -> State {
        State {
            agents: vec![agent("a1", "main", true), agent("a2", "helper", false)],
            commands: vec![
                Command {
                    name: "model".into(),
                    help: String::new(),
                    args: CommandArgs::Text,
                },
                Command {
                    name: "new".into(),
                    help: String::new(),
                    args: CommandArgs::None,
                },
            ],
            ..State::default()
        }
    }

    fn client(state: State) -> Client {
        let mut c = Client::new("t".into());
        c.apply(Event::State {
            incarnation: "i".into(),
            seq: 1,
            state,
        });
        c
    }

    fn submit(c: &mut Client, text: &str) -> Action {
        c.draft.set(text);
        let a = c.submit();
        c.local(a)
    }

    #[test]
    fn text_is_always_a_literal_message_to_the_viewed_agent() {
        let mut c = client(state());
        for (typed, sent) in [
            ("hi /model x", "hi /model x"),
            ("//model x", "/model x"),
            ("::q", ":q"),
        ] {
            match submit(&mut c, typed) {
                Action::Send {
                    op:
                        Op::Message {
                            agent,
                            text,
                            literal,
                            ..
                        },
                    ..
                } => assert!(agent == "a1" && text == sent && literal),
                other => panic!("{typed}: {other:?}"),
            }
            assert!(c.draft.is_empty());
        }
    }

    #[test]
    fn slash_runs_only_catalog_commands_and_keeps_refused_drafts() {
        let mut c = client(state());
        assert_eq!(
            submit(&mut c, "/model openai/x"),
            Action::Send {
                what: "/model".into(),
                op: Op::Command {
                    agent: "a1".into(),
                    line: "model openai/x".into()
                }
            }
        );
        for bad in ["/mdoel x", "/new now", ":frobnicate", ":stop", ":pick 1"] {
            assert!(matches!(submit(&mut c, bad), Action::Note(_)), "{bad}");
            assert_eq!(c.draft.text(), bad, "a refused draft is kept");
        }
    }

    #[test]
    fn client_ops_switch_view_and_detach_without_sending() {
        let mut c = client(state());
        assert!(matches!(submit(&mut c, ":agent helper"), Action::Note(_)));
        assert_eq!(c.viewed().unwrap().id, "a2");
        match submit(&mut c, "yo") {
            Action::Send {
                op: Op::Message { agent, .. },
                ..
            } => assert_eq!(agent, "a2"),
            other => panic!("{other:?}"),
        }
        assert_eq!(submit(&mut c, ":detach"), Action::Detach);
        // A vanished agent falls back to the main one.
        let mut s = state();
        s.agents.truncate(1);
        c.apply(Event::State {
            incarnation: "i".into(),
            seq: 2,
            state: s,
        });
        assert_eq!(c.viewed().unwrap().id, "a1");
    }

    #[test]
    fn stop_and_pick_name_what_the_user_saw() {
        let mut s = state();
        s.agents[0].working = true;
        s.agents[0].turn = Some("t7".into());
        let item = |l: &str| PickerItem {
            label: l.into(),
            detail: None,
            more: None,
            checked: false,
            parent: None,
        };
        s.pickers.push(Picker {
            id: "p".into(),
            revision: 4,
            agent: Some("a1".into()),
            title: "Model".into(),
            body: String::new(),
            items: vec![item("x"), item("y")],
            selected: 0,
            free_text: false,
            multiple: false,
            secret: false,
            truncated: false,
        });
        let mut c = client(s);
        assert!(matches!(
            submit(&mut c, ":stop"),
            Action::Send { op: Op::Stop { turn: Some(t), .. }, .. } if t == "t7"
        ));
        assert!(matches!(
            submit(&mut c, ":pick 2"),
            Action::Send { op: Op::Pick { revision: 4, ref items, text: None, .. }, .. } if items == &[1]
        ));
        for bad in [":pick 3", ":pick 1,2", ":pick 1 typed"] {
            assert!(matches!(submit(&mut c, bad), Action::Note(_)), "{bad}");
        }
        assert!(matches!(
            submit(&mut c, ":close"),
            Action::Send {
                op: Op::ClosePicker { revision: 4, .. },
                ..
            }
        ));
    }

    #[test]
    fn outcomes_correlate_by_request_and_stay_bounded() {
        let mut c = client(state());
        for i in 0..10 {
            c.sent(format!("r{i}"), "m".into());
        }
        assert_eq!(c.tracked.len(), TRACKED);
        c.apply(Event::Outcome {
            request: "r9".into(),
            result: Outcome::Completed,
        });
        c.apply(Event::Outcome {
            request: "r0".into(),
            result: Outcome::Completed,
        });
        c.apply(Event::Outcome {
            request: "r8".into(),
            result: Outcome::Unknown,
        });
        let got: Vec<_> = c
            .tracked
            .iter()
            .map(|t| (t.id.as_str(), t.outcome.clone()))
            .collect();
        assert_eq!(got.last().unwrap(), &("r9", Some(Outcome::Completed)));
        assert_eq!(got[got.len() - 2], ("r8", Some(Outcome::Unknown)));
        assert!(got.iter().all(|(id, _)| *id != "r0"));
    }

    #[test]
    fn invoke_names_the_published_revision_only() {
        let mut s = state();
        let op =
            |name: &str, revision, unavailable: Option<&str>| rig_session_protocol::Operation {
                scope: "view".into(),
                name: name.into(),
                help: String::new(),
                revision,
                params: serde_json::json!({}),
                result: serde_json::json!({}),
                unavailable: unavailable.map(Into::into),
            };
        s.operations = vec![op("scroll", 3, None), op("off", 1, Some("no display"))];
        let mut c = client(s);
        assert_eq!(
            submit(&mut c, r#":invoke view/scroll@3 {"rows": 2}"#),
            Action::Send {
                what: ":invoke view/scroll@3".into(),
                op: Op::Invoke {
                    agent: "a1".into(),
                    scope: "view".into(),
                    name: "scroll".into(),
                    revision: 3,
                    params: serde_json::json!({"rows": 2}),
                }
            }
        );
        for bad in [
            ":invoke view/scroll@2",
            ":invoke view/off@1",
            ":invoke view/nope@1",
            ":invoke view/scroll@3 {bad",
            ":invoke scroll",
        ] {
            assert!(matches!(submit(&mut c, bad), Action::Note(_)), "{bad}");
            assert_eq!(c.draft.text(), bad);
        }
        assert_eq!(
            returned_text(&serde_json::json!({"fallback": "ok ✓", "n": 1})),
            "ok ✓"
        );
        assert_eq!(returned_text(&serde_json::json!({"n": 1})), r#"{"n":1}"#);
    }

    #[test]
    fn tab_completes_a_unique_command() {
        let mut c = client(state());
        c.draft.set("/mo");
        c.complete();
        assert_eq!(c.draft.text(), "/model ");
        c.draft.set("/");
        c.complete();
        assert_eq!(c.draft.text(), "/", "ambiguous prefixes stay");
    }
}
