//! What the plugin, the shell and the page say to each other. The plugin and
//! the shell each write one JSON value per line. The shell reads this file
//! too, so it depends on nothing but serde.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// What the plugin tells the shell.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToShell {
    /// Load the interface in `dir` out of sight. It takes the window once it
    /// was ready and took its first messages.
    Show { version: u64, dir: PathBuf },
    /// `messages`, a JSON array of [`Message`]s, for the page of `version`.
    Page { version: u64, messages: String },
}

/// What the shell tells the plugin. Only [`Page`](Self::Page) carries what
/// a page wrote.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FromShell {
    /// The page of `version` listens.
    Ready { version: u64 },
    /// The page took what it was last sent.
    Took { version: u64 },
    /// The page has the window.
    Shown { version: u64 },
    /// The page does not work. A `stuck` one runs a script that does not
    /// end, so only a new shell helps.
    Failed {
        version: u64,
        why: String,
        stuck: bool,
    },
    /// The page in the window reported an error and goes on.
    Fault { version: u64, why: String },
    /// The page in the window asks for an action.
    Page {
        version: u64,
        action: serde_json::Value,
    },
    /// The user closed the window.
    Closed,
    /// How a rehearsal went, and `why` it failed if it did.
    Rehearsed { why: Option<String> },
}

/// What a page may ask of Rig.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    /// Send `text` to the agent as the user's message, never as a command.
    Prompt { agent: String, text: String },
    /// Show the agent.
    Show { agent: String },
    /// Stop the agent's turn.
    Stop { agent: String },
    /// Keep the unsent text, for the page that comes after this one.
    Draft { text: String },
}

/// What a page is told.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum Message {
    /// First, once: what the user had not sent yet.
    Hello { draft: String },
    /// Every agent, whenever any of it changed.
    Agents {
        shown: Option<String>,
        agents: Vec<Agent>,
    },
    /// The conversation of the agent shown: `items` in place of everything
    /// from item `at` on.
    Items {
        agent: String,
        at: usize,
        items: Vec<Item>,
    },
    /// The reply being written, after what came before or, if `fresh`, in
    /// its place.
    Live {
        fresh: bool,
        thought: String,
        text: String,
        tools: Vec<String>,
    },
    /// Something for the user to know.
    Notice { level: Level, text: String },
}

/// An agent as a page lists it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Agent {
    pub id: String,
    pub name: String,
    pub parent: Option<String>,
    pub model: Option<String>,
    pub status: String,
    pub busy: bool,
}

/// One part of a conversation.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "k", rename_all = "snake_case")]
pub enum Item {
    /// A message to the agent, `from` someone other than the user if set.
    User { text: String, from: Option<String> },
    /// The agent's answer, in Markdown.
    Text { text: String },
    /// Its reasoning.
    Thought { text: String },
    /// A tool call, and its `output` once it has one.
    Tool {
        name: String,
        args: String,
        output: Option<String>,
        failed: bool,
    },
}

/// How much a notice matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Info,
    Warn,
    Error,
}
