//! `settings.toml`, the one file a user edits, as both the launcher and the
//! agent read it. Its `[plugins]` table holds only the user's changes to
//! rig's built-in plugins ([`BUILT_IN`]): `enable` and `disable` name
//! plugins, `off` names branches of the plugin tree (a crate, such as
//! `rig-tui`, or an area of one, such as `rig-basics/sessions`), and
//! `[[plugins.extra]]` tables add crates that are not rig's. A plugin runs
//! when its own choice is on and no branch holding it is off. The agent is
//! built with exactly the plugins on. Every edit rig makes ([`edit`])
//! keeps the user's comments and layout.
//!
//! ```
//! use rig_harness_protocol::config::{SettingsFile, plugins};
//!
//! let home = SettingsFile::parse(
//!     "settings.toml".into(),
//!     "[plugins]\nenable = [\"rig_basics::budget::BudgetPlugin\"]\n",
//! )?;
//! let chosen = plugins(&home)?;
//! assert!(chosen.on.iter().any(|plugin| plugin == "rig_basics::budget::BudgetPlugin"));
//! # Ok::<(), rig_harness_protocol::config::Error>(())
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::{fmt, io};

use crate::fs;

pub use toml_edit;
use toml_edit::{Array, DocumentMut, Item, TableLike, Value};

/// One of rig's own plugins, as
/// [`built_in_plugins!`](crate::built_in_plugins) lists it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltIn {
    /// Its type's path, such as `rig_tui::TuiPlugin`, which names it.
    pub plugin: &'static str,
    /// The crate it is in.
    pub krate: &'static str,
    /// A short name for people, such as `Terminal view`.
    pub name: &'static str,
    /// Whether it runs unless the user's settings turn it off.
    pub on: bool,
    /// The `target_os` values it builds on; empty for every target.
    pub targets: &'static [&'static str],
    /// What goes when it is left out, for a plugin whose absence takes away
    /// the way back from inside the agent.
    pub essential: Option<&'static str>,
    /// What it adds, which `rig plugin list` and `/plugins` show.
    pub about: &'static str,
}

/// The area of the plugin `plugin` within its crate: the module under the
/// crate's root in its type path, `sessions` for
/// `rig_basics::sessions::forks::ForksPlugin`. A plugin at the root has
/// none. The branch `<crate>/<area>` holds every plugin of the area.
pub fn area(plugin: &str) -> Option<&str> {
    let mut segments = plugin.split("::").skip(1);
    let area = segments.next()?;
    segments.next().map(|_| area)
}

/// Whether the branch `branch` holds the plugin `plugin` of the crate
/// `krate`: it names the crate, or the crate and the plugin's [`area`].
pub fn holds(branch: &str, krate: &str, plugin: &str) -> bool {
    match branch.split_once('/') {
        None => branch == krate,
        Some((of, inner)) => of == krate && area(plugin) == Some(inner),
    }
}

/// `items` in the plugin tree's order: each crate where its first plugin
/// is, in it each area where its first plugin is, and otherwise in their
/// order. `place` gives an item's crate and type path.
pub fn tree_order<T>(items: Vec<T>, place: impl Fn(&T) -> (&str, &str)) -> Vec<T> {
    let mut crates = HashMap::new();
    let mut areas = HashMap::new();
    let keys: Vec<_> = items
        .iter()
        .enumerate()
        .map(|(at, item)| {
            let (krate, plugin) = place(item);
            let first = *crates.entry(krate).or_insert(at);
            let within = area(plugin).map_or(at, |area| *areas.entry((krate, area)).or_insert(at));
            (first, within)
        })
        .collect();
    let mut keyed: Vec<((usize, usize), T)> = keys.into_iter().zip(items).collect();
    keyed.sort_by_key(|(key, _)| *key);
    keyed.into_iter().map(|(_, item)| item).collect()
}

impl BuiltIn {
    /// Whether it builds on the target this was compiled for.
    pub fn available(&self) -> bool {
        self.targets.is_empty() || self.targets.contains(&std::env::consts::OS)
    }
}

fn check_target(builtin: Option<&BuiltIn>) -> Result<(), Error> {
    if let Some(it) = builtin.filter(|it| !it.available()) {
        return Err(Error::Unavailable {
            plugin: it.plugin.to_owned(),
            targets: it.targets,
        });
    }
    Ok(())
}

/// Calls the macro `$then` with every one of rig's own plugins, in the
/// order the agent adds them: whether it is on by default, its type, its
/// crate, its short name, the `target_os` values it builds
/// on (none for every one), what goes without it when that takes away the
/// way back, and what it adds.
/// [`BUILT_IN`] is made from it, and so is a test's list of the defaults,
/// so there is one list.
#[macro_export]
macro_rules! built_in_plugins {
    ($then:ident) => {
        $then! {
            on rig_basics::prompt::DefaultPromptPlugin, "rig-basics",
                "System prompt", [], None,
                "rig's own system prompt: one fixed text, so the prompt cache keeps it.";
            on rig_basics::agents_md::AgentsMdPlugin, "rig-basics",
                "AGENTS.md files", [], None,
                "The AGENTS.md files of the working directory and the directories above it up to \
the repository root, and RIG_HOME/AGENTS.md, in the system prompt.";
            on rig_basics::skills::SkillsPlugin, "rig-basics", "Skills", [], None,
                "Skills: each SKILL.md in .rig/skills and .agents/skills (up to the repository \
root), RIG_HOME/skills and ~/.agents/skills, listed in the system prompt for the \
model to read, and /skill:<name>.";
            on rig_basics::models::ModelsPlugin, "rig-basics", "Model picker", [], None,
                "/model, /effort and the model picker.";
            on rig_basics::login::LoginPlugin, "rig-basics", "Sign-in", [], None,
                "/login and /logout: the ChatGPT plan, and providers' API keys; the keys saved \
with /login, which it loads at start; [login] app_name in settings.toml names the \
app the sign-in pages return to.";
            on rig_basics::models::defaults::DefaultsPlugin, "rig-basics",
                "Model defaults", [], None,
                "The model and reasoning a new session starts with: [model] in settings.toml, \
which the last choice rewrites.";
            on rig_basics::sessions::SessionsPlugin, "rig-basics", "Sessions", [], None,
                "/new, /resume and /name, and the listing of this session that /resume in \
other windows reads.";
            off rig_basics::agent_picker::AgentPickerPlugin, "rig-basics",
                "Agent picker", [], None,
                "/agents: this session's agents (forks, subagents), to show one. Forks and \
Subagents add it.";
            off rig_basics::sessions::forks::ForksPlugin, "rig-basics",
                "Forks and rewind", [], None,
                "/tree (browse branches and /tree label), rewind (Alt+Up to an earlier message \
of yours, then Enter), and /fork (extract an independent session). Adds the agent \
picker.";
            on rig_basics::compaction::CompactionPlugin, "rig-basics",
                "Compaction", [], None,
                "Summarizing a conversation near the context window, and /compact.";
            on rig_basics::telemetry::usage::UsagePlugin, "rig-basics", "Usage", [], None,
                "What model calls cost, and /usage.";
            off rig_plugins::traffic::TrafficPlugin, "rig-plugins", "Traffic log", [], None,
                "Records nothing until --traffic-log or [traffic] log = true; then provider HTTP \
in traffic.jsonl.";
            on rig_basics::activity::ActivityPlugin, "rig-basics", "Activity", [], None,
                "What the agent is doing, in the status line: writing, running tools or the \
question it waits on.";
            on rig_basics::activity::animation::WorkingAnimationPlugin, "rig-basics",
                "Working animation", [], None,
                "The bars before what the agent is doing in the status line, moving while it \
works, and the pulse of rig's mark in the welcome; [activity] animate = false in \
settings.toml keeps them still. Off, the status has no bars and the mark is still.";
            on rig_basics::coding_tools::ReadTool, "rig-basics", "Read tool", [], None,
                "The read tool.";
            on rig_basics::coding_tools::EditTool, "rig-basics", "Edit tool", [], None,
                "The edit tool.";
            on rig_basics::coding_tools::WriteTool, "rig-basics", "Write tool", [], None,
                "The write tool.";
            on rig_basics::coding_tools::ShellTool, "rig-basics", "Shell tool", [], None,
                "The shell tool.";
            on rig_basics::coding_tools::AttachPlugin, "rig-basics",
                "@file attachments", [], None,
                "Files named as @path in what the user types go with the message.";
            off rig_basics::redact::RedactPlugin, "rig-basics",
                "Secret redaction", [], None,
                "API keys, tokens and private keys become placeholders (\u{2039}SECRET_1\u{203a}) \
where they come in, so the model, logs and views never see them; a tool call \
naming one runs with the real value. Without it nothing is redacted.";
            off rig_basics::coding_tools::remote::RemoteHostsPlugin, "rig-basics",
                "Remote hosts", [], None,
                "Paths written HOST:PATH reach the hosts [remote.hosts] in settings.toml names \
(ssh, koh exec, ...); nothing without hosts.";
            off rig_basics::approval::ApprovalPlugin, "rig-basics", "Approvals", [], None,
                "One question for every effect a plugin wants approved; nothing asks by default. \
SubagentsPlugin adds it.";
            off rig_basics::preview::PreviewPlugin, "rig-basics",
                "Change preview", [], None,
                "What a tool call would change on disk, before it runs, for gates that ask \
(Preview).";
            on rig_basics::reload::ReloadPlugin, "rig-basics", "Reload", [],
                Some("/reload, so a change applies only when rig starts again"),
                "/reload, which rebuilds the agent when the plugins settings.toml turns on or a \
plugin crate changed, and restarts it. Without it the agent runs as it started.";
            on rig_basics::reload::update::UpdatePlugin, "rig-basics", "Update", [], None,
                "/update, which reinstalls rig with cargo, builds the agent with it and restarts \
on the same session. `rig update` in a shell works without it.";
            on rig_basics::reload::plugins::PluginsPlugin, "rig-basics",
                "Plugins picker", [],
                Some("/plugins itself"),
                "/plugins: every plugin, on and off, to turn on and off; leaving with changes \
asks whether to rebuild the agent now or at the next start.";
            on rig_basics::BasicCommandsPlugin, "rig-basics", "Help and quit", [], None,
                "/help and /quit.";
            on rig_basics::welcome::WelcomePlugin, "rig-basics", "Welcome", [], None,
                "The welcome at the top of the transcript: rig's mark, its version, the model and \
the project's directory. Never sent to the model.";
            off rig_plugins::inspect::InspectPlugin, "rig-plugins", "Inspect tool", [], None,
                "The inspect tool, with which the agent reads its own running world through Bevy \
Remote.";
            on rig_basics::print::PrintPlugin, "rig-basics", "Print mode", [], None,
                "-p and --json: answers one prompt, or what is piped in, and drives the agent with \
JSON lines on stdin and stdout; the front of every run that is not on an \
interactive terminal.";
            on rig_tui::TuiPlugin, "rig-tui", "Terminal view", [],
                Some("the terminal view, leaving only -p and piped prompts"),
                "The terminal view, the front of a run on an interactive terminal. Without it the \
agent answers -p or what is piped in, and says so when started on a terminal.";
            off rig_tui::WindowPlugin, "rig-tui", "Window view", ["linux", "macos"], None,
                "The terminal view in a window of its own: the same screen, keys and plugins. \
With it, `rig` on a terminal of a graphical desktop opens the window, `rig --window` \
opens it without a terminal, and `rig --terminal` stays in the terminal. Needs the \
terminal view. Any rig-computer-use plugin also builds the window and GPU stack.";
            on rig_tui::status::StatusLinePlugin, "rig-tui", "Status line", [], None,
                "The status line under the input: the model, what the agent is doing, what the \
session spends. Off, that row stays empty. [status] hide in settings.toml names the \
parts it leaves out, such as [\"cost\", \"cache\"].";
            on rig_tui::hints::KeyHintsPlugin, "rig-tui", "Key hints", [], None,
                "The keys an empty input lists over its text: Enter sends, / commands, @ files \
and the rest, or while a turn runs, Enter steers and Esc stops. Off, that row is empty; \
the keys out of a question, a panel or an earlier prompt still show.";
            on rig_tui::title::TerminalTitlePlugin, "rig-tui", "Terminal title", [], None,
                "The terminal's title (rig · working, needs you, error or idle) and the prompt \
marks around each turn that let a terminal jump between prompts; [title] \
mark_nonce_env names the variable holding the shell's mark nonce.";
            on rig_tui::sticky::StickyPromptPlugin, "rig-tui", "Sticky prompt", [], None,
                "Pins the most recent user message scrolled above the top of the transcript \
over its top row, and hides it whenever that message is visible on screen.";
            off rig_plugins::fold::FoldPlugin, "rig-plugins", "Folded output", [], None,
                "Folded tool output in the terminal view: a finished call shows its first and last \
lines, and Ctrl+O ([fold] key) shows the selected call, or every call, whole. Off, \
every call is drawn whole.";
            on rig_basics::multiplexer::MultiplexerPlugin, "rig-basics", "Agent bar", [], None,
                "Several agents side by side: the bar that numbers them, Ctrl+B for what can be \
done with them, and /agent.";
            off rig_basics::orchestrator::OrchestratorPlugin, "rig-basics",
                "Agent 33", [], None,
                "Agent 33, the orchestrator: sees and directs every other agent, and runs any \
command for you; [orchestrator] model in settings.toml is its model. Adds the agent bar. \
The fox and voice add it.";
            off rig_basics::fast::FastPlugin, "rig-basics", "Fast mode", [], None,
                "/fast: faster answers at a higher price for one agent, on models that offer \
them.";
            off rig_basics::budget::BudgetPlugin, "rig-basics", "Budget", [], None,
                "A budget for what the session spends: [budget] usd and tokens in settings.toml, \
and /budget.";
            on rig_basics::subagents::SubagentsPlugin, "rig-basics", "Subagents", [], None,
                "Subagents: the task, message and wait tools, with which the agent starts other \
agents, messages them and waits on their reports. Adds the agent picker.";
            off rig_basics::telemetry::effect_log::EffectLogPlugin, "rig-basics",
                "Effect log", [], None,
                "The effect log: every model call, tool call and message, as a record in the \
session's effects.jsonl.";
            off rig_basics::telemetry::diagnostics::DiagnosticsPlugin, "rig-basics",
                "Diagnostics", [], None,
                "The warnings and errors the agent logs, kept as data for the inspect tool.";
            off rig_mcp_client::mcp::McpPlugin, "rig-mcp-client", "MCP servers", [], None,
                "MCP servers: those of RIG_HOME/mcp.json and the project's .rig/mcp.json, their \
tools as <server>__<tool>, and /mcp.";
            // Off: rig trusts a project's MCP servers as it trusts its other files.
            off rig_mcp_client::approval::McpApprovalPlugin, "rig-mcp-client",
                "MCP approval", [], None,
                "With McpPlugin on, asks before a server of the project's .rig/mcp.json starts, \
and again once its entry changes: /mcp approve and /mcp deny.";
            off rig_mcp_client::acp::AcpPlugin, "rig-mcp-client", "Editor protocol (ACP)", [], None,
                "ACP: `rig acp` serves the Agent Client Protocol on stdin and stdout, so an editor \
such as Zed uses rig, each session in a process of its own, with the MCP servers \
the editor names, and /mcp.";
            off rig_linear::linear::LinearPlugin, "rig-linear", "Linear agent session", [], None,
                "Linear: with a token and --linear-issue or --linear-session, shows the run on \
the issue as an agent session (its plan, notes, tool calls and result), with the \
report_outcome tool. Without both it sends nothing.";
            off rig_linear::devlog::DevlogPlugin, "rig-linear", "Cross-session devlog", [], None,
                "Devlog: persists devlog.md and state.json under an out-of-band Git ref \
(refs/rig/devlog/<ISSUE> by default) with uncommitted WIP commits on sibling -wip refs, \
restoring them on resume and syncing SessionPlan.";
            off rig_bridge::BridgePlugin, "rig-bridge", "rig-bridge",
                ["linux", "macos"], None,
                "Bridge: `claude-code/*`, `grok-build/*`, `antigravity/*`, `codex/*`, `muse/*` \
and `copilot-cli/*` models answered by the `claude`, `grok`, `agy`, `codex`, `muse` and `copilot` \
programs with their own sign-ins, each run for inference alone: none of its tools, instructions \
or memory, and rig's tools over MCP.";
            on rig_plugins::watch::WatchPlugin, "rig-plugins", "Waits", [], None,
                "The watch tool and /watch: the agent waits for anything a command can ask, such as \
a CI run, a deploy or a file, and is woken with a message when it happens.";
            off rig_db_sessions::DbSessionsPlugin, "rig-db-sessions", "Database sessions",
                [], None,
                "Sessions kept in a SQLite file or a Postgres database, named with --session-db or \
[db_sessions] in settings.toml (a password only through a secret, PGPASSWORD or ~/.pgpass). \
Nothing changes until one is named.";
            off rig_computer_use::VirtualDesktopPlugin,
                "rig-computer-use", "Virtual desktop", ["linux"], None,
                "A virtual desktop for each agent: the virtual_desktop tool, with which it opens \
and uses GUI programs and browsers apart from your own screen, live beside the terminal in rig \
--window, and /virtual-desktop, which hides or shows it.";
            off rig_computer_use::ComputerPlugin,
                "rig-computer-use", "Your computer", ["linux", "macos"], None,
                "The user's own computer: the computer tool, with which one agent at a time sees \
their screen and uses their mouse, keyboard, windows and sign-ins, until they touch the mouse or \
keyboard. A small fox in the corner shows it.";
            off rig_computer_use::FoxPlugin,
                "rig-computer-use", "The fox", ["linux", "macos"], None,
                "A small fox on your desktop for agent 33, the orchestrator: click her in any application to \
write it one line, sent with the window you were in, and its answer shows beside her. Needs \
the terminal view, and draws with the GPU. Adds agent 33.";
            off rig_node::RigNodePlugin, "rig-node", "Your other machines",
                ["linux", "macos"], None,
                "Your other machines: pair them with `rig node invite` and `rig node pair`, and read, \
write to and stop the agents of this one from any of them. `rig node start` keeps the agents going \
with no window open, and `rig node open` shows all of them in a tab of your browser.";
        }
    };
}

/// [`BUILT_IN`] from [`built_in_plugins!`](crate::built_in_plugins).
macro_rules! built_in_table {
    ($($state:ident $first:ident $(:: $rest:ident)*, $krate:literal, $name:literal,
        [$($os:literal),*], $essential:expr, $about:literal;)*) => {
        /// Every one of rig's own plugins, in the order the agent adds them.
        pub const BUILT_IN: &[BuiltIn] = &[$(BuiltIn {
            plugin: concat!(stringify!($first) $(, "::", stringify!($rest))*),
            krate: $krate,
            name: $name,
            on: built_in_table!(@on $state),
            targets: &[$($os),*],
            essential: $essential,
            about: $about,
        }),*];
    };
    (@on on) => { true };
    (@on off) => { false };
}

built_in_plugins!(built_in_table);

/// The built-in plugin `plugin` names.
pub fn built_in(plugin: &str) -> Option<&'static BuiltIn> {
    BUILT_IN.iter().find(|built_in| built_in.plugin == plugin)
}

/// What goes when the plugin `plugin` is left out, if its absence takes
/// away the way back from inside the agent: `rig plugin disable`, `rig
/// plugin list` and `/plugins` warn on it. `rig plugin enable` from a shell
/// always brings one back.
pub fn essential(plugin: &str) -> Option<&'static str> {
    built_in(plugin).and_then(|built_in| built_in.essential)
}

/// A plugin crate that is not rig's: one `[[plugins.extra]]` table of the
/// home's `settings.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extra {
    /// The plugin type's path, starting with its crate, such as
    /// `my_plugin::MyPlugin`.
    pub plugin: String,
    /// The crate it is in.
    pub krate: String,
    /// Where the crate comes from.
    pub source: Source,
}

/// Where an [`Extra`] crate comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// A local directory, made absolute against the directory of the
    /// settings file.
    Path(PathBuf),
    /// A git repository, optionally at a branch or revision.
    Git {
        /// The repository URL.
        url: String,
        branch: Option<String>,
        /// The revision.
        rev: Option<String>,
    },
    /// A crates.io version requirement.
    Version(String),
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Path(path) => write!(f, "path {}", path.display()),
            Self::Git { url, branch, rev } => {
                write!(f, "git {url}")?;
                if let Some(branch) = branch {
                    write!(f, ", branch {branch}")?;
                }
                if let Some(rev) = rev {
                    write!(f, ", rev {rev}")?;
                }
                Ok(())
            }
            Self::Version(version) => write!(f, "version {version}"),
        }
    }
}

/// Why the settings could not be read, chosen from or written. Each names
/// what it is about, so its text is what the user is told.
#[derive(Debug)]
pub enum Error {
    /// A file that could not be read or written: which, at which step, and
    /// why, as [`crate::fs`] says.
    Io(io::Error),
    /// A file that is not TOML, at the line and column of its first error.
    NotToml {
        /// The file.
        path: PathBuf,
        /// The line and column, when known.
        at: Option<(usize, usize)>,
        /// What the parser said.
        message: String,
    },
    /// A table of a file that does not read as it must, and why.
    Table {
        /// The file.
        path: PathBuf,
        /// The table, such as `plugins`.
        table: String,
        /// What is wrong with it.
        problem: String,
    },
    /// A plugin that is neither rig's nor an extra of the file, or a
    /// branch that holds none.
    Unknown(String),
    /// A plugin turned on that does not build on this target.
    Unavailable {
        plugin: String,
        /// The `target_os` values it builds on.
        targets: &'static [&'static str],
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(failure) => failure.fmt(f),
            Self::NotToml { path, at, message } => {
                write!(f, "{}: not TOML", path.display())?;
                if let Some((line, column)) = at {
                    write!(f, " at line {line}, column {column}")?;
                }
                write!(f, ": {message}")
            }
            Self::Table {
                path,
                table,
                problem,
            } => write!(f, "{} [{table}]: {problem}", path.display()),
            Self::Unknown(plugin) => match renamed(plugin) {
                Some(now) => write!(f, "`{plugin}` is now `{now}`"),
                None => write!(
                    f,
                    "no plugin or branch `{plugin}`; `rig plugin list` shows them, and \
                     `rig plugin add` adds another crate's"
                ),
            },
            Self::Unavailable { plugin, targets } => write!(
                f,
                "`{plugin}` does not build on {}; it builds on {} only",
                std::env::consts::OS,
                targets.join(" and ")
            ),
        }
    }
}

/// [`Error::Io`] shows its failure as its own text, so its source is that
/// failure's.
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(failure) => failure.source(),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(failure: io::Error) -> Self {
        Self::Io(failure)
    }
}

/// A settings file as read: where it is and what it holds, empty when it
/// does not exist.
#[derive(Clone, Debug)]
pub struct SettingsFile {
    /// Its path, which every problem with it names.
    pub path: PathBuf,
    /// Its contents.
    pub document: DocumentMut,
}

impl SettingsFile {
    /// The file at `path`; empty when it does not exist.
    ///
    /// # Errors
    ///
    /// When it cannot be read or is not TOML, naming the file, and the line
    /// and column of the first error.
    pub fn read(path: &Path) -> Result<Self, Error> {
        match fs::optional(fs::read_to_string(path))? {
            Some(text) => Self::parse(path.to_path_buf(), &text),
            None => Ok(Self {
                path: path.to_path_buf(),
                document: DocumentMut::new(),
            }),
        }
    }

    /// `text` as the file at `path`.
    ///
    /// # Errors
    ///
    /// When it is not TOML, naming `path`, and the line and column of the
    /// first error.
    pub fn parse(path: PathBuf, text: &str) -> Result<Self, Error> {
        match text.parse::<DocumentMut>() {
            Ok(document) => Ok(Self { path, document }),
            Err(failure) => {
                // toml's own text draws the line in several; a refusal is one.
                let at = (failure.span())
                    .and_then(|span| text.get(..span.start))
                    .map(|before| {
                        let line = before.matches('\n').count() + 1;
                        let column = before
                            .rsplit('\n')
                            .next()
                            .map_or(0, |it| it.chars().count())
                            + 1;
                        (line, column)
                    });
                let message = failure.message().trim_end().to_owned();
                Err(Error::NotToml { path, at, message })
            }
        }
    }

    /// Its `[table]` does not read, for `problem`.
    pub fn problem(&self, table: &str, problem: impl Into<String>) -> Error {
        Error::Table {
            path: self.path.clone(),
            table: table.to_owned(),
            problem: problem.into(),
        }
    }

    /// The directory relative paths in it are relative to.
    fn directory(&self) -> &Path {
        self.path.parent().unwrap_or(Path::new("."))
    }
}

/// The plugins the agent is built with: the type paths of those on, rig's
/// in [`BUILT_IN`]'s order and then the extras in theirs, and every extra
/// crate of the file, on or off.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plugins {
    /// The plugins on, in the order the agent adds them.
    pub on: Vec<String>,
    /// The plugins whose own choice is on (rig's default, then `disable`,
    /// then `enable`), whether or not a branch holding them is off, in the
    /// same order.
    pub own: Vec<String>,
    /// The branches `[plugins] off` turns off, as the file lists them.
    pub off: Vec<String>,
    /// Every `[[plugins.extra]]` table of the file.
    pub extra: Vec<Extra>,
}

impl Plugins {
    /// The extras that are on, which the agent is built with.
    pub fn extras_on(&self) -> impl Iterator<Item = &Extra> {
        (self.extra.iter()).filter(|extra| self.on.contains(&extra.plugin))
    }

    /// The crate of the plugin `plugin`, rig's or an extra.
    pub fn krate(&self, plugin: &str) -> Option<&str> {
        catalog(&self.extra).find_map(|(krate, name, _)| (name == plugin).then_some(krate))
    }

    /// The first branch of [`Plugins::off`] that holds `plugin`, which keeps
    /// it off whatever its own choice.
    pub fn off_with(&self, plugin: &str) -> Option<&str> {
        let krate = self.krate(plugin)?;
        (self.off.iter())
            .find(|branch| holds(branch, krate, plugin))
            .map(String::as_str)
    }

    /// The plugins of rig's and the extras that the branch `branch`
    /// holds, in the order the agent adds them; none when it is no branch.
    pub fn held(&self, branch: &str) -> Vec<&str> {
        catalog(&self.extra)
            .filter_map(|(krate, plugin, _)| holds(branch, krate, plugin).then_some(plugin))
            .collect()
    }
}

/// Crate, type path and built-in defaults in registration order. Extras
/// are on by default and have no target restriction.
fn catalog(extras: &[Extra]) -> impl Iterator<Item = (&str, &str, Option<&'static BuiltIn>)> {
    BUILT_IN
        .iter()
        .map(|plugin| (plugin.krate, plugin.plugin, Some(plugin)))
        .chain(
            extras
                .iter()
                .map(|extra| (extra.krate.as_str(), extra.plugin.as_str(), None)),
        )
}

fn is_branch(branch: &str, extras: &[Extra]) -> bool {
    catalog(extras).any(|(krate, plugin, _)| holds(branch, krate, plugin))
}

/// The plugins the home's settings file `home` turns on, over
/// [`BUILT_IN`]'s defaults: its `disable`, then its `enable`, then those
/// its `off` branches hold turned off.
///
/// # Errors
///
/// Naming the file: a `[plugins]` table that does not read, a plugin that
/// is not rig's or an extra, a branch that holds none, one named both on
/// and off, or turning on a plugin that does not build on this target.
pub fn plugins(home: &SettingsFile) -> Result<Plugins, Error> {
    let mut chosen = Plugins::default();
    let choices = choices(home, &mut chosen)?;
    for (krate, name, builtin) in catalog(&chosen.extra) {
        let default = builtin.is_none_or(|it| it.on);
        if !choices.get(name).copied().unwrap_or(default) {
            continue;
        }
        chosen.own.push(name.to_owned());
        if chosen.off.iter().any(|branch| holds(branch, krate, name)) {
            continue;
        }
        check_target(builtin)?;
        chosen.on.push(name.to_owned());
    }
    Ok(chosen)
}

/// The plugins `RIG_HOME/settings.toml` turns on ([`plugins`]).
///
/// # Errors
///
/// As [`plugins`], and when the file cannot be read or is not TOML.
pub fn chosen(home: &crate::Home) -> Result<Plugins, Error> {
    plugins(&SettingsFile::read(&home.settings())?)
}

/// Plugins of rig's that have a new type path, as (old, new): a settings
/// file naming the old one is refused naming the new one.
const RENAMED: &[(&str, &str)] = &[
    ("rig_acp::AcpPlugin", "rig_mcp_client::acp::AcpPlugin"),
    ("rig_fold::FoldPlugin", "rig_plugins::fold::FoldPlugin"),
    (
        "rig_inspect::InspectPlugin",
        "rig_plugins::inspect::InspectPlugin",
    ),
    (
        "rig_linear::LinearPlugin",
        "rig_linear::linear::LinearPlugin",
    ),
    (
        "rig_mcp_client::McpPlugin",
        "rig_mcp_client::mcp::McpPlugin",
    ),
    (
        "rig_traffic::TrafficPlugin",
        "rig_plugins::traffic::TrafficPlugin",
    ),
    ("rig_watch::WatchPlugin", "rig_plugins::watch::WatchPlugin"),
];

/// Plugins that are no longer part of rig.
const REMOVED: &[&str] = &[
    "rig_basics::helpers::HelpersPlugin",
    "rig_steel::SteelPlugin",
];

/// Whether `name` names `plugin`: by its type path, its crate or its branch.
fn names_it(name: &str, plugin: &str) -> bool {
    let krate = krate_of(plugin);
    let branch = area(plugin).map(|area| format!("{krate}/{area}"));
    plugin == name || krate == name || branch.as_deref() == Some(name)
}

/// The crate in the type path `plugin`, as Cargo names it.
fn krate_of(plugin: &str) -> String {
    plugin
        .split("::")
        .next()
        .unwrap_or(plugin)
        .replace('_', "-")
}

/// What the plugin or branch `name` of an earlier rig is called now.
fn renamed(name: &str) -> Option<String> {
    let (_, now) = RENAMED.iter().find(|(old, _)| names_it(name, old))?;
    Some(match area(now).filter(|_| !name.contains("::")) {
        Some(area) => format!("{}/{area}", krate_of(now)),
        None => (*now).to_owned(),
    })
}

/// Why the plugin or branch `name` in `list` is refused, when an earlier rig
/// had it: its name now, or that it is gone.
fn outdated(name: &str, list: &str) -> Option<String> {
    if let Some(now) = renamed(name) {
        return Some(format!(
            "`{name}` in `{list}` is now `{now}`: rename it there"
        ));
    }
    REMOVED
        .iter()
        .any(|plugin| names_it(name, plugin))
        .then(|| {
            format!(
                "`{name}` in `{list}` is no longer part of rig: `rig plugin disable {name}` takes \
             it out"
            )
        })
}

/// Reads the branches and extras into `chosen` and borrows the individual
/// overrides from the document until the catalog has been checked.
fn choices<'a>(
    file: &'a SettingsFile,
    chosen: &mut Plugins,
) -> Result<HashMap<&'a str, bool>, Error> {
    let invalid = |problem: String| file.problem("plugins", problem);
    let Some(item) = file.document.get("plugins") else {
        return Ok(HashMap::new());
    };
    let table = item
        .as_table_like()
        .ok_or_else(|| invalid("not a table".into()))?;
    let mut enable = Vec::new();
    let mut disable = Vec::new();
    for (key, value) in table.iter() {
        match key {
            "enable" => enable = names(file, key, value)?,
            "disable" => disable = names(file, key, value)?,
            "off" => {
                let branches = names(file, key, value)?;
                chosen.off = branches.into_iter().map(str::to_owned).collect();
            }
            "extra" => {
                let tables = value.as_array_of_tables().ok_or_else(|| {
                    invalid("`extra` is not a list of [[plugins.extra]] tables".into())
                })?;
                for (index, table) in tables.iter().enumerate() {
                    let extra = extra(table, file.directory(), |why| {
                        invalid(format!("[[plugins.extra]] {}: {why}", index + 1))
                    })?;
                    if chosen
                        .extra
                        .iter()
                        .any(|other| other.plugin == extra.plugin)
                    {
                        return Err(invalid(format!("`{}` is listed twice", extra.plugin)));
                    }
                    if (chosen.extra.iter())
                        .any(|other| other.krate == extra.krate && other.source != extra.source)
                    {
                        return Err(invalid(format!(
                            "`{}` is listed before with another source",
                            extra.krate
                        )));
                    }
                    chosen.extra.push(extra);
                }
            }
            other => {
                return Err(invalid(format!(
                    "unknown key `{other}`; it takes `enable`, `disable`, `off` and `extra`"
                )));
            }
        }
    }
    if let Some(both) = (enable.iter()).find(|plugin| disable.contains(plugin)) {
        return Err(invalid(format!(
            "`{both}` is in both `enable` and `disable`"
        )));
    }
    let mut choices = HashMap::new();
    let mut old = Vec::new();
    for (list, plugins) in [("enable", enable), ("disable", disable)] {
        for plugin in plugins {
            if chosen.krate(plugin).is_some() {
                choices.insert(plugin, list == "enable");
                continue;
            }
            let branch = is_branch(plugin, &chosen.extra);
            if plugin.contains("::")
                && let Some(problem) = outdated(plugin, list)
            {
                old.push(problem);
                continue;
            }
            let fix = format!("`rig plugin disable {plugin}` takes it out");
            let problem = if branch {
                format!(
                    "`{plugin}` in `{list}` is a branch, and branches go in [plugins] off: {fix}"
                )
            } else if list == "enable" && not_extra(plugin).is_none() {
                format!(
                    "unknown plugin `{plugin}` in `{list}`: {fix}, or `rig plugin add {plugin}` \
                     with its crate's source adds it"
                )
            } else {
                format!("unknown plugin `{plugin}` in `{list}`: {fix}")
            };
            return Err(invalid(problem));
        }
    }
    for branch in &chosen.off {
        if !is_branch(branch, &chosen.extra) {
            if let Some(problem) = outdated(branch, "off") {
                old.push(problem);
                continue;
            }
            return Err(invalid(format!(
                "unknown branch `{branch}` in `off`, which holds no plugin: \
                 `rig plugin disable {branch}` takes it out"
            )));
        }
    }
    match old.is_empty() {
        true => Ok(choices),
        false => Err(invalid(old.join("; "))),
    }
}

/// The plugin names of the list `key` of `file`.
fn names<'a>(file: &SettingsFile, key: &str, item: &'a Item) -> Result<Vec<&'a str>, Error> {
    let invalid = |problem| file.problem("plugins", problem);
    let list = item
        .as_array()
        .ok_or_else(|| invalid(format!("`{key}` is not a list of plugin names")))?;
    list.iter()
        .map(|value| {
            value.as_str().ok_or_else(|| {
                invalid(format!(
                    "`{key}` holds `{}`, not a plugin name",
                    value.to_string().trim()
                ))
            })
        })
        .collect()
}

/// The keys an extra plugin's table takes.
const EXTRA_KEYS: [&str; 7] = ["plugin", "crate", "path", "git", "branch", "rev", "version"];

/// One `[[plugins.extra]]` table, refused with `invalid`; a relative `path`
/// is relative to `base`.
fn extra(
    table: &dyn TableLike,
    base: &Path,
    invalid: impl Fn(&str) -> Error,
) -> Result<Extra, Error> {
    let text = |key: &str| {
        table
            .get(key)
            .map(|item| {
                item.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| invalid(&format!("`{key}` is not a string")))
            })
            .transpose()
    };
    let plugin = text("plugin")?.ok_or_else(|| invalid("`plugin` (the type path) is missing"))?;
    if let Some(why) = not_extra(&plugin) {
        return Err(invalid(&why));
    }
    if built_in(&plugin).is_some() {
        return Err(invalid(&format!(
            "`{plugin}` is one of rig's own plugins; name it in `enable` instead"
        )));
    }
    let krate = text("crate")?.ok_or_else(|| invalid("`crate` (the package name) is missing"))?;
    if krate.is_empty()
        || !(krate.chars()).all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(invalid(&format!("`{krate}` is not a crate name")));
    }
    if ["rig-harness", "rig-harness-agent", "bevy"].contains(&krate.as_str()) {
        return Err(invalid(&format!("`{krate}` is part of the agent itself")));
    }
    let (branch, rev) = (text("branch")?, text("rev")?);
    let source = match (text("path")?, text("git")?, text("version")?) {
        (None, Some(url), None) => Source::Git { url, branch, rev },
        _ if branch.is_some() || rev.is_some() => {
            return Err(invalid("`branch` and `rev` only go with `git`"));
        }
        (Some(path), None, None) => {
            let path = base.join(path);
            Source::Path(std::path::absolute(&path).unwrap_or(path))
        }
        (None, None, Some(version)) => Source::Version(version),
        _ => return Err(invalid("set one of `path`, `git` and `version`")),
    };
    if let Some((key, _)) = table.iter().find(|(key, _)| !EXTRA_KEYS.contains(key)) {
        return Err(invalid(&format!("unknown key `{key}`")));
    }
    Ok(Extra {
        plugin,
        krate,
        source,
    })
}

/// Why `plugin` cannot name an extra, which takes a type path with its
/// crate; `None` when it can.
fn not_extra(plugin: &str) -> Option<String> {
    if !is_type_path(plugin) {
        return Some(format!("`{plugin}` is not a Rust type path"));
    }
    (!plugin.contains("::")).then(|| {
        format!(
            "`{plugin}` names no crate: write the crate-qualified type path, such as \
             `{plugin}::MyPlugin`"
        )
    })
}

/// Whether `text` is a Rust type path, such as `my_plugin::MyPlugin`.
fn is_type_path(text: &str) -> bool {
    text.split("::").all(|segment| {
        segment.chars().next().is_some_and(|c| !c.is_ascii_digit())
            && segment
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

/// Turns `plugin` on or off in the `[plugins]` of `document`: it leaves
/// the list of the other state, and joins this one unless that is what it
/// is without the file. A name already in this list stays. Returns whether
/// the document changed.
pub fn set_on(document: &mut DocumentMut, plugin: &str, on: bool, by_default: bool) -> bool {
    let (into, out) = if on {
        ("enable", "disable")
    } else {
        ("disable", "enable")
    };
    let Some(table) = table(document, "plugins") else {
        return false;
    };
    let dropped = drop_name(table, out, plugin);
    if on == by_default {
        return dropped;
    }
    add_name(table, into, plugin) | dropped
}

/// Turns each plugin or branch of `changes`, a name and whether it is on,
/// on or off in `file`, over the file's own choice: a plugin with
/// [`set_on`], a branch by joining or leaving `[plugins] off`, which
/// leaves the own choice of each plugin it holds as it was. Call it in
/// [`edit`]: it changes all of them or, on an error, none. Returns whether
/// the file changed.
///
/// # Errors
///
/// When the file's plugins do not read ([`plugins`]), before or after, a
/// name is neither rig's plugin, an extra of the file nor a branch, or a
/// plugin turned on does not build on this target.
pub fn turn(file: &mut SettingsFile, changes: &[(&str, bool)]) -> Result<bool, Error> {
    let before = plugins(file)?;
    let mut changed = false;
    for &(plugin, on) in changes {
        if let Some((_, _, builtin)) = catalog(&before.extra).find(|(_, name, _)| *name == plugin) {
            if on {
                check_target(builtin)?;
            }
            let default = builtin.is_none_or(|it| it.on);
            changed |= set_on(&mut file.document, plugin, on, default);
        } else if !is_branch(plugin, &before.extra) {
            return Err(Error::Unknown(plugin.to_owned()));
        } else if let Some(table) = table(&mut file.document, "plugins") {
            let update = if on { drop_name } else { add_name };
            changed |= update(table, "off", plugin);
        }
    }
    plugins(file)?;
    Ok(changed)
}

/// Puts `name` at the end of the list `key` of `table`, made when missing,
/// keeping the list's comments. Returns whether it was not there before;
/// false too when `key` is not a list.
pub fn add_name(table: &mut dyn TableLike, key: &str, name: &str) -> bool {
    let list = table
        .entry(key)
        .or_insert_with(|| Item::Value(Value::Array(Array::new())));
    let Some(list) = list.as_array_mut() else {
        return false;
    };
    if list.iter().any(|value| value.as_str() == Some(name)) {
        return false;
    }
    list.push(name);
    true
}

/// Takes the name `name` out of the lists `lists` of `[plugins]` in
/// `document`, read or not: how `rig plugin disable` removes a name that
/// nothing provides, or that a list cannot hold. Returns whether it was in
/// one.
pub fn forget<'a>(
    document: &mut DocumentMut,
    name: &str,
    lists: impl IntoIterator<Item = &'a str>,
) -> bool {
    let Some(table) = (document.get_mut("plugins")).and_then(Item::as_table_like_mut) else {
        return false;
    };
    lists
        .into_iter()
        .fold(false, |dropped, key| drop_name(table, key, name) | dropped)
}

/// Takes `plugin` out of the list `key` of `table`, and the key once it is
/// empty unless a comment goes with it. Returns whether it was there.
pub fn drop_name(table: &mut dyn TableLike, key: &str, plugin: &str) -> bool {
    let Some(list) = table.get_mut(key).and_then(Item::as_array_mut) else {
        return false;
    };
    let mut dropped = false;
    loop {
        let found = list.iter().position(|value| value.as_str() == Some(plugin));
        let Some(index) = found else { break };
        dropped = true;
        // A comment line above the name stays, above what comes next.
        let above = (list.remove(index).decor().prefix())
            .and_then(|prefix| prefix.as_str())
            .filter(|prefix| prefix.contains('#'))
            .map(str::to_owned);
        let Some(above) = above else { continue };
        match list.get_mut(index) {
            Some(next) => {
                let was = next
                    .decor()
                    .prefix()
                    .and_then(|it| it.as_str())
                    .unwrap_or_default();
                let joined = format!("{above}{}", was.trim_start_matches(' '));
                next.decor_mut().set_prefix(joined);
            }
            None => {
                let was = list.trailing().as_str().unwrap_or_default().to_owned();
                list.set_trailing(format!("{above}{was}"));
            }
        }
    }
    let commented = |text: Option<&str>| text.is_some_and(|text| text.contains('#'));
    let quiet = list.is_empty()
        && !commented(list.trailing().as_str())
        && !commented(list.decor().prefix().and_then(|it| it.as_str()))
        && !commented(list.decor().suffix().and_then(|it| it.as_str()));
    let key_quiet = table
        .key(key)
        .is_none_or(|key| !commented(key.leaf_decor().prefix().and_then(|it| it.as_str())));
    if quiet && key_quiet {
        table.remove(key);
    }
    dropped
}

/// The table `key` of `document`, added at its end when missing: after
/// every line of the file, its last comments included.
pub fn table<'a>(document: &'a mut DocumentMut, key: &str) -> Option<&'a mut dyn TableLike> {
    if !document.contains_key(key) {
        let after = document.trailing().as_str().unwrap_or_default().to_owned();
        document.set_trailing("");
        let mut table = toml_edit::Table::new();
        let gap = if after.is_empty() && !document.is_empty() {
            "\n"
        } else {
            ""
        };
        table.decor_mut().set_prefix(format!("{gap}{after}"));
        document.insert(key, Item::Table(table));
    }
    document.get_mut(key).and_then(Item::as_table_like_mut)
}

/// Sets `key` of `table` to the string `value`, keeping the comment on its
/// line. Returns whether it changed.
pub fn set_text(table: &mut dyn TableLike, key: &str, value: &str) -> bool {
    let mut new = Value::from(value);
    match table.get_mut(key) {
        Some(Item::Value(old)) if old.as_str() == Some(value) => false,
        Some(Item::Value(old)) => {
            *new.decor_mut() = old.decor().clone();
            *old = new;
            true
        }
        _ => {
            table.insert(key, Item::Value(new));
            true
        }
    }
}

/// Changes the settings file at `path` with `change`, which says whether it
/// changed anything, keeping every comment and line it does not touch. One
/// edit at a time, under a lock beside the file; the file is read again
/// under it and replaced whole, so a reader never sees half of it. A
/// symlinked file is written where its links lead, made there when missing,
/// and the links stay. The new file is synced before it replaces the old,
/// and the folder after where the system allows it. Nothing is written when
/// `change` fails or changes nothing. Returns whether it wrote.
///
/// # Errors
///
/// When the file does not read as TOML, `change` fails, its links loop, or
/// it cannot be written (a link into a missing folder), naming the file.
pub fn edit<T, E: From<Error>>(
    path: &Path,
    change: impl FnOnce(&mut SettingsFile) -> Result<(bool, T), E>,
) -> Result<(bool, T), E> {
    let target = linked(path)?;
    let (directory, name) = match (target.parent(), target.file_name()) {
        (Some(directory), Some(name)) => (directory, name.to_string_lossy()),
        _ => {
            let what = format!("{}: not a file's path", path.display());
            return Err(Error::Io(io::Error::new(io::ErrorKind::InvalidInput, what)).into());
        }
    };
    // Only the home's own folder is made; a link's folder is the user's.
    if target == path {
        fs::create_dir_all(directory).map_err(Error::Io)?;
    }
    let lock_path = directory.join(format!(".{name}.lock"));
    let lock = crate::lock_file(&lock_path, true).map_err(Error::Io)?;
    lock.lock()
        .map_err(fs::named("lock", &lock_path))
        .map_err(Error::Io)?;
    let mut file = SettingsFile::read(&target)?;
    file.path = path.to_path_buf();
    let (changed, value) = change(&mut file)?;
    if changed {
        fs::replace(&target, file.document.to_string().as_bytes()).map_err(Error::Io)?;
    }
    Ok((changed, value))
}

/// The file that writing `path` lands in: `path`, or where its chain of
/// symlinks ends, each relative link read against its own folder. The target
/// need not exist.
///
/// # Errors
///
/// When a link cannot be read, or the chain is longer than the kernel
/// follows, naming `path`.
pub fn linked(path: &Path) -> Result<PathBuf, Error> {
    // Linux's own limit on links followed in one lookup.
    const LINKS: usize = 40;
    let mut at = path.to_path_buf();
    for _ in 0..=LINKS {
        if !fs::symlink_metadata(&at).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Ok(at);
        }
        let next = fs::read_link(&at)?;
        at = at.parent().unwrap_or(Path::new("")).join(next);
    }
    let what = format!(
        "{}: more than {LINKS} links in a row, or a loop",
        path.display()
    );
    Err(io::Error::new(io::ErrorKind::InvalidInput, what).into())
}

#[cfg(test)]
mod tests;
