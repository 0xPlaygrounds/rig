//! What a harness is to the bridge: a program started once per session that
//! takes prompts and reports what its model says. Each harness module
//! implements [`Harness`] for one program's protocol.

use std::fmt;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use rig_harness::prelude::Processes;
use rig_harness::rig_core::ProviderResponseError;
use rig_harness::rig_core::catalog::ReasoningSupport;
use rig_harness::rig_core::completion::{Effort, FinishReason, ToolDefinition, Usage};
use rig_harness::rig_core::error::{ErrorKind, ErrorReport, ProviderError};
use rig_harness::rig_tools::process::{Process, Spawn};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::sync::{mpsc, oneshot, watch};

use crate::mcp::{Entry, McpHost};

/// Locks `mutex`, recovering the inner value if a thread panicked while holding it.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Every coding-agent vendor bridged by this plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Vendor {
    ClaudeCode,
    GrokBuild,
    Antigravity,
    Codex,
    Muse,
    Copilot,
}

impl Vendor {
    /// Stable catalog vendor name used in `<vendor>/<model>`.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude-code",
            Self::GrokBuild => "grok-build",
            Self::Antigravity => "antigravity",
            Self::Codex => "codex",
            Self::Muse => "muse",
            Self::Copilot => "copilot-cli",
        }
    }

    /// Human-readable display label for `/bridge` output.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::GrokBuild => "Grok Build",
            Self::Antigravity => "Antigravity",
            Self::Codex => "Codex",
            Self::Muse => "Meta AI Muse",
            Self::Copilot => "GitHub Copilot",
        }
    }
}

impl fmt::Display for Vendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A model a harness's program lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Listed {
    /// The model's id.
    pub id: String,
    /// The name it is shown under, if the program gives one.
    pub name: Option<String>,
    /// Its context window in tokens, if the program gives it.
    pub context_window: Option<u32>,
    /// The reasoning efforts the program reports for it.
    pub reasoning: ReasoningSupport,
    /// Whether the program says it can answer faster, at a higher price.
    pub fast: bool,
}

impl Listed {
    /// A model the program gives only the id of: its reasoning is not
    /// reported.
    pub(crate) fn id(id: String) -> Self {
        Self {
            id,
            name: None,
            context_window: None,
            reasoning: ReasoningSupport::Unknown { default: None },
            fast: false,
        }
    }
}

/// Live single-inference context window metrics reported by a harness.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ContextSnapshot {
    /// Tokens currently occupying the model's context window.
    pub used: Option<u64>,
    /// Authoritative context window limit in tokens.
    pub window: Option<u32>,
}

/// One piece of a prompt. Serialized as a content block for ACP and MCP.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub(crate) enum Part {
    /// Text.
    Text { text: String },
    /// An image, base-64 encoded.
    Image {
        /// Its MIME type.
        #[serde(rename = "mimeType")]
        media_type: String,
        /// Its bytes in base 64.
        data: String,
    },
}

impl Part {
    pub(crate) fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }
}

/// Inline prompt formats share text blocks but differ in their image envelopes.
pub(crate) fn blocks(parts: &[Part], image: impl Fn(&str, &str) -> Value) -> Vec<Value> {
    parts
        .iter()
        .map(|part| match part {
            Part::Text { .. } => json!(part),
            Part::Image { media_type, data } => image(media_type, data),
        })
        .collect()
}

/// One prompt sent to a running harness, with its requested reasoning effort.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Prompt {
    pub parts: Vec<Part>,
    pub effort: Option<Effort>,
    /// Whether to answer faster, at a higher price.
    pub fast: bool,
}

/// A user message for the turn a harness is answering, sent while a tool
/// call of that turn is open.
#[derive(Debug)]
pub(crate) struct Steer {
    pub parts: Vec<Part>,
    /// Told once the program holds the message for its running turn, or
    /// why it does not.
    pub taken: oneshot::Sender<Result<(), String>>,
}

/// What Rig answered a tool call with.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Outcome {
    /// Result content parts (text and images).
    pub content: Vec<Part>,
    /// Whether the call failed.
    pub is_error: bool,
}

impl Outcome {
    /// A failed call that says `why`.
    pub(crate) fn error(why: impl Into<String>) -> Self {
        Self {
            content: vec![Part::text(why)],
            is_error: true,
        }
    }
}

/// A tool call a harness made, open until `answer` is sent or dropped.
#[derive(Debug)]
pub(crate) struct Call {
    /// The tool's name, one of the session's.
    pub name: String,
    /// The arguments object.
    pub arguments: serde_json::Map<String, Value>,
    /// Where Rig's result goes.
    pub answer: oneshot::Sender<Outcome>,
}

impl Call {
    /// Queue only a resolved tool name. Keep send failure synchronous for RPC.
    pub(crate) fn send(
        calls: &mpsc::UnboundedSender<Self>,
        name: &str,
        arguments: serde_json::Map<String, Value>,
    ) -> Result<impl Future<Output = Outcome> + use<>, Outcome> {
        let (answer, answered) = oneshot::channel();
        let cancelled = || Outcome::error("The call was cancelled.");
        calls
            .send(Self {
                name: name.to_owned(),
                arguments,
                answer,
            })
            .map_err(|_| cancelled())?;
        Ok(async move { answered.await.unwrap_or_else(|_| cancelled()) })
    }
}

/// How a running harness receives Rig's tools and reports tool calls back.
pub(crate) enum ToolChannel {
    /// Served over Rig's loopback MCP server.
    Mcp {
        entry: Entry,
        calls: mpsc::UnboundedReceiver<Call>,
        relists: bool,
    },
    /// Delivered directly over the harness's own protocol (no loopback MCP server).
    Direct(mpsc::UnboundedReceiver<Call>),
}

impl ToolChannel {
    /// Creates an MCP-backed tool channel.
    pub(crate) fn mcp(entry: Entry, calls: mpsc::UnboundedReceiver<Call>, relists: bool) -> Self {
        Self::Mcp {
            entry,
            calls,
            relists,
        }
    }

    /// Receives the next tool call from the harness.
    pub(crate) async fn recv(&mut self) -> Option<Call> {
        match self {
            Self::Mcp { calls, .. } => calls.recv().await,
            Self::Direct(calls) => match calls.recv().await {
                Some(call) => Some(call),
                // Direct senders live in the harness task, so closing means
                // the harness is exiting and its real result arrives on `events`.
                None => std::future::pending().await,
            },
        }
    }

    /// Drains any buffered tool calls that are no longer waited on.
    pub(crate) fn drain_buffered(&mut self) {
        let calls = match self {
            Self::Mcp { calls, .. } | Self::Direct(calls) => calls,
        };
        while calls.try_recv().is_ok() {}
    }

    /// Whether this channel can reload tools mid-session.
    pub(crate) fn relists(&self) -> bool {
        matches!(self, Self::Mcp { relists: true, .. })
    }

    /// Offers `tools` on a relisting MCP door and returns its relist counter.
    pub(crate) fn retool(&self, tools: Arc<[Arc<ToolDefinition>]>) -> Option<watch::Receiver<u64>> {
        match self {
            Self::Mcp {
                entry,
                relists: true,
                ..
            } => entry.retool(tools),
            Self::Mcp { relists: false, .. } | Self::Direct(_) => None,
        }
    }
}

/// Builds a [`ReasoningSupport::Listed`] with no token budget and `can_disable = false`.
pub(crate) fn listed_reasoning(levels: Vec<Effort>, default: Option<Effort>) -> ReasoningSupport {
    ReasoningSupport::Listed {
        levels,
        budget: None,
        can_disable: false,
        default,
    }
}

/// Parses deduplicated reasoning effort levels from a JSON array of objects
/// carrying `key`, returning [`ReasoningSupport::Unknown`] when empty.
pub(crate) fn parse_reasoning_levels(
    items: Option<&Vec<Value>>,
    key: &str,
    default: Option<Effort>,
) -> ReasoningSupport {
    let mut levels = Vec::new();
    for effort in items
        .into_iter()
        .flatten()
        .filter_map(|item| item.get(key)?.as_str().and_then(parse_effort))
    {
        if !levels.contains(&effort) {
            levels.push(effort);
        }
    }
    if levels.is_empty() {
        ReasoningSupport::Unknown { default }
    } else {
        listed_reasoning(levels, default)
    }
}

/// Parses a lower-case reasoning effort wire word into [`Effort`].
pub(crate) fn parse_effort(word: &str) -> Option<Effort> {
    use Effort::{High, Low, Max, Medium, Minimal, XHigh};
    [Minimal, Low, Medium, High, XHigh, Max]
        .into_iter()
        .find(|effort| effort.as_str() == word)
}

/// Maps `effort` to a harness wire string, clamping `Minimal` to `"low"` and,
/// when `allow_max` is false, `Max` to `"xhigh"`.
pub(crate) const fn effort_wire(effort: Effort, allow_max: bool) -> &'static str {
    match effort {
        Effort::Minimal | Effort::Low => "low",
        Effort::Medium => "medium",
        Effort::High => "high",
        Effort::XHigh => "xhigh",
        Effort::Max if allow_max => "max",
        Effort::Max => "xhigh",
        _ => "high",
    }
}

/// Sums `input` and `output` tokens when both are reported and fit in `u64`.
pub(crate) fn sum_io(input: Option<u64>, output: Option<u64>) -> Option<u64> {
    input?.checked_add(output?)
}

/// The token counters in `counted`, under any name a harness gives them.
/// With `cache_apart` its input counter leaves out the tokens read from and
/// written to the cache, which Rig's holds. `None` when it reports none.
pub(crate) fn parse_usage(counted: &Value, cache_apart: bool) -> Option<Usage> {
    let count = |names: &[&str]| names.iter().find_map(|name| counted.get(*name)?.as_u64());
    let mut usage = Usage::new();
    usage.input_tokens = count(&["inputTokens", "input_tokens"]);
    usage.output_tokens = count(&["outputTokens", "output_tokens"]);
    usage.cached_input_tokens = count(&[
        "cachedReadTokens",
        "cacheReadTokens",
        "cachedInputTokens",
        "cache_read_input_tokens",
    ]);
    usage.cache_creation_input_tokens = count(&[
        "cachedWriteTokens",
        "cacheCreationTokens",
        "cacheWriteInputTokens",
        "cache_creation_input_tokens",
    ]);
    usage.reasoning_tokens = count(&[
        "thoughtTokens",
        "reasoningTokens",
        "reasoningOutputTokens",
        "reasoning_tokens",
    ]);
    usage.total_tokens = count(&["totalTokens", "total_tokens"]);
    let usage = normalized(usage, cache_apart);
    usage.is_reported().then_some(usage)
}

/// Count cached tokens exactly once and prefer a total computed from both sides.
pub(crate) fn normalized(mut usage: Usage, cache_apart: bool) -> Usage {
    if cache_apart {
        let cached = usage.cached_input_tokens.unwrap_or(0);
        let cached = cached.saturating_add(usage.cache_creation_input_tokens.unwrap_or(0));
        usage.input_tokens = usage.input_tokens.map(|fresh| fresh.saturating_add(cached));
    }
    usage.total_tokens = sum_io(usage.input_tokens, usage.output_tokens).or(usage.total_tokens);
    usage
}

/// The lines of a program's output. A byte that is not UTF-8 is replaced,
/// not taken for the output's end.
pub(crate) struct LossyLines<R> {
    reader: BufReader<R>,
    /// The line being read, kept across a cancelled read.
    line: Vec<u8>,
}

impl<R: AsyncRead + Unpin> LossyLines<R> {
    pub(crate) fn new(reader: R) -> Self {
        let (reader, line) = (BufReader::new(reader), Vec::new());
        Self { reader, line }
    }

    /// The next line without its ending, or `None` once the output ended
    /// or cannot be read. Cancel-safe for use in `tokio::select!`.
    pub(crate) async fn next_line(&mut self) -> Option<String> {
        let read = self.reader.read_until(b'\n', &mut self.line).await;
        if read.is_err() || self.line.is_empty() {
            return None;
        }
        let line = String::from_utf8_lossy(&self.line);
        let line = line.strip_suffix('\n').unwrap_or(&line);
        let line = line.strip_suffix('\r').unwrap_or(line).to_owned();
        self.line.clear();
        Some(line)
    }
}

/// The control streams share the prompt numbering used by [`Running::stops`].
pub(crate) struct Controls {
    pub prompts: mpsc::UnboundedReceiver<Prompt>,
    pub steers: mpsc::UnboundedReceiver<Steer>,
    pub stops: mpsc::UnboundedReceiver<u64>,
    turn: u64,
    stopped: u64,
}

impl Controls {
    pub(crate) fn new(
        prompts: mpsc::UnboundedReceiver<Prompt>,
        steers: mpsc::UnboundedReceiver<Steer>,
        stops: mpsc::UnboundedReceiver<u64>,
    ) -> Self {
        Self {
            prompts,
            steers,
            stops,
            turn: 0,
            stopped: 0,
        }
    }

    /// A stop can arrive before its prompt. Send the prompt before cancelling it.
    pub(crate) fn advance(&mut self) -> bool {
        self.turn += 1;
        self.turn <= self.stopped
    }

    /// Remember a stop, but only interrupt the turn it names.
    pub(crate) fn stop(&mut self, number: u64) -> bool {
        self.stopped = self.stopped.max(number);
        number == self.turn
    }
}

/// The harness task's ends of the channels wired into [`Running`].
pub(crate) struct Ends {
    pub controls: Controls,
    pub events: mpsc::UnboundedSender<Event>,
    pub stdin: tokio::process::ChildStdin,
    pub stdout: tokio::process::ChildStdout,
}

/// What a harness reports while it answers a prompt.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Event {
    /// A fragment of the model's answer.
    Text(String),
    /// A fragment of the model's reasoning.
    Reasoning(String),
    /// An inference began. A harness that says so ends each with
    /// [`Event::Usage`].
    Began,
    /// The token counters of one inference.
    Usage(Usage),
    /// One inference with a cumulative counter identifying repeated reports.
    Metered { usage: Usage, total: u64 },
    /// Context window metrics reported at runtime by a harness.
    Context(ContextSnapshot),
    /// Fast mode was asked for and is not on, and why.
    Slow(String),
    /// A native checkpoint changed the harness's replay history.
    Compacted,
    /// The program's own name for the session it saves, with which a
    /// later process [goes on](Launch::resume) from it.
    Saved(String),
    /// The prompt is answered with its finish reason, or failed, as the
    /// harness's own words, code and status classify it.
    Done(Result<FinishReason, ErrorReport>),
    /// The program did not take the prompt, and why: it is as it was
    /// before the prompt, and takes the next.
    Refused(ErrorReport),
    /// The turn was stopped: the program has the prompt and what it had
    /// answered of it, and takes the next.
    Stopped,
}

/// What a session is started with.
pub(crate) struct Launch<'a> {
    /// The harness's program, with the agent's process rules applied and no
    /// arguments yet.
    pub command: Command,
    /// The session's private directory: the program's working directory,
    /// where the files it is pointed at go, and where what it saves of the
    /// conversation is, if the program lets that be chosen. Empty unless
    /// the session goes on from a saved one.
    pub dir: &'a Path,
    /// The session a process before this one [saved](Event::Saved) in
    /// `dir`, to go on from: the program then has the conversation, and is
    /// sent only what comes next. `None` starts a new session.
    pub resume: Option<&'a str>,
    /// The system prompt.
    pub system: &'a str,
    /// The model's id, as the harness names it.
    pub model: &'a str,
    /// The reasoning effort asked for, if any.
    pub effort: Option<Effort>,
    /// Whether to answer faster, at a higher price.
    pub fast: bool,
    /// Lazy loopback MCP server host for harnesses that reach Rig's tools over MCP.
    pub mcp: &'a McpHost,
    /// Rig's tools for this session.
    pub tools: &'a Arc<[Arc<ToolDefinition>]>,
}

/// A started harness. Dropping it kills the program and everything the
/// program started.
pub(crate) struct Running {
    /// Takes each prompt. The harness answers them in order.
    pub prompts: mpsc::UnboundedSender<Prompt>,
    /// Takes a user message for the turn in progress, which the program
    /// gives its model as one. `None` when the program has no way to.
    pub steers: Option<mpsc::UnboundedSender<Steer>>,
    /// Asks the program to end a turn, its own way: that of the prompt with
    /// this number, counting from 1 in the order the prompts were sent,
    /// and sent before the stop is. The program keeps what it has of the
    /// turn, which ends with [`Event::Stopped`]. A turn that is over is
    /// left alone, and so is every other turn.
    pub stops: mpsc::UnboundedSender<u64>,
    /// What the harness reports. It closes when the program is gone.
    pub events: mpsc::UnboundedReceiver<Event>,
    /// The tool call channel (and optional MCP door) for this session.
    pub tools: ToolChannel,
    /// What keeps the program alive: dropping it kills the program.
    pub _alive: Box<dyn Send>,
}

/// A coding agent's program, driven as a model.
pub(crate) trait Harness: Send + Sync + 'static {
    /// Starts the program for one session, stripped to inference: none of
    /// its own tools, instructions, memory or extensions, and Rig's tools
    /// as its only MCP server. Runs inside the tokio runtime.
    fn start(&self, launch: Launch<'_>) -> Result<Running, String>;

    /// What the model must be told about this program, after Rig's system
    /// prompt: the names it gives Rig's tools, and what else it says that
    /// Rig's prompt does not mean.
    fn note(&self, project: Option<&Path>) -> String;

    /// Whether a session the program saved offers its model, when a new
    /// process goes on from it, the tools that process is given. One whose
    /// saved session keeps the tools it was made with says no: nothing
    /// goes on from it under other tools.
    fn retools_saved(&self) -> bool {
        true
    }

    /// Whether the running program can apply a different reasoning effort or
    /// speed on the next prompt without restarting the session.
    fn changes_effort(&self) -> bool {
        false
    }

    /// Maximum byte size of the first prompt sent to open a new session, when
    /// the underlying CLI silently truncates single prompts past a smaller
    /// ceiling than the model's context window. An opening over this limit is
    /// refused with `CONTEXT_OVERFLOW` before launch so compaction can shrink
    /// the conversation instead of losing the tail and latest user message.
    fn opening_prompt_bytes(&self) -> Option<usize> {
        None
    }
}

/// The note on a program that shows the tool Rig calls `read` as `shown`
/// and, when `scratch` is given, tells the model of a working directory of
/// its own in place of the project's, `scratch`'s when known.
pub(crate) fn note(shown: &str, how: &str, scratch: Option<Option<&Path>>) -> String {
    let mut note = format!(
        "Your tools come from an MCP server named `rig`, so their names carry its prefix: \
         the tool these instructions and the tools' descriptions call `read` is `{shown}` \
         here{how}, and the others likewise."
    );
    if let Some(project) = scratch {
        note.push_str(
            " Ignore any working directory this program reports to you: that is an empty \
             scratch directory, not the project. Never pass that scratch path to Rig's tools; ",
        );
        match project {
            Some(project) => note.push_str(&format!(
                "your actual working directory is `{}`, and relative paths resolve there.",
                project.display()
            )),
            None => note.push_str("use relative paths or paths given in these instructions."),
        }
    }
    note
}

/// Drops `TMPDIR` from `command` when it points inside `cwd`, avoiding
/// startup failures in CLIs (such as `muse`) that forbid a temp root inside
/// their working directory.
pub(crate) fn clear_nested_tmpdir(command: &mut Command, cwd: &Path) {
    if let Some(tmpdir) = std::env::var_os("TMPDIR")
        && Path::new(&tmpdir).starts_with(cwd)
    {
        command.env_remove("TMPDIR");
    }
}

/// Reads a non-empty path from environment variable `var`.
pub(crate) fn env_path(var: &str) -> Option<std::path::PathBuf> {
    std::env::var_os(var)
        .filter(|value| !value.is_empty())
        .map(std::path::PathBuf::from)
}

/// Symlinks `source` to `dest` when `source` names an existing file, so
/// renewed credentials stay shared with the user's own sessions.
pub(crate) fn link_auth(source: Option<std::path::PathBuf>, dest: &Path) -> Result<(), String> {
    let Some(auth) = source.filter(|path| path.is_file()) else {
        return Ok(());
    };
    let _ = std::fs::remove_file(dest);
    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(&auth, dest);
    #[cfg(not(unix))]
    let linked = Err(std::io::Error::other("this platform has no links"));
    linked.map_err(|why| format!("could not reach the sign-in: {why}"))
}

/// A failure the harness reported in words alone, which no code or status
/// classifies.
pub(crate) fn failure(why: impl Into<String>) -> ErrorReport {
    ErrorReport::new(ErrorKind::Provider, why)
}

/// A failure the harness reported, `why`, with the provider's reply it
/// carried: classified as a provider's reply is
/// ([`ProviderResponseError::failure_class`]), with `why` as its message.
pub(crate) fn provider_failure(
    why: impl Into<String>,
    reply: ProviderResponseError,
) -> ErrorReport {
    ErrorReport {
        message: why.into(),
        ..ProviderError::ProviderResponse(reply).report()
    }
}

/// A harness that is not signed in, `why`: rejected credentials, which a
/// new session meets the same way.
pub(crate) fn signed_out(why: impl Into<String>) -> ErrorReport {
    failure(why).with_code("authentication_error")
}

/// Prompt stop reasons shared by Claude Code and ACP after cancellation
/// has been handled by the protocol.
pub(crate) fn stop_reason(reason: Option<&str>) -> Result<FinishReason, ErrorReport> {
    match reason {
        Some("max_tokens") => Ok(FinishReason::Length),
        Some("refusal") => Err(refusal()),
        _ => Ok(FinishReason::Stop),
    }
}

/// The model's refusal to answer the prompt.
pub(crate) fn refusal() -> ErrorReport {
    failure("the model refused to answer").refused()
}

/// Environment variables set on short-lived discovery and usage probes to
/// suppress auto-updaters and offline-stalling version-manager shims.
pub(crate) const PROBE_ENV: &[(&str, &str)] = &[
    ("MISE_OFFLINE", "1"),
    ("MUSE_NO_AUTO_UPDATE", "1"),
    ("GROK_DISABLE_AUTOUPDATER", "1"),
    ("AGY_CLI_DISABLE_AUTO_UPDATE", "1"),
];

/// Runs a short-lived CLI probe with [`PROBE_ENV`] + `extra_env`, clearing any
/// nested `TMPDIR`, and waits up to `timeout` for its captured output.
/// Returns `Err(None)` when the executable cannot be found.
pub(crate) fn run_cli_probe(
    processes: &Processes,
    program: &Path,
    args: &[&str],
    extra_env: &[(&str, &str)],
    cwd: Option<&Path>,
    timeout: Duration,
) -> Result<std::process::Output, Option<&'static str>> {
    if timeout.is_zero() {
        return Err(Some("timed out"));
    }
    let mut command = processes.launcher().command(program);
    command.args(args);
    for (key, value) in PROBE_ENV.iter().chain(extra_env) {
        command.env(key, value);
    }
    if let Some(dir) = cwd.filter(|dir| dir.is_dir()) {
        command.current_dir(dir);
        clear_nested_tmpdir(&mut command, dir);
    } else if let Ok(dir) = std::env::current_dir() {
        clear_nested_tmpdir(&mut command, &dir);
    }
    let process = match Process::start(command, Spawn::default()) {
        Ok(process) => process,
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => return Err(None),
        Err(_) => return Err(Some("failed to run")),
    };
    process
        .output(Some(timeout))
        .map_err(|_| Some("timed out or failed to run"))
}

/// Start the program and connect its pipes and controls to one session task.
/// Report a driver error with the child's stderr tail before closing events.
pub(crate) fn spawn_driver<F>(
    name: Option<&'static str>,
    mut command: Command,
    tools: ToolChannel,
    run: impl FnOnce(Ends) -> F,
) -> Result<Running, String>
where
    F: Future<Output = Result<(), ErrorReport>> + Send + 'static,
{
    let program = command.get_program().to_string_lossy().into_owned();
    command
        .env("MISE_OFFLINE", "1")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut process = Process::start_with_stdio(command)
        .map_err(|why| format!("could not start `{program}`: {why}"))?;
    let pipes = (
        process.take_stdin(),
        process.take_stdout(),
        process.take_stderr(),
    );
    let (Some(stdin), Some(stdout), Some(stderr)) = pipes else {
        return Err(format!("`{program}` has no pipes"));
    };
    let pipe_error = |why| format!("`{program}`'s pipes: {why}");
    let stdin = tokio::process::ChildStdin::from_std(stdin).map_err(pipe_error)?;
    let stdout = tokio::process::ChildStdout::from_std(stdout).map_err(pipe_error)?;
    let stderr = Stderr::follow(tokio::process::ChildStderr::from_std(stderr).map_err(pipe_error)?);
    let (prompts, prompted) = mpsc::unbounded_channel();
    let (steers, steered) = mpsc::unbounded_channel();
    let (stops, stopped) = mpsc::unbounded_channel();
    let (events, reported) = mpsc::unbounded_channel();
    let task = run(Ends {
        stdin,
        stdout,
        controls: Controls::new(prompted, steered, stopped),
        events: events.clone(),
    });
    tokio::spawn(async move {
        if let Err(mut why) = task.await {
            if let Some(name) = name {
                why.message = format!("{name}: {}", why.message);
            }
            why.message = stderr.explain(&why.message).await;
            let _ = events.send(Event::Done(Err(why)));
        }
    });
    Ok(Running {
        prompts,
        steers: Some(steers),
        stops,
        events: reported,
        tools,
        _alive: Box::new(process),
    })
}

/// How long a harness has to finish its startup handshake (`initialize`,
/// session creation, model selection, and where applicable MCP readiness).
pub(crate) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);

/// How much of a program's stderr is kept to explain its exit.
const KEPT: usize = 2048;

/// Grace period for the stderr reader to finish draining after stdout closes
/// on an early child exit, so startup errors report stderr instead of EOF.
const STDERR_DRAIN: Duration = Duration::from_millis(100);

/// The end of what a program wrote to stderr so far.
struct Stderr {
    tail: Arc<Mutex<String>>,
    done: tokio::task::JoinHandle<()>,
}

impl Stderr {
    /// Reads `stderr` to its end on the tokio runtime, keeping its last
    /// lines, so the program never blocks on a full pipe.
    fn follow(stderr: tokio::process::ChildStderr) -> Self {
        let tail = Arc::new(Mutex::new(String::new()));
        let shared = tail.clone();
        let done = tokio::spawn(async move {
            let mut lines = LossyLines::new(stderr);
            while let Some(line) = lines.next_line().await {
                let mut tail = lock(&shared);
                tail.push_str(&line);
                tail.push('\n');
                let cut = tail.ceil_char_boundary(tail.len().saturating_sub(KEPT));
                tail.drain(..cut);
            }
        });
        Self { tail, done }
    }

    /// `what`, followed by what the program last said, if anything. Waits
    /// briefly for the stderr pipe to drain when the child just exited.
    async fn explain(self, what: &str) -> String {
        let _ = tokio::time::timeout(STDERR_DRAIN, self.done).await;
        let tail = lock(&self.tail);
        match tail.trim() {
            "" => what.to_owned(),
            said => format!("{what}: {said}"),
        }
    }
}

#[cfg(test)]
mod tests;
