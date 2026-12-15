//! The `shell` tool.

use std::collections::VecDeque;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rig_core::completion::ToolAnnotations;
use rig_core::tool::{
    ExitStatus, KeptEnd, OutputCut, Tool, ToolContext, ToolExecutionError, args_schema,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::process::{Ended, Launcher, OutputLine, Process, Spawn};
use crate::workspace::{Local, Workspace};
use crate::{
    Excerpt, LineFilter, Live, MAX_LINE_CHARS, OutputLimit, Source, Spill, blocking, shell_path,
};

/// Runs a command with `sh -c` in its own session and process group, in its
/// [`Workspace`], as its [`Launcher`] starts processes. Its stdout and
/// stderr come back interleaved line by line, as each line ends, without
/// terminal escape sequences such as colours; output past the
/// [`OutputLimit`] keeps its first and last lines and the first and last
/// errors and failures from between. Publishes how the
/// command ended ([`ExitStatus`]) beside its output, and how the output was
/// cut ([`OutputCut`]) when it was, and reports the output
/// as it comes to its [`Live`], if it has one. Each line goes through its
/// [`LineFilter`], if it has one, before anything else sees it.
#[derive(Clone, Debug)]
pub struct Shell {
    /// Where the command runs.
    pub workspace: Arc<dyn Workspace>,
    /// How the command is started: a wrapper, a directory, its variables.
    pub launcher: Launcher,
    /// Where each piece of output is reported as it comes, before the
    /// command ends.
    pub live: Option<Live>,
    /// What each line of output goes through before it is reported,
    /// spilled or kept. A plugin that builds its own shell for a call carries
    /// over the call's (`CallPlace::filter`), such as a redaction plugin's.
    pub filter: Option<LineFilter>,
    /// Where output that is cut is kept whole, named in the cut output.
    pub spill: Option<Spill>,
    /// How much of the output the result keeps; `None` keeps all of it,
    /// for a host that cuts output itself. While the command runs, only
    /// what it keeps, and each stream's unfinished line, is held in memory.
    pub cut: Option<OutputLimit>,
    /// Whether a `cwd` that resolves outside the launcher's directory is
    /// refused. What the command itself does is not confined: it may still
    /// `cd` anywhere.
    pub confine: bool,
}

impl Default for Shell {
    /// Started on this machine as this process starts it, nothing spilled
    /// or reported live, output cut as [`OutputLimit::default`] cuts it.
    fn default() -> Self {
        Self {
            workspace: Arc::new(Local),
            launcher: Launcher::default(),
            live: None,
            filter: None,
            spill: None,
            cut: Some(OutputLimit::default()),
            confine: false,
        }
    }
}

/// Arguments of [`Shell`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShellArgs {
    /// The command line.
    pub command: String,
    /// Seconds before the command is stopped; none waits until it ends.
    pub timeout_secs: Option<u64>,
    /// The directory to run it in, relative to the working directory;
    /// default the working directory.
    pub cwd: Option<String>,
}

impl ShellArgs {
    /// Run `command` until it ends, in the working directory.
    pub fn new(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            timeout_secs: None,
            cwd: None,
        }
    }

    /// The same arguments, stopping the command after `secs` seconds.
    pub fn timeout_secs(mut self, secs: u64) -> Self {
        self.timeout_secs = Some(secs);
        self
    }

    /// The same arguments, running the command in `dir`.
    pub fn in_dir(mut self, dir: impl Into<String>) -> Self {
        self.cwd = Some(dir.into());
        self
    }
}

/// What a command printed and how it ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShellRun {
    /// Its output, stdout and stderr interleaved line by line in the order
    /// the lines came, as the [`OutputLimit`] keeps it, ending in a line
    /// saying how it ended.
    pub output: String,
    /// How it ended.
    pub status: ExitStatus,
}

impl Shell {
    /// Runs `args` as the tool does, waiting on a thread of its own, and
    /// returns the output and how the command ended. Dropping the future
    /// stops the command's process group at once: `SIGTERM`, then
    /// `SIGKILL` after [`STOP_GRACE`](crate::process::STOP_GRACE).
    pub async fn run(&self, args: ShellArgs) -> Result<ShellRun, ToolExecutionError> {
        self.execute(args).await.map(|(ran, _)| ran)
    }

    /// Runs an executable directly in the launcher's working directory. Arguments
    /// are literal. Uses the same output handling and cancellation as [`Self::run`].
    /// A nonzero exit is reported in the status. Launch and I/O errors fail the call.
    pub async fn run_program(
        &self,
        program: OsString,
        args: Vec<OsString>,
        stdin: Option<Vec<u8>>,
        timeout: Option<Duration>,
    ) -> Result<ShellRun, ToolExecutionError> {
        self.run_with(timeout, Hints::Native, move |shell| {
            shell.start(
                None,
                &program,
                &args,
                Spawn {
                    stdin,
                    ..Spawn::default()
                },
            )
        })
        .await
        .map(|(ran, _)| ran)
    }

    /// [`run`](Self::run), and how its output was cut.
    async fn execute(
        &self,
        args: ShellArgs,
    ) -> Result<(ShellRun, Option<OutputCut>), ToolExecutionError> {
        if args.timeout_secs == Some(0) {
            return Err(ToolExecutionError::invalid_args(
                "timeout_secs must be at least 1; leave it out to wait until the command ends",
            ));
        }
        let timeout = args.timeout_secs.map(Duration::from_secs);
        self.run_with(timeout, Hints::Shell, move |shell| {
            let line = [OsString::from("-c"), args.command.into()];
            shell.start(
                args.cwd.as_deref(),
                OsStr::new("sh"),
                &line,
                Spawn::default(),
            )
        })
        .await
    }

    async fn run_with(
        &self,
        timeout: Option<Duration>,
        hints: Hints,
        start: impl FnOnce(&Self) -> Result<Process, ToolExecutionError> + Send + 'static,
    ) -> Result<(ShellRun, Option<OutputCut>), ToolExecutionError> {
        let shell = self.clone();
        blocking(move || {
            let process = start(&shell)?;
            shell.finish(process, timeout, hints)
        })
        .await
    }
}

impl Tool for Shell {
    const NAME: &'static str = "shell";
    type Args = ShellArgs;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        let kept = match self.cut {
            Some(cut) => format!(
                "; past {} lines or {} KB, keeps the head, tail, and error lines",
                cut.lines,
                cut.bytes / 1024
            ),
            None => String::new(),
        };
        format!(
            "Run a command with `sh -c` in the working directory (or `cwd`). Each call uses a \
             fresh shell with empty stdin and waits until the command exits; set `timeout_secs` \
             only if it may hang, and do not run never-ending commands such as servers. Returns \
             the exit code with interleaved stdout and stderr{kept}. Do not assume a git \
             repository."
        )
    }

    fn parameters(&self) -> serde_json::Value {
        args_schema::<ShellArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::default().with_title("Shell")
    }

    async fn call(
        &self,
        context: &mut ToolContext,
        args: ShellArgs,
    ) -> Result<String, ToolExecutionError> {
        let (ran, cut) = self.execute(args).await?;
        crate::publish(context, ran.output, ran.status, cut)
    }
}

impl Shell {
    fn start(
        &self,
        cwd: Option<&str>,
        program: &OsStr,
        args: &[OsString],
        how: Spawn,
    ) -> Result<Process, ToolExecutionError> {
        let base = self.launcher.cwd.as_deref();
        if self.confine
            && let Some(dir) = cwd
        {
            self.workspace.place(base, true, dir)?;
        }
        let joined = cwd.map(|dir| {
            self.workspace
                .join(base.unwrap_or(Path::new("")), Path::new(dir))
        });
        let dir = joined.as_deref().or(base);
        self.workspace
            .spawn(&self.launcher, dir, program, args, how)
            .map_err(|error| {
                ToolExecutionError::other(format!(
                    "could not run {}: {error}",
                    program.to_string_lossy()
                ))
            })
    }

    /// Collect local process output with this shell's filtering, live reporting,
    /// output limits and spill policy. Feed one line or line fragment at a time.
    pub fn capture<T>(&self, work: impl FnOnce(&mut dyn FnMut(OutputLine)) -> T) -> (T, String) {
        let mut kept = self.clone().collector(Hints::Native);
        let result = work(&mut |piece| kept.push(piece));
        (result, kept.text().0)
    }

    fn collector(self, hints: Hints) -> Kept {
        Kept {
            spill: self.spill,
            cut: self.cut,
            live: self.live,
            filter: self.filter,
            hints,
            ..Kept::default()
        }
    }

    /// Waits for `process` to end, at most `timeout`, keeping its output as
    /// the cut says.
    fn finish(
        self,
        mut process: Process,
        timeout: Option<Duration>,
        hints: Hints,
    ) -> Result<(ShellRun, Option<OutputCut>), ToolExecutionError> {
        let mut kept = self.collector(match (hints, process.remote()) {
            (Hints::Shell, Some(_)) => Hints::RemoteShell,
            _ => hints,
        });
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        let end = process
            .run(deadline, |line| {
                kept.push(line);
                true
            })
            .map_err(|error| {
                ToolExecutionError::other(format!("waiting for the command failed: {error}"))
            })?;
        let silent = !kept.written;
        let (mut output, cut) = kept.text();
        if matches!(end, Ended::EndedJobs(_)) {
            output.push_str(match hints {
                Hints::Native => "A background process kept the output open and was stopped.",
                _ => JOBS_ENDED,
            });
            output.push('\n');
        }
        let status = match end {
            Ended::Exited(status) | Ended::EndedJobs(status) => match status.code() {
                Some(code) => {
                    output.push_str(&format!("{EXIT_PREFIX}{code}]"));
                    ExitStatus::Exited(code)
                }
                None => {
                    output.push_str(&killed(status, process.remote(), hints));
                    ExitStatus::Signaled
                }
            },
            Ended::TimedOut => {
                let secs = timeout.unwrap_or_default().as_secs();
                output.push_str(&format!(
                    "{TIMEOUT_PREFIX}{secs}s and stopped{}",
                    there(&process)
                ));
                if silent {
                    output.push_str(match hints {
                        Hints::Native => ". No output was received before the timeout",
                        _ => SILENT,
                    });
                }
                output.push(']');
                ExitStatus::TimedOut
            }
            // Never: every line is taken.
            Ended::Stopped => {
                output.push_str(&format!("{KILLED_PREFIX}this tool{}]", there(&process)));
                ExitStatus::Killed
            }
        };
        Ok((ShellRun { output, status }, cut))
    }
}

/// What a status line adds when the command printed nothing at all.
const SILENT: &str = ". It printed nothing. If it should have, it may hold its output back when \
                      that is not a terminal (`python3 -u` or `stdbuf -oL` make it print as it \
                      goes); if it needs longer, give a larger `timeout_secs`";

/// Where `process` was stopped besides this machine: the machine it ran
/// the command on, whose end of the transport stops the command when this
/// end is stopped (see [`remote`](crate::remote)).
fn there(process: &Process) -> String {
    match process.remote() {
        Some(host) => format!(", on {host} too"),
        None => String::new(),
    }
}

/// The line before the status line when a job the command left in the
/// background still held the call's output and was ended with it.
pub(crate) const JOBS_ENDED: &str = "A job this command left in the background still held this \
     call's output open, so it was ended with the call. To keep one running between calls, \
     send its output elsewhere (`server > log 2>&1 &`); `setsid server > log 2>&1 &` keeps it \
     running after rig too.";

/// How the status line of a command that exited begins.
const EXIT_PREFIX: &str = "[exit code ";
/// How the status line of a command killed by a signal begins.
const KILLED_PREFIX: &str = "[killed by ";
/// How the status line of a command stopped at its timeout begins.
const TIMEOUT_PREFIX: &str = "[timed out after ";

/// How each line [`Shell`] ends a command's output with begins, one per
/// way the command can end.
const STATUS_STARTS: [&str; 3] = [EXIT_PREFIX, KILLED_PREFIX, TIMEOUT_PREFIX];

/// The status line of a command that ended by a signal this tool did not
/// send (its timeout says so itself): which signal,
/// what likely sent it, and what to do. With `remote`, the process was the
/// transport to that machine, and its end there stopped the command.
fn killed(status: std::process::ExitStatus, remote: Option<&str>, hints: Hints) -> String {
    #[cfg(unix)]
    if let Some(signal) = std::os::unix::process::ExitStatusExt::signal(&status) {
        let (name, why) = sent(signal);
        if let Some(host) = remote {
            return format!(
                "{KILLED_PREFIX}{name} (signal {signal}), which this tool did not send: {why}. It \
                 was the connection to {host}, and the command there was stopped with it]"
            );
        }
        if matches!(hints, Hints::Native) {
            return format!(
                "{KILLED_PREFIX}{name} (signal {signal}), which this tool did not send: {why}]"
            );
        }
        return format!(
            "{KILLED_PREFIX}{name} (signal {signal}), which this tool did not send: {why}. It was \
             the process this call started here, `sh` or the last program it ran; when that \
             program was a client of another machine, such as a remote shell, the command \
             there may still be running or may have finished, so check there before running \
             it again]"
        );
    }
    #[cfg(not(unix))]
    let _ = (status, remote, hints);
    format!("{KILLED_PREFIX}a signal]")
}

/// The name of `signal` and what likely sent it.
#[cfg(unix)]
pub(crate) fn sent(signal: i32) -> (&'static str, &'static str) {
    match signal {
        libc::SIGHUP => ("SIGHUP", "its terminal or session went away"),
        libc::SIGINT => ("SIGINT", "something on this machine interrupted it"),
        libc::SIGQUIT => ("SIGQUIT", "something on this machine asked it to quit"),
        libc::SIGILL => ("SIGILL", "it crashed"),
        libc::SIGTRAP => ("SIGTRAP", "it crashed, or a debugger stopped it"),
        libc::SIGABRT => ("SIGABRT", "it aborted itself, as on a failed assertion"),
        libc::SIGBUS => ("SIGBUS", "it crashed"),
        libc::SIGFPE => ("SIGFPE", "it crashed on an arithmetic error"),
        libc::SIGKILL => (
            "SIGKILL",
            "something on this machine killed it, such as the out-of-memory killer or a `kill`",
        ),
        libc::SIGSEGV => ("SIGSEGV", "it crashed"),
        libc::SIGPIPE => ("SIGPIPE", "it wrote to a pipe that nothing read any more"),
        libc::SIGTERM => ("SIGTERM", "something on this machine asked it to stop"),
        _ => ("a signal", "something on this machine sent it"),
    }
}

/// Splits a `shell` call's output ([`ShellRun::output`]) into what the
/// command printed, each line with its `\n`, and the line after it saying
/// how the command ended; `text` whole and `None` when it does not end in
/// such a line. A command's own output never ends the text, so a line it
/// printed that reads like one is kept as printed.
///
/// ```
/// use rig_tools::split_status;
///
/// assert_eq!(split_status("built\n[exit code 0]"), ("built\n", Some("[exit code 0]")));
/// assert_eq!(split_status("no status\n"), ("no status\n", None));
/// ```
pub fn split_status(text: &str) -> (&str, Option<&str>) {
    let start = text.rfind('\n').map_or(0, |newline| newline + 1);
    match text.split_at_checked(start) {
        Some((printed, last))
            if last.ends_with(']') && STATUS_STARTS.iter().any(|at| last.starts_with(at)) =>
        {
            (printed, Some(last))
        }
        _ => (text, None),
    }
}

/// The longest line [`Kept`] waits for the end of; a longer one is broken
/// into lines of this length.
const MAX_HELD: usize = 1024 * 1024;
/// How many lines after a line that [`matters`] are kept with it, such as
/// an error's place in the code or a failed assertion's values.
const CONTEXT: usize = 3;
/// The longest a line kept from the cut middle is shown.
const MAX_PICKED: usize = 300;

/// Words that make a line [`matter`](matters) wherever they are in it.
const FAILURES: [&str; 8] = [
    "FAILED",
    "FAIL:",
    "failed",
    "panicked",
    "Traceback",
    "Error:",
    "error:",
    "fatal:",
];

/// The word that keeps `line` when it comes from the cut middle of an
/// output, and where it is: an error, a failure or a panic, as compilers,
/// test runners, scripts and git print them. Warnings are not kept, so a
/// flood of them never crowds out an error.
fn matters(line: &str) -> Option<Failure> {
    let rest = line.trim_start();
    let at = line.len() - rest.len();
    for word in ["error", "Error"] {
        if rest.starts_with(word) {
            return Some(Failure { word, at });
        }
    }
    FAILURES
        .into_iter()
        .filter_map(|word| line.find(word).map(|at| Failure { word, at }))
        .min_by_key(|failure| failure.at)
}

/// A word that makes a line [`matter`](matters), and where it starts.
#[derive(Clone, Copy)]
struct Failure {
    word: &'static str,
    at: usize,
}

/// `line` without the terminal escape sequences in it, such as the colours
/// a program prints even when its output is no terminal, or a link's or a
/// window title's markup: the text between them stays.
fn plain(line: String) -> String {
    if !line.contains('\x1b') {
        return line;
    }
    let mut text = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\x1b' {
            text.push(c);
            continue;
        }
        match chars.next() {
            // A control sequence: parameters, then one final character.
            Some('[') => {
                let _ = chars.by_ref().find(|c| ('\x40'..='\x7e').contains(c));
            }
            // A string, such as a link or a title, up to BEL or `ESC \`.
            Some(']' | 'P' | 'X' | '^' | '_') => {
                while let Some(c) = chars.next() {
                    if c == '\x07' || (c == '\x1b' && chars.next_if_eq(&'\\').is_some()) {
                        break;
                    }
                }
            }
            // Intermediate characters, then one final character.
            Some(' '..='/') => {
                let _ = chars.by_ref().find(|c| !(' '..='/').contains(c));
            }
            _ => {}
        }
    }
    text
}

/// A line of the output [`Kept`] holds whole, or cut short once the
/// output is cut.
struct Line {
    /// Its number, from 0.
    at: usize,
    /// The displayed line, including any cut mark and the final newline.
    text: String,
    /// End of the original text, before the mark and newline.
    kept: usize,
    /// Its length, without its line end.
    bytes: usize,
    /// The word that makes it [`matter`](matters), when the output may be
    /// cut and it does.
    matters: Option<Failure>,
}

impl Line {
    fn len(&self) -> usize {
        self.text.len()
    }

    /// Whether it was cut short.
    fn long(&self) -> bool {
        self.kept < self.bytes
    }

    /// Cuts the line at `chars` characters, marked, when it is longer: a
    /// line cut before the word that makes it matter says where that word
    /// is, with the command that shows it in the file `spill` (quoted for
    /// `sh`) that has the whole output, when there is one.
    fn shorten(&mut self, chars: usize, spill: Option<&str>) {
        let span = self.matters.map(|Failure { at, word }| at..at + word.len());
        let (body, _) = self.text.split_at(self.kept);
        let cut = Excerpt::within(body, self.bytes, span, chars);
        if !cut.is_cut() {
            return;
        }
        let what = match self.matters {
            Some(failure) => format!("`{}`", failure.word),
            None => String::new(),
        };
        let source = spill.map(|path| Source {
            path,
            line: self.at + 1,
        });
        self.kept = cut.kept().len();
        let mark = cut.mark(&what, source);
        self.text.truncate(self.kept);
        self.text.push_str(&mark);
        self.text.push('\n');
        self.text.shrink_to_fit();
    }
}

impl OutputLimit {
    fn fraction(self, divisor: usize) -> Self {
        Self {
            lines: self.lines / divisor,
            bytes: self.bytes / divisor,
        }
    }

    /// Spends room for a whole line, or leaves the budget unchanged.
    fn reserve(&mut self, line: &Line) -> bool {
        if self.lines == 0 || self.bytes < line.len() {
            return false;
        }
        self.lines -= 1;
        self.bytes -= line.len();
        true
    }
}

/// Only a local shell can run the suggested commands on a spill file.
#[derive(Clone, Copy, Default)]
enum Hints {
    #[default]
    Native,
    Shell,
    RemoteShell,
}

/// What [`Shell`] keeps of a command's output while it runs, line by line:
/// all of it while it fits the [`OutputLimit`]; past it, the first lines
/// (half of the limit), the lines that [`matter`](matters) from the
/// middle with a few after each (at most a quarter: the first of them in
/// one eighth, the last in the other) and the last lines (the rest), each
/// cut at [`MAX_LINE_CHARS`]. The whole output goes to the spill file from
/// the first cut on.
#[derive(Default)]
struct Kept {
    /// Whether any bytes arrived before filtering.
    written: bool,
    /// How much is kept; `None` keeps everything.
    cut: Option<OutputLimit>,
    /// The start of each stream's line still being written: stdout's,
    /// then stderr's.
    held: [String; 2],
    /// How many lines came.
    lines: usize,
    /// The displayed bytes of all kept lines.
    bytes: usize,
    /// Lines kept for good: the head, then the first errors and context.
    fixed: Vec<Line>,
    /// Room for more errors in `fixed`. None until the first cut.
    room: Option<OutputLimit>,
    /// The last errors and context once the first ones no longer fit.
    later: VecDeque<Line>,
    /// The bytes of `later`.
    later_bytes: usize,
    /// Whether some lines that matter, or lines after them, were cut.
    missed: bool,
    /// How many lines after the last one that matters are kept too.
    context: usize,
    /// The last lines: all of them before the first cut.
    tail: VecDeque<Line>,
    /// Where the whole output goes once some is cut.
    spill: Option<Spill>,
    /// The file it goes to, from the first cut on, and its path; or why
    /// it is in none, once making or writing the file failed.
    spilled: Option<Result<(PathBuf, File), String>>,
    /// Where each line is reported as it comes.
    live: Option<Live>,
    /// What each line goes through first.
    filter: Option<LineFilter>,
    hints: Hints,
}

impl Kept {
    /// Takes `piece` of the output: a whole line goes in at once, one
    /// still being written waits for its end, so a line of one stream is
    /// never split by the other's.
    fn push(&mut self, piece: OutputLine) {
        let [stdout, stderr] = &mut self.held;
        let (line, bytes) = match piece {
            OutputLine::Out(bytes) => (stdout, bytes),
            OutputLine::Err(bytes) => (stderr, bytes),
        };
        self.written |= !bytes.is_empty();
        if line.is_empty() {
            *line = String::from_utf8(bytes)
                .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned());
        } else {
            line.push_str(&String::from_utf8_lossy(&bytes));
        }
        if line.ends_with('\n') || line.len() >= MAX_HELD {
            let line = std::mem::take(line);
            self.line(line);
        }
    }

    /// Takes the lines both streams were still writing, once the output
    /// ended.
    fn flush(&mut self) {
        for line in std::mem::take(&mut self.held) {
            if !line.is_empty() {
                self.line(line);
            }
        }
    }

    /// Takes the next whole `line`, its terminal escape sequences dropped
    /// ([`plain`]) and passed through the filter, reporting it live and
    /// spilling it, and cuts what no longer fits.
    fn line(&mut self, line: String) {
        let line = plain(line);
        let mut line = match &self.filter {
            Some(filter) => filter.apply(&line),
            None => line,
        };
        if line.is_empty() {
            return;
        }
        if !line.ends_with('\n') {
            line.push('\n');
        }
        if let Some(live) = &self.live {
            live.line(&line);
        }
        if let Some(Ok((path, file))) = &mut self.spilled
            && let Err(error) = file.write_all(line.as_bytes())
        {
            let why = format!("writing {} failed: {error}", path.display());
            self.spilled = Some(Err(why));
        }
        // A filter or a long escape sequence may leave a tiny visible line
        // backed by a large allocation. Only keep the displayed bytes.
        line.shrink_to_fit();
        let body = line.strip_suffix('\n').unwrap_or(&line);
        let mut line = Line {
            at: self.lines,
            matters: self.cut.and_then(|_| matters(body)),
            bytes: body.trim_end_matches('\r').len(),
            kept: body.len(),
            text: line,
        };
        let mut spill = self.spill_path();
        if self.room.is_some() {
            line.shorten(MAX_LINE_CHARS, spill.as_deref());
        }
        self.bytes += line.len();
        self.tail.push_back(line);
        self.lines += 1;
        let Some(limit) = self.cut else {
            return;
        };
        if self.room.is_none() {
            if self.tail.len() <= limit.lines && self.bytes <= limit.bytes {
                return;
            }
            self.spill();
            spill = self.spill_path();
            for line in &mut self.tail {
                line.shorten(MAX_LINE_CHARS, spill.as_deref());
            }
            self.bytes = self.tail.iter().map(Line::len).sum();
            let mut head = limit.fraction(2);
            while let Some(line) = self.tail.pop_front_if(|line| head.reserve(line)) {
                self.fixed.push(line);
            }
            self.room = Some(limit.fraction(8));
        }
        while self.kept_lines() > limit.lines || self.bytes > limit.bytes {
            let Some(mut line) = self.tail.pop_front() else {
                break;
            };
            self.bytes -= line.len();
            if line.matters.is_some() {
                self.context = CONTEXT + 1;
            }
            if self.context > 0 {
                self.context -= 1;
                line.shorten(MAX_PICKED, spill.as_deref());
                self.pick(limit, line);
            }
        }
    }

    fn kept_lines(&self) -> usize {
        self.fixed.len() + self.later.len() + self.tail.len()
    }

    /// Keeps `line` from the middle for good while it fits, then in
    /// `later`, which drops its oldest errors with their context.
    fn pick(&mut self, limit: OutputLimit, line: Line) {
        self.bytes += line.len();
        if self.later.is_empty() && self.room.as_mut().is_some_and(|room| room.reserve(&line)) {
            self.fixed.push(line);
            return;
        }
        self.later_bytes += line.len();
        self.later.push_back(line);
        let limit = limit.fraction(8);
        while self.later.len() > limit.lines || self.later_bytes > limit.bytes {
            self.missed = true;
            while let Some(line) = self.later.pop_front() {
                self.bytes -= line.len();
                self.later_bytes -= line.len();
                if self.later.front().is_none_or(|line| line.matters.is_some()) {
                    break;
                }
            }
        }
    }

    /// Starts keeping the whole output, from the lines kept so far, which
    /// are all of it before the first cut. Tried once.
    fn spill(&mut self) {
        let Some(spill) = self.spill.take() else {
            return;
        };
        let spilled = spill.create("shell").and_then(|(path, mut file)| {
            (self.tail.iter())
                .try_for_each(|line| file.write_all(line.text.as_bytes()))
                .map(|()| (path, file))
        });
        self.spilled = Some(spilled.map_err(|error| format!("making its file failed: {error}")));
    }

    /// The file that has the whole output, quoted for `sh`, when a command
    /// run in `shell` would find it: it is written on this machine, so only
    /// when the commands run here too.
    fn spill_path(&self) -> Option<String> {
        let (path, _) = self.spilled.as_ref()?.as_ref().ok()?;
        shell_path(&path.to_string_lossy()).filter(|_| matches!(self.hints, Hints::Shell))
    }

    /// The kept output: after a cut, a line saying how much was cut and
    /// how to read it in the file that has it all, then the kept lines with
    /// a `[… n lines cut (lines a-b) …]` line where lines are missing,
    /// numbered as in that file; and that cut as a fact.
    fn text(mut self) -> (String, Option<OutputCut>) {
        self.flush();
        let kept_lines = self.kept_lines();
        let errors = match self.missed {
            true => "the first and last lines with errors or failures",
            false => "lines with errors or failures",
        };
        let cut = self.lines - kept_lines;
        let kept = self.fixed.iter().chain(&self.later).chain(&self.tail);
        let mut shortened = kept.clone().filter(|line| line.long());
        let first_long = shortened.next();
        let long = usize::from(first_long.is_some()) + shortened.count();
        let mut text = String::new();
        let mut fact = None;
        if cut > 0 || long > 0 {
            let mut what = Vec::new();
            if cut > 0 {
                what.push(format!(
                    "{cut} of {} lines cut, but for {errors}",
                    self.lines
                ));
            }
            if long > 0 {
                what.push(format!(
                    "{} long {} cut short",
                    long,
                    if long == 1 { "line" } else { "lines" }
                ));
            }
            let what = what.join(", and ");
            let mut spill = None;
            match &self.spilled {
                Some(Ok((path, _))) if matches!(self.hints, Hints::Native) => {
                    spill = Some(path.to_string_lossy().into_owned());
                    text.push_str(&format!("[{what}; full output: {}]\n", path.display()));
                }
                Some(Ok((path, _))) => {
                    // The first line cut, from 1, and how many follow it.
                    let (first, gap) = kept
                        .clone()
                        .enumerate()
                        .find(|(index, line)| line.at > *index)
                        .map_or((kept_lines + 1, cut), |(index, line)| {
                            (index + 1, line.at - index)
                        });
                    let read = match first_long.map(|line| line.at) {
                        Some(at) if cut == 0 => format!(
                            "with offset {} and limit 1 for the first long line, whose note says \
                             how to read on in it",
                            at + 1
                        ),
                        _ => format!(
                            "with offset {first} and limit {} for the first lines cut",
                            gap.min(crate::MAX_LINES)
                        ),
                    };
                    text.push_str(&format!(
                        "[{what}; all of the output is in {}: `read` it there {read}, rather \
                         than running the command again]\n",
                        path.display(),
                    ));
                    spill = Some(path.to_string_lossy().into_owned());
                }
                Some(Err(why)) => text.push_str(&format!(
                    "[{what}; the whole output could not be kept, as {why}]\n"
                )),
                None => text.push_str(&format!("[{what}]\n")),
            }
            fact = Some(OutputCut {
                kept: KeptEnd::Ends,
                kept_lines,
                total_lines: self.lines,
                spill,
            });
        }
        let mut next = 0;
        for line in kept {
            if line.at > next {
                text.push_str(&format!(
                    "[… {} lines cut (lines {}-{}) …]\n",
                    line.at - next,
                    next + 1,
                    line.at
                ));
            }
            text.push_str(&line.text);
            next = line.at + 1;
        }
        (text, fact)
    }
}

#[cfg(test)]
mod tests;
