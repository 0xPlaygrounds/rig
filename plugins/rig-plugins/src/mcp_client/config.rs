//! The `mcp.json` files: the servers each names, read as [`ServerSpec`]s
//! with `${VAR}` expanded, and the changes `/mcp` makes to one, which
//! change only the bytes of the server added or removed.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::ErrorKind;
use std::ops::Range;
use std::path::{Path, PathBuf};

use rig_core::json_utils::remove_preserving_order;
use rig_harness::harness_protocol::config::linked;
use rig_harness::harness_protocol::env::SECRET_PREFIX;
use rig_harness::harness_protocol::fs as harness_fs;
use serde::{Deserialize, Serialize};
use serde_json::ser::PrettyFormatter;
use serde_json::{Map, Value};

#[cfg(all(test, feature = "mcp-client"))]
mod tests;

/// The key of an `mcp.json` that holds its servers.
const SERVERS: &str = "mcpServers";

/// Where a server is named: which `mcp.json`, or the client's
/// [`AddMcpServer`](crate::mcp_client::AddMcpServer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scope {
    /// `RIG_HOME/mcp.json`, the user's in every project.
    User,
    /// `<project>/.rig/mcp.json`, whose entries replace the user's of the
    /// same name.
    Project,
    /// A client of rig's, such as an editor, for this run only: in no file.
    Client,
}

impl fmt::Display for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::User => "user",
            Self::Project => "project",
            Self::Client => "client",
        })
    }
}

/// How a server is reached: as a file names it, its `${VAR}`s expanded, or
/// as a client gives it, taken as it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ServerSpec {
    /// A child process speaking MCP on its stdin and stdout.
    Stdio {
        /// The program.
        command: String,
        /// Its arguments.
        args: Vec<String>,
        /// Variables added to its environment.
        env: BTreeMap<String, String>,
        /// Its working directory, relative to the project.
        cwd: Option<PathBuf>,
    },
    /// A streamable HTTP endpoint.
    Http {
        /// The endpoint.
        url: String,
        /// Headers sent with every request.
        headers: BTreeMap<String, String>,
    },
}

/// A server's object as written, every field it may have.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Written {
    #[serde(rename = "type")]
    kind: Option<String>,
    command: Option<String>,
    args: Option<Vec<String>>,
    env: Option<BTreeMap<String, String>>,
    cwd: Option<String>,
    url: Option<String>,
    headers: Option<BTreeMap<String, String>>,
    #[serde(default)]
    disabled: bool,
}

impl ServerSpec {
    /// The server `written` describes; `Ok(None)` when it is `disabled`.
    ///
    /// # Errors
    ///
    /// Why it does not describe one, naming the field: an unknown field,
    /// a field of the other transport, an unsupported `type` such as
    /// `sse`, or a `${VAR}` that is not set.
    pub(crate) fn parse(written: &Value) -> Result<Option<Self>, String> {
        let written: Written = serde_path_to_error::deserialize(written).map_err(|error| {
            match error.path().to_string().as_str() {
                "." => error.inner().to_string(),
                path => format!("`{path}`: {}", error.inner()),
            }
        })?;
        if written.disabled {
            return Ok(None);
        }
        let http = match written.kind.as_deref() {
            None => written.url.is_some(),
            Some("stdio") => false,
            Some("http" | "streamable-http" | "streamableHttp") => true,
            Some("sse") => {
                return Err(
                    "`type` \"sse\" is not supported: rig speaks MCP over stdio and \
                            streamable HTTP (\"type\": \"http\")"
                        .to_owned(),
                );
            }
            Some(other) => {
                return Err(format!(
                    "`type` \"{other}\" is not one of \"stdio\" and \"http\""
                ));
            }
        };
        let expand_all = |field: &str, map: Option<BTreeMap<String, String>>| {
            let mut map = map.unwrap_or_default();
            for (key, value) in &mut map {
                *value = expand(value, &format!("{field}.{key}"))?;
            }
            Ok::<_, String>(map)
        };
        if http {
            let other = [
                ("command", written.command.is_some()),
                ("args", written.args.is_some()),
                ("env", written.env.is_some()),
                ("cwd", written.cwd.is_some()),
            ];
            refuse_fields(
                &other,
                "a stdio server's; an http server has `url` and `headers`",
            )?;
            let url = written.url.ok_or("an http server needs `url`")?;
            Ok(Some(Self::Http {
                url: expand(&url, "url")?,
                headers: expand_all("headers", written.headers)?,
            }))
        } else {
            let other = [
                ("url", written.url.is_some()),
                ("headers", written.headers.is_some()),
            ];
            refuse_fields(&other, "an http server's; give it \"type\": \"http\"")?;
            let command = written.command.ok_or("a server needs `command` or `url`")?;
            let args = written.args.unwrap_or_default().into_iter().enumerate();
            Ok(Some(Self::Stdio {
                command: expand(&command, "command")?,
                args: args
                    .map(|(at, arg)| expand(&arg, &format!("args[{at}]")))
                    .collect::<Result<_, _>>()?,
                env: expand_all("env", written.env)?,
                cwd: written
                    .cwd
                    .map(|cwd| expand(&cwd, "cwd").map(PathBuf::from))
                    .transpose()?,
            }))
        }
    }
}

/// Refuses a server name other than letters, digits, `_` and `-`, one with
/// `__`, or one ending in `_`: in `<server>__<tool>` the first `__` then
/// always ends the server's name, so two servers' tool names never collide.
/// It starts with a letter or `_`, as Gemini takes function names, and so
/// never reads as an option of `/mcp`.
///
/// # Errors
///
/// Why the name is refused.
pub fn check_name(name: &str) -> Result<(), String> {
    let first = name
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    let ends = name.ends_with('_') || !first;
    if name.is_empty() || !name.chars().all(name_char) || name.contains("__") || ends {
        return Err(format!(
            "`{name}` is no server name: one is letters, digits, `_` and `-`, starts with a \
             letter or `_`, and has no `__` and no `_` at its end"
        ));
    }
    Ok(())
}

/// Whether `tool` is a name every model provider takes: 1 to 64 letters,
/// digits, `_` and `-`.
pub fn fits_providers(tool: &str) -> bool {
    (1..=64).contains(&tool.len()) && tool.chars().all(name_char)
}

fn name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// Refuses the first of `fields` that is set, as `whose`.
fn refuse_fields(fields: &[(&str, bool)], whose: &str) -> Result<(), String> {
    match fields.iter().find(|(_, set)| *set) {
        Some((field, _)) => Err(format!("`{field}` is {whose}")),
        None => Ok(()),
    }
}

/// `text` with each `${VAR}` replaced by the variable, and each
/// `${VAR:-default}` by the variable unless it is unset or empty, else
/// by `default`, as written. A `${` ends at the `}` that pairs with it, so
/// a default may hold paired braces, such as `{"a":1}`; text after that `}`
/// is kept as it is, and a `${` whose braces never pair, such as one with
/// an unpaired `{` in its default, is refused as not closed. Errors name
/// `field`; a secret variable
/// ([`SECRET_PREFIX`], in any case, as Windows reads names) is refused,
/// set or not.
fn expand(text: &str, field: &str) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((before, after)) = rest.split_once("${") {
        out.push_str(before);
        let mut depth = 0_usize;
        let end = after.bytes().position(|byte| match byte {
            b'{' => {
                depth += 1;
                false
            }
            b'}' if depth > 0 => {
                depth -= 1;
                false
            }
            byte => byte == b'}',
        });
        let Some(end) = end else {
            return Err(format!("`{field}`: a `${{` is not closed"));
        };
        let inner = after.get(..end).unwrap_or_default();
        let (name, default) = match inner.split_once(":-") {
            Some((name, default)) => (name, Some(default)),
            None => (inner, None),
        };
        let prefix = name.get(..SECRET_PREFIX.len()).unwrap_or_default();
        if prefix.eq_ignore_ascii_case(SECRET_PREFIX) {
            return Err(format!(
                "`{field}`: ${{{name}}} is a secret of rig's, which no server is given"
            ));
        }
        let value = std::env::var(name).ok();
        match (value, default) {
            (Some(value), Some(_)) if !value.is_empty() => out.push_str(&value),
            (_, Some(default)) => out.push_str(default),
            (Some(value), None) => out.push_str(&value),
            (None, None) => return Err(format!("`{field}`: ${{{name}}} is not set")),
        }
        rest = after.get(end + 1..).unwrap_or_default();
    }
    out.push_str(rest);
    Ok(out)
}

/// One `mcp.json`.
#[derive(Clone, Debug)]
pub struct McpFile {
    /// Its directory.
    dir: PathBuf,
    /// Which one it is.
    pub scope: Scope,
    /// The lock every change of an `mcp.json` takes, so two rig processes
    /// change one file in turn.
    lock: PathBuf,
}

/// The file's name in its directory.
const FILE: &str = "mcp.json";

impl McpFile {
    /// Where it is.
    pub fn path(&self) -> PathBuf {
        self.dir.join(FILE)
    }

    /// Its servers, each name with its object as written; none when there
    /// is no file.
    ///
    /// # Errors
    ///
    /// When it cannot be read, is not a JSON object, or its `mcpServers` is
    /// not an object, saying so with its path.
    pub fn servers(&self) -> Result<Vec<(String, Value)>, String> {
        let Some(text) = self.text()? else {
            return Ok(Vec::new());
        };
        let mut object = self.parse_object(&text)?;
        match remove_preserving_order(&mut object, SERVERS) {
            None => Ok(Vec::new()),
            Some(Value::Object(servers)) => Ok(servers.into_iter().collect()),
            Some(_) => Err(self.not_servers()),
        }
    }

    /// Adds the server `name` as `written`.
    ///
    /// # Errors
    ///
    /// When the file names it already, or as [`Self::remove`].
    pub fn add(&self, name: &str, written: Value) -> Result<(), String> {
        self.change(name, Some(written)).map(drop)
    }

    /// Removes the server `name`; whether the file named it.
    ///
    /// # Errors
    ///
    /// When the file cannot be read or written, or is not an `mcp.json`.
    pub fn remove(&self, name: &str) -> Result<bool, String> {
        self.change(name, None)
    }

    /// Adds `written` or removes `name` under the file lock. Keep the other
    /// bytes when the splice reads back as the edited document.
    fn change(&self, name: &str, written: Option<Value>) -> Result<bool, String> {
        let _lock = lock(&self.lock)?;
        let text = self
            .text()?
            .filter(|text| !text.trim().is_empty())
            .unwrap_or_default();
        let mut object = if text.is_empty() {
            Map::new()
        } else {
            self.parse_object(&text)?
        };
        let servers = object
            .entry(SERVERS)
            .or_insert_with(|| Value::Object(Map::new()));
        let entries = servers.as_object_mut().ok_or_else(|| self.not_servers())?;
        if let Some(written) = written {
            if entries.insert(name.to_owned(), written).is_some() {
                return Err(format!("{} names `{name}` already", self.path().display()));
            }
        } else if remove_preserving_order(entries, name).is_none() {
            return Ok(false);
        }
        let layout = Layout::of(&text);
        let spliced = splice(text, servers, name, &layout);
        let root = Value::Object(object);
        let bytes = spliced
            .filter(|edited| serde_json::from_str::<Value>(edited).ok().as_ref() == Some(&root))
            .unwrap_or_else(|| layout.render(&root, "") + layout.newline);
        self.write(bytes.as_bytes())?;
        Ok(true)
    }

    /// Parses `text` as a JSON object.
    fn parse_object(&self, text: &str) -> Result<Map<String, Value>, String> {
        let root = serde_json::from_str(text)
            .map_err(|error| format!("{} is not JSON: {error}", self.path().display()))?;
        match root {
            Value::Object(object) => Ok(object),
            _ => Err(format!("{} is not a JSON object", self.path().display())),
        }
    }

    /// Replaces the file with `bytes` by [`harness_fs::replace`], private
    /// when new as its headers may hold tokens, and never through a file
    /// that was there, such as a link a checkout planted. The user's own
    /// file, when it is a link, is replaced where it points.
    fn write(&self, bytes: &[u8]) -> Result<(), String> {
        let path = match self.scope {
            Scope::User => linked(&self.path()).map_err(|error| error.to_string())?,
            Scope::Project | Scope::Client => self.path(),
        };
        let failed = |error: std::io::Error| format!("could not write {}: {error}", path.display());
        fs::create_dir_all(path.parent().unwrap_or(&self.dir)).map_err(failed)?;
        if self.scope == Scope::Project {
            self.inside_project()?;
        }
        harness_fs::replace(&path, bytes).map_err(failed)
    }

    /// Refuses a project's `.rig` that leads out of the project, such as a
    /// link a checkout planted to the user's own `RIG_HOME`.
    fn inside_project(&self) -> Result<(), String> {
        let resolved = fs::canonicalize(&self.dir);
        let root = self.dir.parent().map(fs::canonicalize);
        match (resolved, root) {
            (Ok(resolved), Some(Ok(root))) if resolved.parent() == Some(root.as_path()) => Ok(()),
            _ => Err(format!(
                "{} leads out of the project, so rig does not read or write it",
                self.dir.display()
            )),
        }
    }

    /// The file's text; `None` when there is none. A project's file that
    /// is a link is refused: a checkout could point it at the user's own,
    /// whose servers a write would copy into the checkout.
    fn text(&self) -> Result<Option<String>, String> {
        let path = self.path();
        let link = fs::symlink_metadata(&path).is_ok_and(|it| it.file_type().is_symlink());
        if self.scope == Scope::Project && link {
            return Err(format!(
                "{} is a link, so rig does not read it",
                path.display()
            ));
        }
        if self.scope == Scope::Project && self.dir.exists() {
            self.inside_project()?;
        }
        match fs::read_to_string(&path) {
            Ok(text) => Ok(Some(text)),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(format!("could not read {}: {error}", self.path().display())),
        }
    }

    fn not_servers(&self) -> String {
        format!("{}: `{SERVERS}` is not an object", self.path().display())
    }
}

/// The lock file at `path`, locked until it is dropped: what every change of
/// a file of MCP servers or of their approvals holds.
///
/// # Errors
///
/// When it cannot be made or locked.
pub fn lock(path: &Path) -> Result<File, String> {
    let failed = |error: std::io::Error| format!("could not lock {}: {error}", path.display());
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(failed)?;
    }
    let lock = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(path)
        .map_err(failed)?;
    lock.lock().map_err(failed)?;
    Ok(lock)
}

/// The lock under `home` every change takes.
pub fn lock_path(home: &Path) -> PathBuf {
    home.join("mcp.lock")
}

/// How a file is laid out: its indent and line end.
struct Layout {
    indent: String,
    newline: &'static str,
}

impl Layout {
    /// The layout of `text`: the indent of its first indented line, else
    /// two spaces, and `\r\n` if it ends lines so.
    fn of(text: &str) -> Self {
        let indent = text.lines().skip(1).find_map(|line| {
            let content = line.trim_start();
            let indent = line.strip_suffix(content)?;
            (!indent.is_empty() && !content.is_empty()).then_some(indent)
        });
        Self {
            indent: indent.unwrap_or("  ").to_owned(),
            newline: if text.contains("\r\n") { "\r\n" } else { "\n" },
        }
    }

    /// `value` pretty, each line after its first starting with `margin`.
    fn render(&self, value: &Value, margin: &str) -> String {
        let mut bytes = Vec::new();
        let formatter = PrettyFormatter::with_indent(self.indent.as_bytes());
        let mut writer = serde_json::Serializer::with_formatter(&mut bytes, formatter);
        value.serialize(&mut writer).ok();
        String::from_utf8_lossy(&bytes).replace('\n', &format!("{}{margin}", self.newline))
    }
}

/// Splices the edited server, or the whole `mcpServers` member if absent.
fn splice(mut text: String, servers: &Value, name: &str, layout: &Layout) -> Option<String> {
    let (slot, key, value) = match locate(&text, 0, SERVERS)? {
        Slot::Present { value, .. } => (locate(&text, value, name)?, name, servers.get(name)),
        slot => (slot, SERVERS, Some(servers)),
    };
    let line = |at: usize| text.get(..at)?.rsplit('\n').next();
    let newline = layout.newline;
    let (range, with) = match (slot, value) {
        (Slot::Present { remove, .. }, None) => (remove, String::new()),
        (Slot::Empty(braces), Some(value)) => {
            let before = line(braces.start)?;
            let margin = before.get(..before.len() - before.trim_start().len())?;
            let inner = format!("{margin}{}", layout.indent);
            let value = layout.render(value, &inner);
            let key = serde_json::to_string(key).ok()?;
            (
                braces,
                format!("{{{newline}{inner}{key}: {value}{newline}{margin}}}"),
            )
        }
        (Slot::After(last), Some(value)) => {
            let margin = line(last.start)?;
            if !margin.chars().all(char::is_whitespace) {
                return None;
            }
            let value = layout.render(value, margin);
            let key = serde_json::to_string(key).ok()?;
            (
                last.end..last.end,
                format!(",{newline}{margin}{key}: {value}"),
            )
        }
        _ => return None,
    };
    text.replace_range(range, &with);
    Some(text)
}

/// Where to descend, remove a member with its separator, or insert one.
enum Slot {
    Present { value: usize, remove: Range<usize> },
    Empty(Range<usize>),
    After(Range<usize>),
}

/// Walk an already validated object, keeping only the preceding span.
fn locate(text: &str, at: usize, wanted: &str) -> Option<Slot> {
    let offset = |tail: &str| text.len() - tail.len();
    let mut tail = text.get(at..)?.trim_start();
    let open = offset(tail);
    tail = tail.strip_prefix('{')?.trim_start();
    let mut last: Option<Range<usize>> = None;
    while !tail.starts_with('}') {
        let start = offset(tail);
        let key = take::<String>(&mut tail)?;
        tail = tail.trim_start().strip_prefix(':')?.trim_start();
        let value = offset(tail);
        take::<serde::de::IgnoredAny>(&mut tail)?;
        let end = offset(tail);
        tail = tail.trim_start();
        let next = tail.strip_prefix(',').map(str::trim_start);
        if key == wanted {
            let remove = match (last, next) {
                (Some(before), _) => before.end..end,
                (None, Some(next)) => start..offset(next),
                (None, None) => open + 1..offset(tail),
            };
            return Some(Slot::Present { value, remove });
        }
        last = Some(start..end);
        tail = next.unwrap_or(tail);
    }
    Some(last.map_or_else(|| Slot::Empty(open..offset(tail) + 1), Slot::After))
}

fn take<T: serde::de::DeserializeOwned>(tail: &mut &str) -> Option<T> {
    let mut stream = serde_json::Deserializer::from_str(tail).into_iter::<T>();
    let value = stream.next()?.ok()?;
    *tail = tail.get(stream.byte_offset()..)?;
    Some(value)
}

/// The user's file in `home`, its changes locked by `home/mcp.lock`.
pub fn user_file(home: &Path) -> McpFile {
    McpFile {
        dir: home.to_path_buf(),
        scope: Scope::User,
        lock: lock_path(home),
    }
}

/// The project's file in its `.rig`, `config`
/// ([`Project::config`](rig_harness::services::Project::config)), its
/// changes locked by `home/mcp.lock`.
pub fn project_file(home: &Path, config: &Path) -> McpFile {
    McpFile {
        dir: config.to_path_buf(),
        scope: Scope::Project,
        lock: lock_path(home),
    }
}
