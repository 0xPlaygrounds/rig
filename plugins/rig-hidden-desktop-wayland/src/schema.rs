//! Flat JSON-schema tool argument structs and validation into typed commands.
//!
//! Flat structs keep tool schemas portable across model providers, while `TryFrom`
//! rejects missing fields, unknown fields, option-injection URLs, and invalid combinations
//! before any compositor effect runs.

use std::fs::OpenOptions;
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::DesktopError;
use crate::wl::keymap::{KeyStroke, parse_chord};

/// Minimum allowed virtual output width in pixels.
pub const MIN_WIDTH: u32 = 320;
/// Maximum allowed virtual output width in pixels.
pub const MAX_WIDTH: u32 = 2560;
/// Minimum allowed virtual output height in pixels.
pub const MIN_HEIGHT: u32 = 240;
/// Maximum allowed virtual output height in pixels.
pub const MAX_HEIGHT: u32 = 1600;
/// Maximum explicit wait after a screen action in milliseconds.
pub const MAX_WAIT_MS: u32 = 10_000;
/// Maximum scroll wheel notches in a single scroll call.
pub const MAX_SCROLL_AMOUNT: u32 = 50;
/// Maximum characters accepted by one `screen` `type` call.
pub const MAX_TYPE_CHARS: usize = 4_000;
/// Maximum bytes read from or written to the isolated clipboard.
pub const MAX_CLIPBOARD_BYTES: usize = 2 * 1024 * 1024;

/// The display server a desktop runs.
#[derive(Deserialize, Serialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// Headless sway, for Wayland programs.
    #[default]
    Wayland,
    /// Private Xvfb with openbox, for programs that only speak X11.
    X11,
}

/// Management actions on the agent's isolated Wayland desktop.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DesktopAction {
    /// Launch a program by exact argv array (no shell). Starts the desktop on first call.
    Launch,
    /// Launch Firefox on a fresh disposable profile (or an approved disposable copy).
    Browser,
    /// List open windows (id, app_id, title, rect, focused).
    Windows,
    /// Focus a window by its `window` id from `windows`.
    Focus,
    /// Read exact UTF-8 text from the isolated desktop's clipboard.
    ClipboardGet,
    /// Write UTF-8 text (or a secret from `secret_file`/`secret_env`) to the isolated clipboard.
    ClipboardSet,
    /// Tear down the isolated desktop, all its child processes, and temporary profiles.
    Close,
}

impl DesktopAction {
    fn as_str(self) -> &'static str {
        match self {
            Self::Launch => "launch",
            Self::Browser => "browser",
            Self::Windows => "windows",
            Self::Focus => "focus",
            Self::ClipboardGet => "clipboard_get",
            Self::ClipboardSet => "clipboard_set",
            Self::Close => "close",
        }
    }
}

/// Arguments for the `desktop` tool.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct DesktopArgs {
    /// Which desktop management action to perform.
    pub action: DesktopAction,
    /// For `launch`: program and arguments as an argv array (never run through a shell).
    pub argv: Option<Vec<String>>,
    /// For `browser`: initial URL to open (`http://`, `https://`, `about:`, `file://`, `data:`; default `about:blank`).
    pub url: Option<String>,
    /// For `browser`: optional absolute path to a Firefox profile directory to copy into a
    /// disposable profile (requires user approval; deleted on teardown).
    pub copy_profile: Option<String>,
    /// For `focus`: window container id (`id` from `windows`).
    pub window: Option<i64>,
    /// For `clipboard_set`: literal UTF-8 text to put on the isolated clipboard.
    pub text: Option<String>,
    /// For `clipboard_set`: absolute path to a file whose contents are loaded directly into the
    /// isolated clipboard without echoing or appearing in arguments.
    pub secret_file: Option<String>,
    /// For `clipboard_set`: environment variable name whose value is loaded directly into the
    /// isolated clipboard without echoing.
    pub secret_env: Option<String>,
    /// Optional `[width, height]` in pixels when starting a new desktop (default `[1280, 800]`).
    pub size: Option<[u32; 2]>,
    /// Optional display server when starting a new desktop: `wayland` (default), or `x11` for
    /// programs that only run on X11.
    pub backend: Option<Backend>,
}

/// Visual inspection and input actions on the running hidden desktop.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ScreenAction {
    /// Capture a fresh screenshot of the desktop (or `region`).
    Screenshot,
    /// Move pointer to `at` and click `button` (`clicks` times, default 1).
    Click,
    /// Move pointer to `at` without clicking.
    Move,
    /// Press `button` at `at`, drag smoothly to `to`, and release.
    Drag,
    /// Move pointer to `at` and scroll `direction` by `amount` notches.
    Scroll,
    /// Press a key or chord such as `"Return"`, `"Escape"`, `"ctrl+l"`, or `"shift+Tab"`.
    Key,
    /// Type UTF-8 text (or a secret from `secret_file`/`secret_env`) via the persistent virtual keyboard.
    Type,
}

impl ScreenAction {
    fn as_str(self) -> &'static str {
        match self {
            Self::Screenshot => "screenshot",
            Self::Click => "click",
            Self::Move => "move",
            Self::Drag => "drag",
            Self::Scroll => "scroll",
            Self::Key => "key",
            Self::Type => "type",
        }
    }
}

/// Mouse button for `click` and `drag`.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    /// Primary left mouse button.
    #[default]
    Left,
    /// Secondary right mouse button.
    Right,
    /// Middle mouse button.
    Middle,
}

impl MouseButton {
    /// Returns the Linux input event button code (`BTN_LEFT`, `BTN_RIGHT`, `BTN_MIDDLE`).
    pub fn evdev_code(self) -> u32 {
        match self {
            Self::Left => 0x110,
            Self::Right => 0x111,
            Self::Middle => 0x112,
        }
    }
}

/// Scroll direction for `scroll`.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ScrollDir {
    /// Scroll upward.
    Up,
    /// Scroll downward.
    Down,
    /// Scroll left.
    Left,
    /// Scroll right.
    Right,
}

/// Arguments for the `screen` tool.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct ScreenArgs {
    /// Which visual or input action to perform.
    pub action: ScreenAction,
    /// `[x, y]` in screenshot pixels (origin top-left) for `click`, `move`, `drag` start, `scroll`.
    pub at: Option<[u32; 2]>,
    /// `[x, y]` in screenshot pixels for `drag` end.
    pub to: Option<[u32; 2]>,
    /// Mouse button for `click` or `drag` (default `left`).
    pub button: Option<MouseButton>,
    /// Click repeat count for `click` (`1..=3`, default `1`).
    pub clicks: Option<u8>,
    /// Scroll direction for `scroll`.
    pub direction: Option<ScrollDir>,
    /// Scroll notches for `scroll` (`1..=50`, default `3`).
    pub amount: Option<u32>,
    /// Key or chord for `key` (e.g. `"Return"`, `"ctrl+l"`, `"ctrl+shift+t"`, `"Escape"`).
    pub keys: Option<String>,
    /// Literal UTF-8 text for `type` (max 4,000 chars).
    pub text: Option<String>,
    /// For `type`: absolute path to a file whose contents are typed directly without echoing.
    pub secret_file: Option<String>,
    /// For `type`: environment variable name whose value is typed directly without echoing.
    pub secret_env: Option<String>,
    /// Optional wait in milliseconds after the action before capturing (max `10000`).
    pub wait_ms: Option<u32>,
    /// For `screenshot`: optional `[x, y, width, height]` crop region in screenshot pixels.
    pub region: Option<[u32; 4]>,
    /// Whether to return a screenshot after the action (default `true`; defaults to `false` when
    /// `secret_file` or `secret_env` is used so cleartext password fields are not captured).
    pub screenshot: Option<bool>,
}

/// Source for literal text or an out-of-band secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TextSource {
    /// Literal UTF-8 text provided in the tool arguments.
    Literal(String),
    /// Secret read from an absolute filesystem path at execution time.
    SecretFile(PathBuf),
    /// Secret read from a named environment variable at execution time.
    SecretEnv(String),
}

impl TextSource {
    /// Returns `true` when the text originates from a secret file or environment variable.
    pub fn is_secret(&self) -> bool {
        !matches!(self, Self::Literal(_))
    }

    /// Resolves the text at execution time without logging or echoing it. Refuses text over
    /// `max_bytes` and a `secret_file` that is not a regular file.
    pub fn resolve(&self, max_bytes: usize) -> Result<String, DesktopError> {
        let resolved = match self {
            Self::Literal(s) => s.clone(),
            Self::SecretFile(path) => {
                let raw = read_bounded(path, max_bytes).map_err(|e| {
                    DesktopError::InvalidArgs(format!(
                        "cannot read secret_file `{}`: {e}",
                        path.display()
                    ))
                })?;
                let trimmed = raw.strip_suffix('\n').unwrap_or(&raw);
                trimmed.strip_suffix('\r').unwrap_or(trimmed).to_owned()
            }
            Self::SecretEnv(name) => std::env::var(name).map_err(|_| {
                DesktopError::InvalidArgs(format!(
                    "secret_env `{name}` is not set in the process environment"
                ))
            })?,
        };
        if resolved.len() > max_bytes {
            return Err(DesktopError::InvalidArgs(format!(
                "text payload exceeds maximum size ({max_bytes} bytes)"
            )));
        }
        Ok(resolved)
    }
}

/// Reads at most `max_bytes` of UTF-8 from the regular file `path`, opening it non-blocking so a
/// FIFO cannot stall the call before it is refused.
fn read_bounded(path: &Path, max_bytes: usize) -> std::io::Result<String> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::other("not a regular file"));
    }
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let mut text = String::new();
    file.take(limit.saturating_add(1))
        .read_to_string(&mut text)?;
    if text.len() > max_bytes {
        return Err(std::io::Error::other(format!(
            "larger than {max_bytes} bytes"
        )));
    }
    Ok(text)
}

/// Validated `desktop` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DesktopCmd {
    /// Launch a program by exact argv.
    Launch {
        /// Program name and arguments.
        argv: Vec<String>,
        /// Optional initial desktop size on first launch.
        size: Option<[u32; 2]>,
        /// Optional display server on first launch.
        backend: Option<Backend>,
    },
    /// Launch Firefox on a disposable profile.
    Browser {
        /// Validated URL to open.
        url: String,
        /// Optional source profile directory to copy into a disposable profile.
        copy_profile: Option<PathBuf>,
        /// Optional initial desktop size on first launch.
        size: Option<[u32; 2]>,
        /// Optional display server on first launch.
        backend: Option<Backend>,
    },
    /// List open windows.
    Windows,
    /// Focus a window by container id.
    Focus {
        /// Sway container id.
        window: i64,
    },
    /// Read the isolated clipboard.
    ClipboardGet,
    /// Write the isolated clipboard.
    ClipboardSet {
        /// Text or secret source.
        source: TextSource,
    },
    /// Close and clean up the desktop.
    Close,
}

/// One validated input on the desktop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScreenInput {
    /// Capture a full or `[x, y, width, height]` cropped screenshot.
    Screenshot(Option<[u32; 4]>),
    /// Move the pointer and click `button` `clicks` (`1..=3`) times.
    Click([u32; 2], MouseButton, u8),
    /// Move the pointer without clicking.
    Move([u32; 2]),
    /// Press `button` at the first point, drag smoothly to the second, and release.
    Drag([u32; 2], [u32; 2], MouseButton),
    /// Move the pointer and scroll `amount` wheel notches.
    Scroll([u32; 2], ScrollDir, u32),
    /// Press a parsed key chord, kept with its text for the reply.
    Key(String, KeyStroke),
    /// Type literal text or an out-of-band secret.
    Type(TextSource),
}

/// A validated `screen` call: its input, the wait after it, and whether a screenshot follows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScreenOp {
    /// The input to perform.
    pub input: ScreenInput,
    /// Explicit wait in milliseconds before capture.
    pub wait_ms: u32,
    /// Whether to capture a screenshot afterward.
    pub screenshot: bool,
}

/// Validates output dimensions against `[MIN_WIDTH..=MAX_WIDTH, MIN_HEIGHT..=MAX_HEIGHT]`.
pub fn validate_size(size: [u32; 2]) -> Result<[u32; 2], DesktopError> {
    let [w, h] = size;
    if !(MIN_WIDTH..=MAX_WIDTH).contains(&w) || !(MIN_HEIGHT..=MAX_HEIGHT).contains(&h) {
        return Err(DesktopError::InvalidArgs(format!(
            "size [{w}, {h}] out of bounds: width must be {MIN_WIDTH}..={MAX_WIDTH}, height {MIN_HEIGHT}..={MAX_HEIGHT}"
        )));
    }
    Ok([w, h])
}

/// Validates a browser URL so it cannot be parsed as a Firefox command-line option.
pub fn validate_browser_url(url: &str) -> Result<String, DesktopError> {
    if url.is_empty() || url.starts_with('-') {
        return Err(DesktopError::InvalidArgs(format!(
            "invalid browser `url` `{url}`: must be a URL, not an option"
        )));
    }
    if url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(DesktopError::InvalidArgs(
            "browser `url` must not contain whitespace or control characters".to_owned(),
        ));
    }
    let lower = url.to_ascii_lowercase();
    let allowed = ["http://", "https://", "about:", "file://", "data:"];
    if !allowed.iter().any(|prefix| lower.starts_with(prefix)) {
        return Err(DesktopError::InvalidArgs(format!(
            "browser `url` `{url}` must start with one of http://, https://, about:, file://, or data:"
        )));
    }
    Ok(url.to_owned())
}

fn check_allowed_fields(
    action: &str,
    present: &[(&str, bool)],
    allowed: &[&str],
) -> Result<(), DesktopError> {
    for &(name, is_set) in present {
        if is_set && !allowed.contains(&name) {
            return Err(DesktopError::InvalidArgs(format!(
                "field `{name}` is not valid for action `{action}`"
            )));
        }
    }
    Ok(())
}

fn parse_text_source(
    action: &str,
    text: Option<String>,
    secret_file: Option<String>,
    secret_env: Option<String>,
) -> Result<TextSource, DesktopError> {
    let count = usize::from(text.is_some())
        + usize::from(secret_file.is_some())
        + usize::from(secret_env.is_some());
    if count == 0 {
        return Err(DesktopError::InvalidArgs(format!(
            "action `{action}` requires exactly one of `text`, `secret_file`, or `secret_env`"
        )));
    }
    if count > 1 {
        return Err(DesktopError::InvalidArgs(format!(
            "action `{action}` accepts only one of `text`, `secret_file`, or `secret_env`"
        )));
    }
    if let Some(t) = text {
        return Ok(TextSource::Literal(t));
    }
    if let Some(p) = secret_file {
        let path = PathBuf::from(&p);
        if !path.is_absolute() {
            return Err(DesktopError::InvalidArgs(format!(
                "`secret_file` must be an absolute path, got `{p}`"
            )));
        }
        return Ok(TextSource::SecretFile(path));
    }
    if let Some(name) = secret_env {
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(DesktopError::InvalidArgs(format!(
                "invalid `secret_env` variable name `{name}`"
            )));
        }
        return Ok(TextSource::SecretEnv(name));
    }
    Err(DesktopError::InvalidArgs(format!(
        "missing text source for `{action}`"
    )))
}

impl TryFrom<DesktopArgs> for DesktopCmd {
    type Error = DesktopError;

    fn try_from(args: DesktopArgs) -> Result<Self, DesktopError> {
        let present = [
            ("argv", args.argv.is_some()),
            ("url", args.url.is_some()),
            ("copy_profile", args.copy_profile.is_some()),
            ("window", args.window.is_some()),
            ("text", args.text.is_some()),
            ("secret_file", args.secret_file.is_some()),
            ("secret_env", args.secret_env.is_some()),
            ("size", args.size.is_some()),
            ("backend", args.backend.is_some()),
        ];
        let allowed: &[&str] = match args.action {
            DesktopAction::Launch => &["argv", "size", "backend"],
            DesktopAction::Browser => &["url", "copy_profile", "size", "backend"],
            DesktopAction::Windows | DesktopAction::ClipboardGet | DesktopAction::Close => &[],
            DesktopAction::Focus => &["window"],
            DesktopAction::ClipboardSet => &["text", "secret_file", "secret_env"],
        };
        check_allowed_fields(args.action.as_str(), &present, allowed)?;

        let size = args.size.map(validate_size).transpose()?;
        let backend = args.backend;
        match args.action {
            DesktopAction::Launch => {
                let argv = args.argv.ok_or_else(|| {
                    DesktopError::InvalidArgs("action `launch` requires `argv`".to_owned())
                })?;
                if argv.first().is_none_or(String::is_empty) {
                    return Err(DesktopError::InvalidArgs(
                        "`argv` must contain a non-empty program name".to_owned(),
                    ));
                }
                Ok(Self::Launch {
                    argv,
                    size,
                    backend,
                })
            }
            DesktopAction::Browser => {
                let copy_profile = args
                    .copy_profile
                    .map(|p| {
                        let path = PathBuf::from(&p);
                        if !path.is_absolute() {
                            Err(DesktopError::InvalidArgs(format!(
                                "`copy_profile` must be an absolute path, got `{p}`"
                            )))
                        } else {
                            Ok(path)
                        }
                    })
                    .transpose()?;
                let raw_url = args.url.unwrap_or_else(|| "about:blank".to_owned());
                let url = validate_browser_url(&raw_url)?;
                Ok(Self::Browser {
                    url,
                    copy_profile,
                    size,
                    backend,
                })
            }
            DesktopAction::Windows => Ok(Self::Windows),
            DesktopAction::Focus => {
                let window = args.window.ok_or_else(|| {
                    DesktopError::InvalidArgs("action `focus` requires `window` id".to_owned())
                })?;
                Ok(Self::Focus { window })
            }
            DesktopAction::ClipboardGet => Ok(Self::ClipboardGet),
            DesktopAction::ClipboardSet => {
                let source = parse_text_source(
                    "clipboard_set",
                    args.text,
                    args.secret_file,
                    args.secret_env,
                )?;
                if let TextSource::Literal(ref s) = source
                    && s.len() > MAX_CLIPBOARD_BYTES
                {
                    return Err(DesktopError::InvalidArgs(format!(
                        "`clipboard_set` text exceeds maximum {MAX_CLIPBOARD_BYTES} bytes"
                    )));
                }
                Ok(Self::ClipboardSet { source })
            }
            DesktopAction::Close => Ok(Self::Close),
        }
    }
}

impl TryFrom<ScreenArgs> for ScreenOp {
    type Error = DesktopError;

    fn try_from(args: ScreenArgs) -> Result<Self, DesktopError> {
        let present = [
            ("at", args.at.is_some()),
            ("to", args.to.is_some()),
            ("button", args.button.is_some()),
            ("clicks", args.clicks.is_some()),
            ("direction", args.direction.is_some()),
            ("amount", args.amount.is_some()),
            ("keys", args.keys.is_some()),
            ("text", args.text.is_some()),
            ("secret_file", args.secret_file.is_some()),
            ("secret_env", args.secret_env.is_some()),
            ("region", args.region.is_some()),
            ("screenshot", args.screenshot.is_some()),
        ];
        let action = args.action.as_str();
        let allowed: &[&str] = match args.action {
            ScreenAction::Screenshot => &["region"],
            ScreenAction::Click => &["at", "button", "clicks", "screenshot"],
            ScreenAction::Move => &["at", "screenshot"],
            ScreenAction::Drag => &["at", "to", "button", "screenshot"],
            ScreenAction::Scroll => &["at", "direction", "amount", "screenshot"],
            ScreenAction::Key => &["keys", "screenshot"],
            ScreenAction::Type => &["text", "secret_file", "secret_env", "screenshot"],
        };
        check_allowed_fields(action, &present, allowed)?;

        let wait_ms = args.wait_ms.unwrap_or(0);
        if wait_ms > MAX_WAIT_MS {
            return Err(DesktopError::InvalidArgs(format!(
                "`wait_ms` {wait_ms} exceeds maximum {MAX_WAIT_MS}"
            )));
        }
        let at = || {
            args.at.ok_or_else(|| {
                DesktopError::InvalidArgs(format!("action `{action}` requires `at: [x, y]`"))
            })
        };
        let button = args.button.unwrap_or_default();
        let input = match args.action {
            ScreenAction::Screenshot => {
                if let Some([_, _, w, h]) = args.region
                    && (w == 0 || h == 0)
                {
                    return Err(DesktopError::InvalidArgs(
                        "`region` width and height must be non-zero".to_owned(),
                    ));
                }
                ScreenInput::Screenshot(args.region)
            }
            ScreenAction::Click => {
                let clicks = args.clicks.unwrap_or(1);
                if !(1..=3).contains(&clicks) {
                    return Err(DesktopError::InvalidArgs(format!(
                        "`clicks` must be 1..=3, got {clicks}"
                    )));
                }
                ScreenInput::Click(at()?, button, clicks)
            }
            ScreenAction::Move => ScreenInput::Move(at()?),
            ScreenAction::Drag => {
                let to = args.to.ok_or_else(|| {
                    DesktopError::InvalidArgs("action `drag` requires `to: [x, y]`".to_owned())
                })?;
                ScreenInput::Drag(at()?, to, button)
            }
            ScreenAction::Scroll => {
                let direction = args.direction.ok_or_else(|| {
                    DesktopError::InvalidArgs("action `scroll` requires `direction`".to_owned())
                })?;
                let amount = args.amount.unwrap_or(3);
                if amount == 0 || amount > MAX_SCROLL_AMOUNT {
                    return Err(DesktopError::InvalidArgs(format!(
                        "`amount` must be 1..={MAX_SCROLL_AMOUNT}, got {amount}"
                    )));
                }
                ScreenInput::Scroll(at()?, direction, amount)
            }
            ScreenAction::Key => {
                let keys = args.keys.ok_or_else(|| {
                    DesktopError::InvalidArgs("action `key` requires `keys`".to_owned())
                })?;
                let stroke = parse_chord(&keys)?;
                ScreenInput::Key(keys, stroke)
            }
            ScreenAction::Type => {
                let source =
                    parse_text_source("type", args.text, args.secret_file, args.secret_env)?;
                if let TextSource::Literal(ref s) = source
                    && s.chars().count() > MAX_TYPE_CHARS
                {
                    return Err(DesktopError::InvalidArgs(format!(
                        "`type` text exceeds maximum {MAX_TYPE_CHARS} characters"
                    )));
                }
                ScreenInput::Type(source)
            }
        };
        // A secret's screenshot defaults off so a cleartext password field is not captured.
        let secret = matches!(&input, ScreenInput::Type(source) if source.is_secret());
        Ok(Self {
            input,
            wait_ms,
            screenshot: args.screenshot.unwrap_or(!secret),
        })
    }
}
