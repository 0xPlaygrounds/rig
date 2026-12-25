//! Going somewhere on the desktop without looking for it: a workspace, an application, a link or
//! a folder. Nothing here runs through a shell.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

/// How long a window or a workspace takes to slide into place.
const SETTLE: Duration = Duration::from_millis(400);
/// How long something that starts gets to show itself, or to fail.
const START: Duration = Duration::from_millis(1_500);

/// What kind of place `desktop_go` goes to.
#[derive(Deserialize, JsonSchema, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Place {
    /// A workspace, by its number, or `previous`.
    Workspace,
    /// An application, by its name: its window if one is open, else it is started.
    App,
    /// An `http` or `https` address, in the user's browser.
    Link,
    /// A folder, such as `~/Downloads`.
    Folder,
}

/// Arguments of `desktop_go`.
#[derive(Deserialize, JsonSchema, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct GoArgs {
    /// What kind of place it is.
    pub to: Place,
    /// Which one: `3`, `firefox`, `https://example.org` or `~/Downloads`.
    pub name: String,
}

/// Goes there, and returns once it had time to show.
pub(crate) fn go(args: &GoArgs) -> Result<(), String> {
    let name = args.name.trim();
    if name.is_empty() {
        return Err("`name` is empty".to_owned());
    }
    match args.to {
        Place::Workspace => {
            if !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "+-_:".contains(c))
            {
                return Err(format!("“{name}” is no workspace"));
            }
            dispatch(
                &format!("hl.dsp.focus({{ workspace = \"{name}\" }})"),
                ["workspace", name],
            )
        }
        Place::App => {
            let entry = entry(&applications(), name);
            let open = hyprctl(&["-j", "clients"]).unwrap_or_default();
            let open: Value = serde_json::from_str(&open).unwrap_or_default();
            if let Some(address) = window(&open, name, entry.as_deref()) {
                return focus(&address);
            }
            let entry =
                entry.ok_or_else(|| format!("no application “{name}” is open or installed"))?;
            start("gtk-launch", &entry)
        }
        Place::Link => {
            let lower = name.to_ascii_lowercase();
            if !(lower.starts_with("https://") || lower.starts_with("http://")) {
                return Err("a link starts with https:// or http://".to_owned());
            }
            start("xdg-open", name)
        }
        Place::Folder => {
            let home = std::env::home_dir().unwrap_or_default();
            let path = match name.strip_prefix('~') {
                Some(rest) => home.join(rest.trim_start_matches('/')),
                None => home.join(name),
            };
            if !path.is_dir() {
                return Err(format!("there is no folder {}", path.display()));
            }
            start("xdg-open", &path.to_string_lossy())
        }
    }
}

/// Back to the window an approved act was meant for: approving it took the person to the
/// terminal. If that fails, the seat finds another desktop there and refuses the act.
pub(crate) fn back(address: &str) {
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        focus(address).ok();
    }
}

fn focus(address: &str) -> Result<(), String> {
    let window = format!("address:{address}");
    dispatch(
        &format!("hl.dsp.focus({{ window = \"{window}\" }})"),
        ["focuswindow", &window],
    )
}

fn hyprctl(args: &[&str]) -> Result<String, String> {
    #[expect(
        clippy::disallowed_methods,
        reason = "asks the compositor one question and ends"
    )]
    let output = Command::new("hyprctl")
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|why| format!("this needs Hyprland: {why}"))?;
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// Asks Hyprland in the words of a Lua configuration, then in those of a classic one.
fn dispatch(lua: &str, classic: [&str; 2]) -> Result<(), String> {
    let said = hyprctl(&["dispatch", lua])?;
    if said != "ok" && hyprctl(&["dispatch", classic[0], classic[1]])? != "ok" {
        return Err(format!("Hyprland refused: {said}"));
    }
    std::thread::sleep(SETTLE);
    Ok(())
}

/// Starts a program that opens something and outlives this call.
fn start(program: &str, what: &str) -> Result<(), String> {
    #[expect(
        clippy::disallowed_methods,
        reason = "what the user asked to open outlives the call, and is reaped below"
    )]
    let mut child = Command::new(program)
        .arg(what)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|why| format!("`{program}` did not start: {why}"))?;
    let since = Instant::now();
    while since.elapsed() < START {
        if let Ok(Some(status)) = child.try_wait()
            && !status.success()
        {
            return Err(format!("`{program}` could not open {what}"));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    // Some openers stay for as long as what they opened.
    std::thread::spawn(move || child.wait());
    Ok(())
}

/// The window of that name or of that desktop entry which had the focus last.
fn window(open: &Value, name: &str, entry: Option<&str>) -> Option<String> {
    let wanted = [Some(name), entry].map(|name| name.map(str::to_lowercase));
    let text = |client: &Value, key: &str| {
        client
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_lowercase)
    };
    open.as_array()?
        .iter()
        .filter(|client| {
            let class = text(client, "class").unwrap_or_default();
            wanted
                .iter()
                .flatten()
                .any(|wanted| class.contains(wanted.as_str()))
        })
        .min_by_key(|client| client.get("focusHistoryID").and_then(Value::as_i64))
        .and_then(|client| text(client, "address"))
}

/// Where desktop entries are, the person's own first.
fn applications() -> Vec<PathBuf> {
    let set = |key: &str, default: PathBuf| {
        std::env::var_os(key)
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| default.into())
    };
    let own = set(
        "XDG_DATA_HOME",
        std::env::home_dir()
            .unwrap_or_default()
            .join(".local/share"),
    );
    let shared = set("XDG_DATA_DIRS", "/usr/local/share:/usr/share".into());
    std::iter::once(PathBuf::from(own))
        .chain(std::env::split_paths(&shared))
        .map(|dir| dir.join("applications"))
        .collect()
}

/// The id of the desktop entry called `name`; failing that, of the shortest that has it in its
/// name.
fn entry(dirs: &[PathBuf], name: &str) -> Option<String> {
    let wanted = name.to_lowercase();
    let files = dirs
        .iter()
        .filter_map(|dir| dir.read_dir().ok())
        .flatten()
        .flatten();
    files
        .filter_map(|file| {
            let path = file.path();
            let id = path
                .file_name()?
                .to_str()?
                .strip_suffix(".desktop")?
                .to_owned();
            let title = title(&path)?.to_lowercase();
            let lower = id.to_lowercase();
            let exact = title == wanted
                || lower == wanted
                || lower.rsplit('.').next() == Some(wanted.as_str());
            (exact || title.contains(&wanted)).then_some((!exact, title.len(), id))
        })
        .min()
        .map(|(.., id)| id)
}

/// What an entry is called, unless it is not meant to be started by a person.
fn title(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let main = text
        .lines()
        .skip_while(|line| line.trim() != "[Desktop Entry]")
        .skip(1);
    let mut title = None;
    for line in main.take_while(|line| !line.starts_with('[')) {
        match line
            .split_once('=')
            .map(|(key, value)| (key.trim(), value.trim()))
        {
            Some(("Name", value)) => title = Some(value.to_owned()),
            Some(("NoDisplay" | "Hidden", "true")) => return None,
            _ => {}
        }
    }
    title
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_window_used_last_is_the_one_meant() {
        let open = json!([
            {"class": "foot", "address": "0x1", "focusHistoryID": 2},
            {"class": "foot", "address": "0x2", "focusHistoryID": 0},
            {"class": "org.gnome.Nautilus", "address": "0x3", "focusHistoryID": 1},
        ]);
        assert_eq!(window(&open, "Foot", None).as_deref(), Some("0x2"));
        assert_eq!(
            window(&open, "Files", Some("org.gnome.Nautilus")).as_deref(),
            Some("0x3")
        );
        assert_eq!(window(&open, "Files", None), None);
        assert_eq!(window(&Value::Null, "foot", None), None);
    }

    #[test]
    fn an_application_is_found_by_the_name_a_person_says() {
        let dir = std::env::temp_dir().join(format!("rig-companion-go-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (id, body) in [
            (
                "org.mozilla.firefox",
                "[Desktop Entry]\nName=Firefox\n[Desktop Action new]\nName=New Window\n",
            ),
            ("firefox-helper", "[Desktop Entry]\nName=Firefox Helper\n"),
            ("org.gnome.Nautilus", "[Desktop Entry]\nName=Files\n"),
            ("secret", "[Desktop Entry]\nName=Secret\nNoDisplay=true\n"),
        ] {
            std::fs::write(dir.join(format!("{id}.desktop")), body).unwrap();
        }
        let found = |name: &str| entry(std::slice::from_ref(&dir), name);
        let names = [
            "firefox",
            "FILES",
            "nautilus",
            "helper",
            "secret",
            "new window",
        ]
        .map(found);
        std::fs::remove_dir_all(&dir).unwrap();
        let expected = [
            Some("org.mozilla.firefox"),
            Some("org.gnome.Nautilus"),
            Some("org.gnome.Nautilus"),
            Some("firefox-helper"),
            None,
            None,
        ];
        assert_eq!(names.each_ref().map(Option::as_deref), expected);
    }

    #[test]
    fn only_places_are_gone_to() {
        for (to, name) in [
            (Place::Workspace, "3\" }) os.execute(\"x"),
            (Place::Link, "file:///etc/passwd"),
            (Place::Link, "javascript:alert(1)"),
            (Place::Folder, "/etc/passwd"),
            (Place::App, " "),
        ] {
            assert!(
                go(&GoArgs {
                    to,
                    name: name.into()
                })
                .is_err(),
                "{name}"
            );
        }
    }
}
