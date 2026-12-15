//! The files rig 0.46 kept in `RIG_HOME` that rig no longer reads:
//! `plugins.toml`, the plugin list, and `defaults.json`, the model a new
//! session starts with. While `settings.toml` has no table for what one
//! held, the start and `rig plugin` warn of it with the commands and lines
//! that move it. The files are never changed.

use std::path::Path;

use rig_harness_protocol::config::{SettingsFile, built_in, renamed, toml_edit};
use rig_harness_protocol::{Home, fs, shell_word};

#[cfg(test)]
mod tests;

/// A warning for each 0.46 file in `home` whose settings `settings.toml`
/// has no table for: `plugins.toml` without `[plugins]`, `defaults.json`
/// without `[model]`. A `settings.toml` rig cannot read gives none: the
/// command refuses it with its own error.
pub fn warnings(home: &Home) -> Vec<String> {
    let settings = home.settings();
    let Ok(file) = SettingsFile::read(&settings) else {
        return Vec::new();
    };
    let lacks = |table: &str| !file.document.contains_key(table);
    let mut warnings = Vec::new();
    let plugins = home.root().join("plugins.toml");
    if lacks("plugins")
        && let Ok(text) = fs::read_to_string(&plugins)
    {
        let moves = plugin_moves(&text, &settings);
        warnings.push(warning(
            &plugins,
            "plugin list",
            "plugins",
            &settings,
            &moves,
        ));
    }
    let defaults = home.root().join("defaults.json");
    if lacks("model")
        && let Ok(text) = fs::read_to_string(&defaults)
    {
        let moves = match model(&text) {
            Some(model) => {
                let mut lines = vec![
                    format!("  Add to {}:", settings.display()),
                    "  [model]".to_owned(),
                    format!("  default = {}", toml_edit::Value::from(model)),
                ];
                lines.extend(
                    effort(&text)
                        .map(|effort| format!("  effort = {}", toml_edit::Value::from(effort))),
                );
                lines
            }
            None => vec![format!(
                "  Add an empty [model] table to {}: the file names no model.",
                settings.display()
            )],
        };
        warnings.push(warning(&defaults, "model", "model", &settings, &moves));
    }
    warnings
}

/// The warning about `old`, whose `what` moves to `[table]` of `settings`
/// with `moves`, one line each.
fn warning(old: &Path, what: &str, table: &str, settings: &Path, moves: &[String]) -> String {
    format!(
        "rig no longer reads {}. Move its {what} to [{table}] in {} (see MIGRATING.md):\n{}\n\
         The file was not changed.",
        old.display(),
        settings.display(),
        moves.join("\n"),
    )
}

/// The lines that rebuild the plugin list `text` in `settings`. A
/// `rig plugin add` for each crate of another source comes first; a
/// relative path is made absolute against the folder of `settings`, which
/// held the list too. Then a `rig plugin enable` or `disable` for each of
/// rig's plugins, by the name it has now, it turns on or off against
/// today's default (with the approval plugin beside MCP on, as v0.46.0's
/// MCP plugin asked before a project's server ran), a `disable` for a
/// crate of its own it lists off, and a line for each of rig's plugins that
/// is gone. A plugin of rig's it
/// does not name keeps its default. When nothing is to be added, the step
/// that ends the warning: an empty table.
fn plugin_moves(text: &str, settings: &Path) -> Vec<String> {
    let empty = format!(
        "  Add an empty [plugins] table to {}: the list was rig's defaults.",
        settings.display()
    );
    let live = match text.parse::<toml_edit::DocumentMut>() {
        Ok(document) => document,
        Err(why) => {
            return vec![format!(
                "  It is not TOML ({}), so its plugins are not listed here: move them by hand, \
                 then add [plugins] to {}.",
                why.message(),
                settings.display()
            )];
        }
    };
    let mut commands = Vec::new();
    let mut gone = Vec::new();
    let mut adds = Vec::new();
    let mut visit = |entry: &toml_edit::Table, on: bool| {
        let get = |key: &str| entry.get(key).and_then(toml_edit::Item::as_str);
        let Some(plugin) = get("plugin") else { return };
        let own = ["path", "git", "version"]
            .iter()
            .all(|key| get(key).is_none());
        let plugin = renamed(plugin).filter(|_| own).unwrap_or(plugin);
        match built_in(plugin) {
            Some(rigs) if rigs.on != on => {
                let verb = if on { "enable" } else { "disable" };
                commands.push(format!("  rig plugin {verb} {plugin}"));
                if on
                    && plugin == MCP
                    && built_in(MCP_APPROVAL).is_some_and(|approval| !approval.on)
                {
                    commands.push(format!("  rig plugin enable {MCP_APPROVAL}"));
                }
            }
            Some(_) => {}
            None if own => {
                if on {
                    gone.push(format!("  {plugin} is no longer one of rig's plugins."));
                }
            }
            None => {
                let root = plugin.split("::").next().unwrap_or_default();
                let mut add = format!("  rig plugin add {}", shell_word(plugin));
                let base = settings.parent().unwrap_or(Path::new("."));
                for (key, value) in fields(entry) {
                    let word = match key {
                        "plugin" => continue,
                        "crate" if value == root => continue,
                        "path" => shell_word(&base.join(value).to_string_lossy()),
                        _ => shell_word(value),
                    };
                    add.push_str(&format!(" --{key} {word}"));
                }
                adds.push(add);
                if !on {
                    commands.push(format!("  rig plugin disable {plugin}"));
                }
            }
        }
    };
    if let Some(tables) = live
        .get("plugin")
        .and_then(toml_edit::Item::as_array_of_tables)
    {
        for table in tables.iter() {
            visit(table, true);
        }
    }
    commented_plugins(text, |entry| visit(entry, false));
    let mut moves = adds;
    if moves.is_empty() && commands.is_empty() {
        moves.push(empty);
    }
    moves.extend(commands);
    moves.extend(gone);
    moves
}

/// rig's MCP plugin, and the plugin that asks before a project's server
/// runs, which v0.46.0's MCP plugin did itself.
const MCP: &str = "rig_mcp_client::McpPlugin";
const MCP_APPROVAL: &str = "rig_mcp_client::approval::McpApprovalPlugin";

/// A disabled plugin in v0.46 was a commented header followed by
/// consecutive comments each holding one recognized string field.
fn commented_plugins(text: &str, mut visit: impl FnMut(&toml_edit::Table)) {
    fn comment(line: &str) -> Option<&str> {
        line.trim_start().strip_prefix('#')
    }
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        if comment(line).map(str::trim) != Some("[[plugin]]") {
            continue;
        }
        let mut table = String::new();
        for key in lines.clone().map_while(comment) {
            let Ok(parsed) = key.parse::<toml_edit::DocumentMut>() else {
                break;
            };
            if parsed.as_table().len() != 1 || fields(parsed.as_table()).next().is_none() {
                break;
            }
            table.push_str(key);
            table.push('\n');
        }
        if let Ok(table) = table.parse::<toml_edit::DocumentMut>() {
            visit(table.as_table());
        }
    }
}

/// The keys a `[[plugin]]` table of `plugins.toml` held.
fn fields(table: &toml_edit::Table) -> impl Iterator<Item = (&str, &str)> {
    const KEYS: [&str; 7] = ["plugin", "crate", "path", "git", "branch", "rev", "version"];
    table
        .iter()
        .filter(|(key, _)| KEYS.contains(key))
        .filter_map(|(key, item)| Some((key, item.as_str()?)))
}

/// The model `defaults.json`'s text names under `"model"`; `None` for
/// `null` or a file that names none.
fn model(text: &str) -> Option<String> {
    json_string(after_key(text, "model")?)
}

/// The reasoning setting `defaults.json`'s text holds under `"effort"`, as
/// `[model] effort` writes it: `off`, a level such as `high`, or `4096
/// tokens`; `None` for `null` (the model's default) or a file that has
/// none. v0.46.0 wrote `"off"`, `{"effort": "<level>"}` or `{"budget":
/// {"tokens": <n>}}`.
fn effort(text: &str) -> Option<String> {
    let value = after_key(text, "effort")?;
    if value.starts_with('"') {
        return json_string(value);
    }
    let inner = value.strip_prefix('{')?.trim_start();
    if let Some(level) = after_key(inner, "effort") {
        return json_string(level);
    }
    let budget = after_key(inner, "budget")?.strip_prefix('{')?;
    let tokens = after_key(budget, "tokens")?;
    let rest = tokens.trim_start_matches(|c: char| c.is_ascii_digit());
    let digits = tokens.strip_suffix(rest)?;
    let valid_int = (digits == "0" || !digits.starts_with('0')) && digits.parse::<u64>().is_ok();
    let after = rest.trim_start();
    (valid_int && (after.starts_with('}') || after.starts_with(',')))
        .then(|| format!("{digits} tokens"))
}

/// The JSON text after the first `"key":` of `text`, from its value on.
fn after_key<'t>(text: &'t str, key: &str) -> Option<&'t str> {
    let after = text.split_once(&format!("\"{key}\""))?.1.trim_start();
    Some(after.strip_prefix(':')?.trim_start())
}

/// The JSON string `value` starts with; `None` when it starts with none.
fn json_string(value: &str) -> Option<String> {
    let body = value.strip_prefix('"')?;
    let mut chars = body.chars();
    let mut literal = String::with_capacity(body.len() + 2);
    literal.push('"');
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                literal.push('"');
                return literal
                    .parse::<toml_edit::Value>()
                    .ok()?
                    .as_str()
                    .map(str::to_owned);
            }
            // JSON allows `\/` where TOML basic strings do not.
            '\\' => match chars.next()? {
                '/' => literal.push('/'),
                other => {
                    literal.push('\\');
                    literal.push(other);
                }
            },
            c => literal.push(c),
        }
    }
    None
}
