//! Describe only the settings registered by this session, not the contents of its file.
use super::*;
use config::toml_edit::{Item, Value as Toml};
use rig_harness::harness_protocol::{config, fs};
use rig_nodes::SettingsEdit;
use serde_json::Value;

struct Change {
    meta: Value,
    after: String,
    path: Vec<String>,
    inverse: Option<Option<Toml>>,
}
use serde_json::json;

pub(super) struct Form {
    path: PathBuf,
    readers: Settings,
    history: VecDeque<Change>,
    // A public revision must not be a guessable hash of credentials.
    seen: Option<(String, String)>,
}

impl Form {
    pub(super) fn new(path: PathBuf, readers: Settings) -> Self {
        Self {
            path,
            readers,
            history: VecDeque::new(),
            seen: None,
        }
    }
    pub(super) fn read(&mut self, known: Option<&str>) -> Reply {
        let Ok(file) = fs::optional(fs::read_to_string(&self.path)) else {
            return Reply::Rejected(Reject::Invalid);
        };
        let text = file.unwrap_or_default();
        let hash = content_hash(text.as_bytes()).0;
        if let Some((before, revision)) = &self.seen
            && *before == hash
            && Some(revision.as_str()) == known
        {
            return Reply::Settings(json!({"revision":revision}));
        }
        let file = Settings::from_toml(&text);
        if !file.problems().is_empty() {
            return Reply::Rejected(Reject::Invalid);
        }
        if self.seen.as_ref().is_none_or(|(before, _)| *before != hash) {
            self.seen = Some((hash.clone(), uuid::Uuid::new_v4().to_string()));
        }
        let revision = self.seen.as_ref().map(|(_, rev)| rev);
        let history: Vec<_> = self.history.iter().map(|change| &change.meta).collect();
        let undo = self
            .history
            .back()
            .is_some_and(|last| last.after == hash && last.inverse.is_some());
        let data = json!({"revision":revision,"changes":true,"sections":self.readers.sections(&file),"history":history,"undo":undo});
        if data.to_string().len() > 500 * 1024 {
            return Reply::Rejected(Reject::Invalid);
        }
        Reply::Settings(data)
    }
}

#[derive(Clone, Copy)]
enum Failure {
    Invalid,
    Conflict,
    File,
    Denied,
}

impl From<config::Error> for Failure {
    fn from(_: config::Error) -> Self {
        Self::File
    }
}

fn value(kind: &str, input: Value) -> Result<Toml, Failure> {
    match (kind, input) {
        ("switch", Value::Bool(b)) => Ok(b.into()),
        ("text" | "choice", Value::String(s)) => Ok(s.into()),
        ("number", Value::Number(n)) if n.is_f64() => {
            n.as_f64().map(Toml::from).ok_or(Failure::Invalid)
        }
        ("number", Value::Number(n)) => n.as_i64().map(Toml::from).ok_or(Failure::Invalid),
        ("list", Value::Array(list)) => {
            let mut array = config::toml_edit::Array::new();
            for item in list {
                array.push(item.as_str().ok_or(Failure::Invalid)?);
            }
            Ok(Toml::Array(array))
        }
        _ => Err(Failure::Invalid),
    }
}

fn replace(
    file: &mut config::SettingsFile,
    path: &[String],
    next: Option<Toml>,
) -> Result<Option<Toml>, Failure> {
    let [section, tail @ ..] = path else {
        return Err(Failure::Invalid);
    };
    let (key, parents) = tail.split_last().ok_or(Failure::Invalid)?;
    let mut table = config::table(&mut file.document, section).ok_or(Failure::Invalid)?;
    for name in parents {
        if !table.contains_key(name) {
            table.insert(name, Item::Table(config::toml_edit::Table::new()));
        }
        table = table
            .get_mut(name)
            .and_then(Item::as_table_like_mut)
            .ok_or(Failure::Invalid)?;
    }
    let old = table
        .get(key)
        .map(|item| item.as_value().cloned().ok_or(Failure::Invalid))
        .transpose()?;
    if let Some(mut new) = next {
        if let Some(Item::Value(current)) = table.get_mut(key) {
            *new.decor_mut() = current.decor().clone();
            *current = new;
        } else {
            table.insert(key, Item::Value(new));
        }
    } else {
        table.remove(key);
    }
    Ok(old)
}

impl Form {
    pub(super) fn edit(
        &mut self,
        peer: String,
        id: String,
        page: String,
        edit: SettingsEdit,
        valid: impl Fn() -> bool,
    ) -> Reply {
        let fail = |why: &str, text: &str, path: &[String]| {
            Reply::Command(json!({"error":{"why":why,"text":text,"path":path}}))
        };
        if id.is_empty() || id.len() > 128 || page.len() > 128 {
            return Reply::Rejected(Reject::Invalid);
        }
        if self.history.iter().any(|c| {
            c.meta.get("peer").and_then(Value::as_str) == Some(peer.as_str())
                && c.meta.get("id").and_then(Value::as_str) == Some(id.as_str())
        }) {
            return self.read(None);
        }
        let (revision, path, input, undo) = match edit {
            SettingsEdit::Set {
                revision,
                path,
                value,
            } => (revision, path, Some(value), false),
            SettingsEdit::Reset { revision, path } => (revision, path, None, false),
            SettingsEdit::Undo { revision } => {
                let Some(last) = self.history.back() else {
                    return fail("invalid", "No edit to undo.", &[]);
                };
                (revision, last.path.clone(), None, true)
            }
        };
        let result = config::edit(&self.path, |file| {
            let raw = || {
                fs::optional(fs::read_to_string(&self.path))
                    .map(Option::unwrap_or_default)
                    .map_err(|_| Failure::File)
            };
            let before = raw()?;
            let hash = content_hash(before.as_bytes()).0;
            if !self
                .seen
                .as_ref()
                .is_some_and(|(expected, token)| *expected == hash && *token == revision)
            {
                return Err(Failure::Conflict);
            }
            let section = path.first().ok_or(Failure::Invalid)?;
            let current = Settings::from_toml(&before);
            let field = self
                .readers
                .sections(&current)
                .into_iter()
                .flat_map(|s| s.fields)
                .find(|f| f.path == path && f.kind != "unsupported")
                .ok_or(Failure::Invalid)?;
            if section == "page" && path.get(1).is_some_and(|name| name == "tool_approvals") {
                return Err(Failure::Denied);
            }
            let next = if undo {
                self.history
                    .back()
                    .filter(|last| last.after == hash && !field.secret)
                    .and_then(|last| last.inverse.clone())
                    .ok_or(Failure::Conflict)?
            } else {
                input.map(|x| value(field.kind, x)).transpose()?
            };
            let old = replace(file, &path, next)?;
            let after = file.document.to_string();
            if !self.readers.accepts(&Settings::from_toml(&after), section) {
                return Err(Failure::Invalid);
            }
            if !valid() {
                return Err(Failure::Denied);
            }
            if raw()? != before {
                return Err(Failure::Conflict);
            }
            let at = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let change = Change {
                meta: json!({"peer":peer,"id":id,"page":page,"path":path,"at":at,"undo":undo}),
                after: content_hash(after.as_bytes()).0,
                path: path.clone(),
                inverse: (!field.secret).then_some(old),
            };
            Ok((before != after, change))
        });
        match result {
            Ok((changed, change)) => {
                if changed {
                    if self.history.len() == 32 {
                        self.history.pop_front();
                    }
                    self.history.push_back(change);
                }
                self.read(None)
            }
            Err(Failure::Invalid) => {
                fail("invalid", "That setting or value is not supported.", &path)
            }
            Err(Failure::Conflict) => fail(
                "conflict",
                "Settings changed. Read them again before editing.",
                &path,
            ),
            Err(Failure::File) => fail("file", "Could not update settings.toml.", &path),
            Err(Failure::Denied) => Reply::Rejected(Reject::Denied),
        }
    }
}
