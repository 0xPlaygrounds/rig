//! Where sessions are kept, read once from `--session-db` or `[db_sessions]`
//! into a [`DbBackend`]. A password is refused on the command line and in
//! `settings.toml`, and no error, `Debug` or `Display` repeats what was
//! given: a database URL is shown as its [`RedactedUrl`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use bevy_ecs::prelude::Resource;
use rig_harness::harness_protocol::secret_variable;
use rig_harness::prelude::Secrets;
use serde::Deserialize;
use serde::de::IgnoredAny;
use url::Url;

/// The query parameters a Postgres URL may carry. `password` is refused,
/// and so is any other: the driver logs one it does not know with its
/// value, and `host`, `port`, `dbname` or `user` there would connect to
/// other than what [`RedactedUrl`] shows.
const PARAMETERS: &[&str] = &[
    "sslmode",
    "sslrootcert",
    "sslcert",
    "sslkey",
    "application_name",
];

/// The storage that keeps every session: a SQLite file or a Postgres
/// database.
#[derive(Clone, PartialEq, Eq)]
pub enum DbBackend {
    /// The SQLite database at this absolute path.
    Sqlite {
        /// The database file.
        path: PathBuf,
    },
    /// The Postgres database this URL names.
    Postgres {
        /// What is shown of it.
        shown: RedactedUrl,
        /// The URL connected to, which may hold a password when it came
        /// from a secret.
        url: ConnectUrl,
    },
}

impl DbBackend {
    /// The backend's name, as the session directory's marker holds it.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Sqlite { .. } => "sqlite",
            Self::Postgres { .. } => "postgres",
        }
    }

    /// What the session directory's marker names this database by: the
    /// SQLite file's canonical path, or the Postgres URL as shown, never a
    /// password.
    pub(crate) fn identity(&self) -> String {
        match self {
            Self::Sqlite { path } => {
                let canonical = fs::canonicalize(path).ok().or_else(|| {
                    let dir = fs::canonicalize(path.parent()?).ok()?;
                    Some(dir.join(path.file_name()?))
                });
                canonical
                    .unwrap_or_else(|| path.clone())
                    .display()
                    .to_string()
            }
            Self::Postgres { shown, .. } => shown.effective().to_string(),
        }
    }

    /// What an error must never repeat, longest first: the URL connected
    /// to, its password and every `password` query value, each as written
    /// and decoded.
    pub(crate) fn hidden(&self) -> Vec<String> {
        let Self::Postgres { url, .. } = self else {
            return Vec::new();
        };
        let spec = url.0.as_str();
        let mut hidden = BTreeSet::from([spec.to_owned()]);
        // The password as written, between the scheme and the host.
        let authority = spec.split_once("://").map_or("", |(_, rest)| rest);
        let authority = authority.split(['/', '?', '#']).next().unwrap_or_default();
        if let Some((userinfo, _)) = authority.rsplit_once('@')
            && let Some((_, password)) = userinfo.split_once(':')
        {
            hidden.extend([password.to_owned(), decode(password)]);
        }
        let query = spec.split_once('?').map_or("", |(_, query)| query);
        let query = query.split('#').next().unwrap_or_default();
        for pair in query.split('&') {
            if let Some((key, value)) = pair.split_once('=')
                && decode(&key.replace('+', " ")) == "password"
            {
                hidden.extend([value.to_owned(), decode(value)]);
            }
        }
        if let Ok(parsed) = Url::parse(spec) {
            if let Some(password) = parsed.password() {
                hidden.extend([password.to_owned(), decode(password)]);
            }
            let values = parsed.query_pairs().filter(|(key, _)| key == "password");
            hidden.extend(values.map(|(_, value)| value.into_owned()));
        }
        let mut hidden: Vec<String> = hidden.into_iter().filter(|it| !it.is_empty()).collect();
        hidden.sort_by_key(|it| std::cmp::Reverse(it.len()));
        hidden
    }
}

impl fmt::Display for DbBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sqlite { path } => write!(f, "sqlite {}", path.display()),
            Self::Postgres { shown, .. } => write!(f, "{shown}"),
        }
    }
}

impl fmt::Debug for DbBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DbBackend({self})")
    }
}

/// A Postgres URL to connect to. Its `Debug` shows nothing of it and it
/// has no `Display`.
#[derive(Clone, PartialEq, Eq)]
pub struct ConnectUrl(String);

impl ConnectUrl {
    /// The URL itself, for the driver alone.
    pub(crate) fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ConnectUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ConnectUrl(..)")
    }
}

/// What may be shown of a database URL: its scheme, user, host, port and
/// database, never a password or query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RedactedUrl {
    scheme: String,
    username: Option<String>,
    host: Option<String>,
    port: Option<u16>,
    database: Option<String>,
}

impl RedactedUrl {
    fn of(url: &Url) -> Self {
        let given = |part: &str| (!part.is_empty()).then(|| decode(part));
        Self {
            scheme: url.scheme().to_owned(),
            username: given(url.username()),
            host: url.host_str().map(str::to_owned),
            port: url.port(),
            database: given(url.path().trim_start_matches('/')),
        }
    }

    /// Fills omitted connection fields from libpq environment defaults so
    /// the marker distinguishes databases selected via `PGDATABASE`/`PGHOST`.
    fn effective(&self) -> Self {
        let env = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        Self {
            scheme: self.scheme.clone(),
            username: self.username.clone().or_else(|| env("PGUSER")),
            host: self.host.clone().or_else(|| env("PGHOST")),
            port: self
                .port
                .or_else(|| env("PGPORT").and_then(|port| port.parse().ok())),
            database: self.database.clone().or_else(|| env("PGDATABASE")),
        }
    }
}

impl fmt::Display for RedactedUrl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}://", self.scheme)?;
        if let Some(username) = &self.username {
            write!(f, "{username}@")?;
        }
        f.write_str(self.host.as_deref().unwrap_or_default())?;
        if let Some(port) = self.port {
            write!(f, ":{port}")?;
        }
        match &self.database {
            Some(database) => write!(f, "/{database}"),
            None => Ok(()),
        }
    }
}

/// Where a setting came from, as an error names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// `--session-db`.
    Flag,
    /// `[db_sessions] sqlite`.
    Sqlite,
    /// `[db_sessions] postgres`.
    Postgres,
    /// The secret `[db_sessions] url_secret` names.
    Secret,
}

impl fmt::Display for Origin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Flag => "--session-db",
            Self::Sqlite => "[db_sessions] sqlite",
            Self::Postgres => "[db_sessions] postgres",
            Self::Secret => "the secret [db_sessions] url_secret names",
        })
    }
}

/// Why the backend settings were refused. None repeats a value given.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// A password on the command line or in `settings.toml`.
    #[error(
        "{0} holds a password, which must stay off the command line and out of settings.toml: \
         put the whole URL in a secret ([db_sessions] url_secret = \"NAME\", given as \
         RIG_SECRET_NAME), or the password in PGPASSWORD or ~/.pgpass"
    )]
    InlinePassword(Origin),
    /// An empty value.
    #[error("{0} is empty")]
    Empty(Origin),
    /// A URL that does not parse, with the parser's fixed reason.
    #[error("{0} is not a database URL: {1}")]
    Invalid(Origin, String),
    /// `db_sessions` that is not a table.
    #[error("[db_sessions] must be a table, such as [db_sessions] sqlite = \"sessions.db\"")]
    NotTable,
    /// A value naming neither backend.
    #[error("{0} must be sqlite:PATH or a postgres:// URL")]
    UnknownScheme(Origin),
    /// A query parameter rig does not pass on.
    #[error("{0} has a query parameter that is not one of {list}", list = PARAMETERS.join(", "))]
    UnsupportedParameter(Origin),
    /// More than one of `sqlite`, `postgres` and `url_secret`.
    #[error("[db_sessions] sets {0}; set only one of sqlite, postgres and url_secret")]
    Conflict(&'static str),
    /// A key that is not a string.
    #[error("[db_sessions] {0} must be a string")]
    NotText(&'static str),
    /// A key the table does not have.
    #[error("[db_sessions] has an unknown key; its keys are sqlite, postgres and url_secret")]
    UnknownKey,
    /// A secret name that is not one.
    #[error("[db_sessions] url_secret must be lowercase letters, digits, `-` and `_`")]
    BadSecretName,
    /// The secret `url_secret` names was not given.
    #[error("the secret `{name}` that [db_sessions] url_secret names is not given: set {variable}")]
    MissingSecret {
        /// The secret's name.
        name: String,
        /// The variable that gives it.
        variable: String,
    },
}

/// `[db_sessions]` in `settings.toml`, as written: every value is read as
/// it is, a table or not, so no parse error repeats one, and checked by
/// [`resolve`]. Its `Debug` names the keys set, never their values.
#[derive(rig_harness::rig_core::schemars::JsonSchema, Resource, Deserialize, Default)]
#[schemars(crate = "rig_harness::rig_core::schemars", with = "Table")]
#[serde(transparent)]
pub struct DbSessionsSettings(Shape);

/// `db_sessions` as written: a table, or anything else.
#[derive(Deserialize)]
#[serde(untagged)]
enum Shape {
    Table(Table),
    NotTable(IgnoredAny),
}

impl Default for Shape {
    fn default() -> Self {
        Self::Table(Table::default())
    }
}

/// The `[db_sessions]` table, each value as written.
#[derive(rig_harness::rig_core::schemars::JsonSchema, Deserialize, Default)]
#[schemars(crate = "rig_harness::rig_core::schemars")]
#[serde(default)]
struct Table {
    #[schemars(with = "Option<String>")]
    sqlite: Option<Raw>,
    #[schemars(with = "Option<String>")]
    postgres: Option<Raw>,
    #[schemars(with = "Option<String>")]
    url_secret: Option<Raw>,
    #[serde(flatten)]
    #[schemars(skip)]
    other: BTreeMap<String, IgnoredAny>,
}

impl fmt::Debug for DbSessionsSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Shape::Table(table) = &self.0 else {
            return f.write_str("NotTable");
        };
        let set = [
            ("sqlite", table.sqlite.is_some()),
            ("postgres", table.postgres.is_some()),
            ("url_secret", table.url_secret.is_some()),
        ];
        let keys = set.into_iter().filter_map(|(key, set)| set.then_some(key));
        f.debug_set().entries(keys).finish()
    }
}

/// A value as written: a string, or anything else.
#[derive(Deserialize)]
#[serde(untagged)]
enum Raw {
    Text(String),
    Other(IgnoredAny),
}

/// The text of `raw`, the key `key`.
fn text<'a>(raw: Option<&'a Raw>, key: &'static str) -> Result<Option<&'a str>, ConfigError> {
    match raw {
        None => Ok(None),
        Some(Raw::Text(text)) => Ok(Some(text)),
        Some(Raw::Other(_)) => Err(ConfigError::NotText(key)),
    }
}

/// The backend `--session-db` (`flag`) or `settings` names, if any: the
/// flag over the settings. A relative SQLite path is under `home` in the
/// settings and under `cwd` on the command line; a secret's value is read
/// from `secrets`. The settings are checked even when the flag is given,
/// but the secret they name is then neither read nor needed.
///
/// # Errors
///
/// [`ConfigError`]: a password outside a secret, an empty, unknown or
/// ambiguous value, an unknown key, settings that are not a table, or a
/// secret not given.
pub fn resolve(
    flag: Option<&str>,
    settings: &DbSessionsSettings,
    secrets: &Secrets,
    home: &Path,
    cwd: impl FnOnce() -> PathBuf,
) -> Result<Option<DbBackend>, ConfigError> {
    let Shape::Table(table) = &settings.0 else {
        return Err(ConfigError::NotTable);
    };
    if !table.other.is_empty() {
        return Err(ConfigError::UnknownKey);
    }
    let sqlite = text(table.sqlite.as_ref(), "sqlite")?;
    let postgres = text(table.postgres.as_ref(), "postgres")?;
    let secret = text(table.url_secret.as_ref(), "url_secret")?;
    let from_settings = match (sqlite, postgres, secret) {
        (None, None, None) => None,
        (Some(path), None, None) => Some(sqlite_path(Origin::Sqlite, path, home)?),
        (None, Some(url), None) => Some(postgres_url(Origin::Postgres, url, false)?),
        (None, None, Some(name)) => {
            check_secret_name(name)?;
            None
        }
        (Some(_), Some(_), _) => return Err(ConfigError::Conflict("both sqlite and postgres")),
        (_, _, Some(_)) => return Err(ConfigError::Conflict("url_secret with a URL or path")),
    };
    match (flag, secret) {
        (Some(spec), _) => parse_spec(Origin::Flag, spec, &cwd(), false).map(Some),
        (None, Some(name)) => from_secret(name, secrets, home).map(Some),
        (None, None) => Ok(from_settings),
    }
}

/// Refuses a secret name that is not one.
fn check_secret_name(name: &str) -> Result<(), ConfigError> {
    let valid = !name.is_empty()
        && (name.chars()).all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "-_".contains(c));
    valid.then_some(()).ok_or(ConfigError::BadSecretName)
}

/// The backend the secret `name` holds the URL of.
fn from_secret(name: &str, secrets: &Secrets, home: &Path) -> Result<DbBackend, ConfigError> {
    check_secret_name(name)?;
    let Some(spec) = secrets.get(name) else {
        return Err(ConfigError::MissingSecret {
            name: name.to_owned(),
            variable: secret_variable(name),
        });
    };
    parse_spec(Origin::Secret, spec, home, true)
}

/// `sqlite:PATH` (also `sqlite://PATH`) or a `postgres://` URL, a relative
/// path under `base`; a password only with `password`.
pub(crate) fn parse_spec(
    origin: Origin,
    spec: &str,
    base: &Path,
    password: bool,
) -> Result<DbBackend, ConfigError> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err(ConfigError::Empty(origin));
    }
    if let Some(path) = spec.strip_prefix("sqlite:") {
        return sqlite_path(origin, path.strip_prefix("//").unwrap_or(path), base);
    }
    postgres_url(origin, spec, password)
}

/// The SQLite file at `path`, under `base` when relative.
fn sqlite_path(origin: Origin, path: &str, base: &Path) -> Result<DbBackend, ConfigError> {
    let path = path.trim();
    if path.is_empty() {
        return Err(ConfigError::Empty(origin));
    }
    Ok(DbBackend::Sqlite {
        path: base.join(path),
    })
}

/// The Postgres database `spec` names; a password only with `password`.
fn postgres_url(origin: Origin, spec: &str, password: bool) -> Result<DbBackend, ConfigError> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err(ConfigError::Empty(origin));
    }
    let scheme = spec.split_once("://").map(|(scheme, _)| scheme);
    if !matches!(scheme, Some("postgres" | "postgresql")) {
        return Err(ConfigError::UnknownScheme(origin));
    }
    let url =
        Url::parse(spec).map_err(|failure| ConfigError::Invalid(origin, failure.to_string()))?;
    let mut keys = url.query_pairs().map(|(key, _)| key);
    if !password && (url.password().is_some() || keys.any(|key| key == "password")) {
        return Err(ConfigError::InlinePassword(origin));
    }
    let known = |key: &str| PARAMETERS.contains(&key) || (password && key == "password");
    if !url.query_pairs().all(|(key, _)| known(&key)) {
        return Err(ConfigError::UnsupportedParameter(origin));
    }
    Ok(DbBackend::Postgres {
        shown: RedactedUrl::of(&url),
        url: ConnectUrl(spec.to_owned()),
    })
}

/// `part` of a URL, percent-decoded.
fn decode(part: &str) -> String {
    percent_encoding::percent_decode_str(part)
        .decode_utf8_lossy()
        .into_owned()
}
