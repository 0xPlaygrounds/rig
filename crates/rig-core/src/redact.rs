//! Finding and redacting secrets in text a host logs, shows or shares: API keys and tokens by
//! their known shapes, private key blocks, and values assigned to secret-named variables.
//!
//! A shape matches only where a token starts, so the same letters inside a word or a base64
//! blob are not a key. A secret with neither a known shape nor a telling name, such as a
//! password in prose, is not found.
//!
//! ```
//! use rig_core::redact;
//!
//! let line = "export ANTHROPIC_API_KEY=sk-ant-api03-abcdefghijklmnopqrstuvwxyz";
//! assert!(redact::has_secret(line));
//! assert_eq!(redact::text(line), "export ANTHROPIC_API_KEY=[REDACTED]");
//! assert_eq!(redact::text("nothing to hide"), "nothing to hide");
//! ```

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};

#[cfg(test)]
mod tests;

/// What [`text`] and [`json`] put in place of a secret.
pub const REDACTED: &str = "[REDACTED]";

/// What kind of secret a [`SecretMatch`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Kind {
    /// An OpenAI API key: `sk-`, `sk-proj-` or `sk-svcacct-`.
    OpenAiApiKey,
    /// An Anthropic API key: `sk-ant-`.
    AnthropicApiKey,
    /// A Google API key: `AIza`.
    GoogleApiKey,
    /// An AWS access key id: `AKIA` or `ASIA`.
    AwsAccessKey,
    /// A GitHub token: `ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_` or
    /// `github_pat_`.
    GitHubToken,
    /// A GitLab personal access token: `glpat-`.
    GitLabToken,
    /// A Slack token: `xoxa-`, `xoxb-`, `xoxp-`, `xoxr-` or `xoxs-`.
    SlackToken,
    /// A Stripe secret or restricted key: `sk_live_`, `sk_test_`,
    /// `rk_live_` or `rk_test_`.
    StripeKey,
    /// A Hugging Face access token: `hf_`.
    HuggingFaceToken,
    /// A JSON Web Token, such as an OAuth access or id token: a base64url
    /// header and payload, each a JSON object (`eyJ…`), and a signature,
    /// joined by `.`; the signature may be empty.
    JsonWebToken,
    /// A PEM private key block, `-----BEGIN … PRIVATE KEY-----` through its
    /// end line, or through the end of the text when it has none.
    PrivateKey,
    /// A value assigned to a name that says it is secret, `NAME=value` or
    /// `NAME: value`: the name in upper snake case and, or ending in,
    /// `SECRET`, `TOKEN`, `PASSWORD`, `PASSWD`, `API_KEY`, `ACCESS_KEY`,
    /// `SECRET_KEY` or `PRIVATE_KEY` (so `AWS_SECRET_ACCESS_KEY` and
    /// `GITHUB_TOKEN`, not `MAX_TOKENS` or `TOKEN_COUNT`). The value runs
    /// to its closing quote when quoted, else to whitespace, a quote, `,`,
    /// `;` or `&` (the next assignment of a query string), less a sentence's
    /// closing `.`, `,`, `:`, `!`, `?` or `)` unless that leaves it too
    /// short; one of at most
    /// 7 characters, all digits, starting with `$` (a reference such as
    /// `$GITHUB_TOKEN`), with characters other than printable ASCII (a
    /// placeholder such as `‹SECRET_1›`), or one holding [`REDACTED`] is
    /// not a secret, so redacting text again changes nothing.
    /// Only the value is the secret.
    Assigned,
}

impl Kind {
    /// The kind's name, such as `OpenAI API key`.
    pub fn name(self) -> &'static str {
        match self {
            Self::OpenAiApiKey => "OpenAI API key",
            Self::AnthropicApiKey => "Anthropic API key",
            Self::GoogleApiKey => "Google API key",
            Self::AwsAccessKey => "AWS access key",
            Self::GitHubToken => "GitHub token",
            Self::GitLabToken => "GitLab token",
            Self::SlackToken => "Slack token",
            Self::StripeKey => "Stripe key",
            Self::HuggingFaceToken => "Hugging Face token",
            Self::JsonWebToken => "JSON Web Token",
            Self::PrivateKey => "private key",
            Self::Assigned => "assigned secret",
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A secret [`find`] found: its kind, and where it is in the text, in
/// bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecretMatch {
    /// What kind of secret it is.
    pub kind: Kind,
    /// Where it is in the text searched.
    pub range: Range<usize>,
}

/// Byte classification table: bit 0 (`1`) marks ASCII token bytes
/// (`[A-Za-z0-9_-]`); bit 1 (`2`) marks additional bytes kept inside a held
/// trailing word in [`settled`] (`.`, `+`, `/`).
#[rustfmt::skip]
const BYTE_CLASS: [u8; 256] = [
    // 0x00..0x0f
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // 0x10..0x1f
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    // 0x20..0x2f: '+' (0x2b), '-' (0x2d), '.' (0x2e), '/' (0x2f)
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 2, 2,
    // 0x30..0x3f: '0'..='9' (0x30..=0x39)
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0,
    // 0x40..0x4f: 'A'..='O' (0x41..=0x4f)
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    // 0x50..0x5f: 'P'..='Z' (0x50..=0x5a), '_' (0x5f)
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1,
    // 0x60..0x6f: 'a'..='o' (0x61..=0x6f)
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    // 0x70..0x7f: 'p'..='z' (0x70..=0x7a)
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
    // 0x80..0xff
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

#[inline]
fn is_word_keep_byte(byte: u8) -> bool {
    BYTE_CLASS.get(usize::from(byte)).copied().unwrap_or(0) != 0
}

/// Every secret in `input`, in order and not overlapping.
///
/// ```
/// use rig_core::redact::{self, Kind};
///
/// let found: Vec<_> = redact::find("id AKIA0123456789ABCDEF here").collect();
/// assert_eq!(found.len(), 1);
/// assert_eq!(found[0].kind, Kind::AwsAccessKey);
/// assert_eq!(found[0].range, 3..23);
/// ```
pub fn find(input: &str) -> impl Iterator<Item = SecretMatch> + '_ {
    // Bytes, not chars: every token character is ASCII, so a token starts
    // on a char boundary, and the bytes of any other character are skipped.
    let bytes = input.as_bytes();
    let mut at = 0;
    // Where the last secret ended: what follows it starts a token, as it
    // does after the secret is redacted, so redacting twice finds nothing new.
    let mut ended = 0;
    std::iter::from_fn(move || {
        while let Some(&byte) = bytes.get(at) {
            if !is_token_byte(byte) {
                at += 1;
                continue;
            }
            let rest = bytes.get(at..).unwrap_or_default();
            let len = rest
                .iter()
                .position(|&byte| !is_token_byte(byte))
                .unwrap_or(rest.len());
            if len >= 5 {
                let token = rest.get(..len).unwrap_or_default();
                let next = bytes.get(at + len).copied();
                let candidate = (len >= 10 && may_be_shaped(token))
                    || (may_be_named(token)
                        && matches!(next, Some(b'=' | b':' | b' ' | b'\t' | b'"' | b'\'')));
                if candidate
                    && (starts_token(input, at) || at == ended)
                    && let Some(rest_str) = input.get(at..)
                {
                    let found = secret_at_with_len(rest_str, len).map(|(kind, len)| (kind, 0..len));
                    let found =
                        found.or_else(|| Some((Kind::Assigned, assigned_with_len(rest_str, len)?)));
                    if let Some((kind, range)) = found {
                        let range = at + range.start..at + range.end;
                        (at, ended) = (range.end, range.end);
                        return Some(SecretMatch { kind, range });
                    }
                }
            }
            // A token's tail starts no key, so skip to the token's end.
            at += len;
        }
        None
    })
}

/// Whether `input` holds a secret.
pub fn has_secret(input: &str) -> bool {
    find(input).next().is_some()
}

/// `input` with every secret replaced by [`REDACTED`]; borrowed when it has
/// none.
pub fn text(input: &str) -> Cow<'_, str> {
    text_with(input, |_| REDACTED.to_owned())
}

/// `input` with every secret replaced by what `replace` gives for it, such
/// as a placeholder that names it; borrowed when it has none.
pub fn text_with(input: &str, mut replace: impl FnMut(&str) -> String) -> Cow<'_, str> {
    let mut found = find(input).peekable();
    if found.peek().is_none() {
        return Cow::Borrowed(input);
    }
    let mut out = String::with_capacity(input.len());
    let mut from = 0;
    for secret in found {
        out.push_str(input.get(from..secret.range.start).unwrap_or_default());
        from = secret.range.end;
        out.push_str(&replace(input.get(secret.range).unwrap_or_default()));
    }
    out.push_str(input.get(from..).unwrap_or_default());
    Cow::Owned(out)
}

/// The most a [`Streamed`] holds back, in bytes: a private key block, the
/// longest secret, is a few kilobytes.
const HELD_MOST: usize = 16 * 1024;

/// A text that arrives in pieces, such as a streamed reply, cut where no
/// secret crosses: what [`Self::push`] and [`Self::finish`] return, each
/// redacted on its own, joined, is the pieces joined redacted. It holds back
/// only what a later piece may still make part of a secret, and at most
/// 16 KiB.
///
/// ```
/// use rig_core::redact::{self, Streamed};
///
/// let mut streamed = Streamed::default();
/// let mut shown = String::new();
/// for piece in ["export GITHUB_TOKEN=gh", "p_abcdefghijklmnopqrstuvwxyz0123456789\nnext "] {
///     shown += &redact::text(&streamed.push(piece));
/// }
/// shown += &redact::text(&streamed.finish());
/// assert_eq!(shown, "export GITHUB_TOKEN=[REDACTED]\nnext ");
/// ```
#[derive(Clone, Debug, Default)]
pub struct Streamed {
    /// What came and was not returned yet.
    held: String,
}

impl Streamed {
    /// Takes `piece` and returns what no later piece can change.
    pub fn push(&mut self, piece: &str) -> String {
        if self.held.is_empty() {
            let cut = settled(piece);
            if cut == 0 {
                self.held.push_str(piece);
                return String::new();
            }
            if cut == piece.len() {
                return piece.to_owned();
            }
            self.held.push_str(piece.get(cut..).unwrap_or_default());
            return piece.get(..cut).unwrap_or_default().to_owned();
        }
        self.held.push_str(piece);
        let cut = settled(&self.held);
        if cut == 0 {
            return String::new();
        }
        if cut == self.held.len() {
            return std::mem::take(&mut self.held);
        }
        let out = self.held.get(..cut).unwrap_or_default().to_owned();
        self.held.drain(..cut);
        out
    }

    /// Returns what it still holds: the text ended.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// Whether `line` contains any of [`SECRET_NAMES`] not immediately followed by
/// a token character, in a single pass.
fn has_secret_name_in_line(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut idx = 0;
    while idx < bytes.len() {
        let Some(&b) = bytes.get(idx) else {
            break;
        };
        if matches!(b, b'T' | b'N' | b'D' | b'Y')
            && bytes.get(idx + 1).is_none_or(|&next| !is_token_byte(next))
            && let Some(prefix) = line.get(..=idx)
        {
            let matched = match b {
                b'T' => prefix.ends_with("SECRET"),
                b'N' => prefix.ends_with("TOKEN"),
                b'D' => prefix.ends_with("PASSWORD") || prefix.ends_with("PASSWD"),
                b'Y' => {
                    prefix.ends_with("API_KEY")
                        || prefix.ends_with("ACCESS_KEY")
                        || prefix.ends_with("SECRET_KEY")
                        || prefix.ends_with("PRIVATE_KEY")
                }
                _ => false,
            };
            if matched {
                return true;
            }
        }
        idx += 1;
    }
    false
}

/// How much of `input`, a text that may still grow, no secret found in the
/// grown text can cross: up to the last run of key characters, the line
/// that names a secret, or the line of a secret that runs to the end, such
/// as a private key block. At most [`HELD_MOST`] bytes stay held.
fn settled(input: &str) -> usize {
    // Every kept character (`is_token_char`, `.`, `+`, `/`) is ASCII, so the
    // rightmost byte outside `WORD_KEEP_BYTE` is either ASCII or the last UTF-8
    // continuation byte of a non-ASCII char; `at + 1` is always a char boundary.
    let word = input
        .as_bytes()
        .iter()
        .rposition(|&b| !is_word_keep_byte(b))
        .map_or(0, |at| at + 1);
    let line_of = |at: usize| {
        input
            .get(..at)
            .and_then(|before| before.rfind('\n'))
            .map_or(0, |at| at + 1)
    };
    let line = line_of(input.len());
    let last = input.get(line..).unwrap_or_default();
    let mut cut = word;
    if cut > line && (has_secret_name_in_line(last) || last.contains("-----BEGIN ")) {
        cut = line;
    }
    let least = input.len().saturating_sub(HELD_MOST);
    let mut found_iter = find(input);
    let Some(first) = found_iter.next() else {
        return input.ceil_char_boundary(cut.max(least));
    };
    let mut found = vec![first];
    found.extend(found_iter);
    // A secret that reaches the end may still grow, as a block not yet ended.
    for found in found.iter().rev() {
        let past = cut < found.range.end || found.range.end == input.len();
        if found.range.start < cut && past {
            cut = line_of(found.range.start);
        }
    }
    let cut = input.ceil_char_boundary(cut.max(least));
    // A whole secret the bound cuts through goes out whole, so it is
    // redacted as in the whole text: an assigned value with its name before
    // it and its closing quote after it.
    let whole = |found: &SecretMatch| {
        let (start, end) = (found.range.start, found.range.end);
        if found.kind != Kind::Assigned {
            return start..end;
        }
        let before = input.get(..start).unwrap_or_default();
        let named = before.trim_end_matches(['=', ':', '"', '\'', ' ', '\t']);
        let quoted = input
            .get(end..)
            .is_some_and(|after| after.starts_with(['"', '\'']));
        named.trim_end_matches(is_token_char).len()..end + usize::from(quoted)
    };
    let through = found
        .iter()
        .map(whole)
        .find(|whole| whole.start < cut && cut < whole.end && whole.end < input.len());
    through.map_or(cut, |whole| whole.end)
}

/// Every string in `value` redacted as [`text`] redacts it, and one that
/// holds a JSON object or array (it starts with `{` or `[`), such as a
/// provider's raw tool-call arguments, as that JSON too: an escape such as
/// `\n` would hide where a secret starts. Such a string is written back as
/// its redacted JSON, then redacted as text once more for a secret that
/// spans its syntax, such as a number under a secret-named key; that pass
/// may leave it no longer JSON. A string that holds a JSON scalar or no
/// JSON is redacted as text only. Whether any was. Object keys are left as
/// they are, but those of an object a string holds, which are text of that
/// string; the string under a key named as a secret is redacted whole, as
/// [`Kind::Assigned`] is in text.
pub fn json(value: &mut Value) -> bool {
    json_with(value, &mut Plain)
}

/// How [`json_with`] redacts: what a secret becomes, how a string is
/// redacted, and which values it leaves whole.
///
/// ```
/// use rig_core::redact::{self, Redactor};
/// use serde_json::json;
///
/// struct Numbered(Vec<String>);
///
/// impl Redactor for Numbered {
///     fn replace(&mut self, secret: &str) -> String {
///         self.0.push(secret.to_owned());
///         format!("<{}>", self.0.len())
///     }
/// }
///
/// let mut value = json!({ "DB_PASSWORD": "correct-horse-battery" });
/// assert!(redact::json_with(&mut value, &mut Numbered(Vec::new())));
/// assert_eq!(value, json!({ "DB_PASSWORD": "<1>" }));
/// ```
pub trait Redactor {
    /// What takes the place of `secret`: a secret [`find`] found, or the
    /// whole string under a key named as a secret.
    fn replace(&mut self, secret: &str) -> String;

    /// `input` with each secret replaced; borrowed when it has none. By
    /// default [`text_with`] and [`Self::replace`]; a redactor that also
    /// knows secrets by their value finds them here.
    fn text<'a>(&mut self, input: &'a str) -> Cow<'a, str> {
        text_with(input, |secret| self.replace(secret))
    }

    /// Whether the value under `key` in `object` is left whole, such as a
    /// file's base64, which a key's shape could match by chance. None is,
    /// by default.
    fn keeps(&self, object: &Map<String, Value>, key: &str) -> bool {
        let _ = (object, key);
        false
    }

    /// The part of the string `text` left whole, such as a `data:` URL's
    /// base64 after `;base64,`, in bytes on character boundaries; what is
    /// before and after it is redacted on its own. None is, by default.
    fn kept(&self, text: &str) -> Option<Range<usize>> {
        let _ = text;
        None
    }
}

/// [`json`], each string redacted as `redactor` says: an object or array a
/// string holds is redacted as that JSON, then as its text, and the string
/// under a key named as a secret is given to [`Redactor::replace`] whole,
/// but one with a part [`Redactor::kept`] leaves whole, which is redacted
/// as text around it. What [`Redactor::keeps`] and [`Redactor::kept`] leave
/// whole is never searched, in a string that holds JSON too, at any depth.
/// Whether any was.
pub fn json_with(value: &mut Value, redactor: &mut impl Redactor) -> bool {
    value_with(value, redactor, false, None)
}

/// What one JSON value left whole, by where in it, so an enclosing JSON
/// text leaves it whole too: the redactor alone cannot tell once strings
/// changed, and an equal value elsewhere is not left whole by it.
#[derive(Default)]
struct Written {
    /// Where the value being redacted is.
    at: Vec<Step>,
    /// The spans left whole of each string with any, such as JSON a string
    /// holds or a `data:` URL whose header was redacted.
    spans: HashMap<Vec<Step>, Vec<Range<usize>>>,
    /// Each field [`Redactor::keeps`] left whole: a changed sibling may no
    /// longer tell it.
    fields: HashSet<Vec<Step>>,
}

/// A step from a JSON value to one in it: a field by its key, or an item.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Step {
    Key(String),
    Index(usize),
}

impl Written {
    /// Notes `spans` of the string at [`Self::at`]; none is noted when empty.
    fn keep(&mut self, spans: Vec<Range<usize>>) {
        if !spans.is_empty() {
            self.spans.insert(self.at.clone(), spans);
        }
    }

    /// Moves what is noted under each field of the object at [`Self::at`]
    /// that `moved` renames to its new key.
    fn rename(&mut self, moved: &HashMap<String, String>) {
        let depth = self.at.len();
        let at = self.at.clone();
        let to = |mut path: Vec<Step>| {
            if path.starts_with(&at)
                && let Some(Step::Key(key)) = path.get_mut(depth)
                && let Some(name) = moved.get(key.as_str())
            {
                key.clone_from(name);
            }
            path
        };
        let spans = std::mem::take(&mut self.spans);
        self.spans = spans.into_iter().map(|(path, s)| (to(path), s)).collect();
        let fields = std::mem::take(&mut self.fields);
        self.fields = fields.into_iter().map(to).collect();
    }
}

/// The [`Redactor`] of [`json`]: each secret becomes [`REDACTED`].
struct Plain;

impl Redactor for Plain {
    fn replace(&mut self, _: &str) -> String {
        REDACTED.to_owned()
    }
}

/// [`json_with`], and the object keys redacted too when `keys` says so: the
/// keys of an object a string holds are text of that string. What is left
/// whole goes in `written`, by where it is from `written.at`, the place of
/// `value`.
fn value_with(
    value: &mut Value,
    redactor: &mut impl Redactor,
    keys: bool,
    mut written: Option<&mut Written>,
) -> bool {
    match value {
        Value::String(string) => {
            // A JSON object or array is redacted as the value it reads as,
            // keys and all, and written back: a secret that runs to the end
            // of its string, such as a cut-off private key, then ends with
            // that string and not with the JSON around it. The value written
            // back is searched as text again, but for what the redactor
            // keeps, for a secret its syntax splits, such as a known number.
            if string.trim_start().starts_with(['{', '['])
                && let Ok(mut inner) = serde_json::from_str::<Value>(string)
            {
                let mut left = Written::default();
                let changed = value_with(&mut inner, redactor, true, Some(&mut left));
                let mut cleaned = String::with_capacity(string.len());
                let mut kept = Vec::new();
                encode(&inner, &left, &mut Vec::new(), &mut cleaned, &mut kept);
                if let Some((rescanned, spans)) = text_around(&cleaned, &kept, redactor) {
                    return write(string, rescanned, spans, written);
                }
                // The raw text stays when it is what was written, or reads as
                // it with nothing kept, no key given twice (whose shadowed
                // value only the raw text holds) and no secret in it. Where
                // something is kept in another form, the cleaned text goes,
                // so the raw text is never searched near it.
                let raw = !changed
                    && (cleaned == *string
                        || (kept.is_empty()
                            && !duplicated(string)
                            && matches!(redactor.text(string), Cow::Borrowed(_))));
                if !raw {
                    return write(string, cleaned, kept, written);
                }
                if let Some(written) = written {
                    written.keep(kept);
                }
                return false;
            }
            let kept = redactor.kept(string);
            match text_around(string, kept.as_slice(), redactor) {
                Some((redacted, spans)) => write(string, redacted, spans, written),
                None => {
                    if let Some(written) = written {
                        written.keep(kept.into_iter().collect());
                    }
                    false
                }
            }
        }
        Value::Array(items) => items.iter_mut().enumerate().fold(false, |any, (at, item)| {
            let changed = if let Some(written) = written.as_deref_mut() {
                written.at.push(Step::Index(at));
                let changed = value_with(item, redactor, keys, Some(written));
                written.at.pop();
                changed
            } else {
                value_with(item, redactor, keys, None)
            };
            changed | any
        }),
        Value::Object(fields) => {
            let exempt: Option<HashSet<String>> =
                if fields.keys().any(|key| redactor.keeps(fields, key)) {
                    Some(
                        fields
                            .keys()
                            .filter(|key| redactor.keeps(fields, key))
                            .cloned()
                            .collect(),
                    )
                } else {
                    None
                };
            let mut any = false;
            for (key, field) in fields.iter_mut() {
                let is_exempt = exempt
                    .as_ref()
                    .is_some_and(|exempt| exempt.contains(key.as_str()));
                if let Some(written) = written.as_deref_mut() {
                    written.at.push(Step::Key(key.clone()));
                    any |= match field {
                        _ if is_exempt => {
                            written.fields.insert(written.at.clone());
                            false
                        }
                        Value::String(value)
                            if secret_named(key)
                                && plausible(value)
                                && redactor.kept(value).is_none() =>
                        {
                            let replaced = redactor.replace(value);
                            write(value, replaced, Vec::new(), Some(written))
                        }
                        field => value_with(field, redactor, keys, Some(written)),
                    };
                    written.at.pop();
                } else {
                    any |= match field {
                        _ if is_exempt => false,
                        Value::String(value)
                            if secret_named(key)
                                && plausible(value)
                                && redactor.kept(value).is_none() =>
                        {
                            let replaced = redactor.replace(value);
                            write(value, replaced, Vec::new(), None)
                        }
                        field => value_with(field, redactor, keys, None),
                    };
                }
            }
            let renames: Vec<Option<String>> = match keys {
                true => fields
                    .keys()
                    .map(|key| match redactor.text(key) {
                        Cow::Owned(redacted) => Some(redacted),
                        Cow::Borrowed(_) => None,
                    })
                    .collect(),
                false => Vec::new(),
            };
            if renames.iter().any(Option::is_some) {
                // A key is redacted as the string it is, so a secret cut
                // off in it ends with the key. A key with no secret keeps
                // its name; a redacted one that would take a name in use
                // gets a number after it, so no field is lost.
                let mut used: HashSet<String> = fields
                    .keys()
                    .zip(&renames)
                    .filter(|(_, renamed)| renamed.is_none())
                    .map(|(key, _)| key.clone())
                    .collect();
                let mut moved = HashMap::new();
                let renamed = std::mem::take(fields)
                    .into_iter()
                    .zip(renames)
                    .map(|((key, field), redacted)| {
                        let Some(redacted) = redacted else {
                            return (key, field);
                        };
                        let mut name = redacted.clone();
                        let mut n = 2;
                        while !used.insert(name.clone()) {
                            name = format!("{redacted}_{n}");
                            n += 1;
                        }
                        moved.insert(key, name.clone());
                        (name, field)
                    })
                    .collect();
                *fields = renamed;
                if let Some(written) = written {
                    written.rename(&moved);
                }
                any = true;
            }
            any
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}

/// Puts `redacted`, whose spans `spans` are left whole, in place of
/// `string`, noting the spans in `written`; whether it changed.
fn write(
    string: &mut String,
    redacted: String,
    spans: Vec<Range<usize>>,
    written: Option<&mut Written>,
) -> bool {
    if let Some(written) = written {
        written.keep(spans);
    }
    let changed = redacted != *string;
    *string = redacted;
    changed
}

/// Appends JSON-escaped contents of `text` (without surrounding quotes) to `out`.
fn push_json_escaped(text: &str, out: &mut String) {
    let bytes = text.as_bytes();
    let mut start = 0;
    for (idx, &byte) in bytes.iter().enumerate() {
        if byte >= 0x20 && byte != b'"' && byte != b'\\' {
            continue;
        }
        if start < idx {
            out.push_str(text.get(start..idx).unwrap_or_default());
        }
        match byte {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0C => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            other => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let hi = HEX.get(usize::from(other >> 4)).copied().unwrap_or(b'0') as char;
                let lo = HEX.get(usize::from(other & 0x0f)).copied().unwrap_or(b'0') as char;
                out.push_str("\\u00");
                out.push(hi);
                out.push(lo);
            }
        }
        start = idx + 1;
    }
    if start < bytes.len() {
        out.push_str(text.get(start..).unwrap_or_default());
    }
}

/// Writes `value`, at `at`, to `out` as [`Value::to_string`] does, putting
/// in `kept` where each field `written` leaves whole is, and each span of a
/// string it leaves whole, escaped as it is written.
fn encode(
    value: &Value,
    written: &Written,
    at: &mut Vec<Step>,
    out: &mut String,
    kept: &mut Vec<Range<usize>>,
) {
    let track = !written.spans.is_empty() || !written.fields.is_empty();
    match value {
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                if track {
                    at.push(Step::Index(index));
                    encode(item, written, at, out, kept);
                    at.pop();
                } else {
                    encode(item, written, at, out, kept);
                }
            }
            out.push(']');
        }
        Value::Object(fields) => {
            out.push('{');
            for (index, (key, field)) in fields.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push('"');
                push_json_escaped(key, out);
                out.push_str("\":");
                if track {
                    let start = out.len();
                    at.push(Step::Key(key.clone()));
                    match written.fields.contains(at.as_slice()) {
                        true => {
                            out.push_str(&field.to_string());
                            kept.push(start..out.len());
                        }
                        false => encode(field, written, at, out, kept),
                    }
                    at.pop();
                } else {
                    encode(field, written, at, out, kept);
                }
            }
            out.push('}');
        }
        Value::String(string) => {
            let spans = if track {
                written.spans.get(at.as_slice())
            } else {
                None
            };
            out.push('"');
            if let Some(spans) = spans {
                let mut from = 0;
                for span in valid(string, spans.as_slice()) {
                    push_json_escaped(string.get(from..span.start).unwrap_or_default(), out);
                    let start = out.len();
                    push_json_escaped(string.get(span.clone()).unwrap_or_default(), out);
                    kept.push(start..out.len());
                    from = span.end;
                }
                push_json_escaped(string.get(from..).unwrap_or_default(), out);
            } else {
                push_json_escaped(string, out);
            }
            out.push('"');
        }
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            use fmt::Write as _;
            let _ = write!(out, "{n}");
        }
    }
}

/// The spans of `kept` that are ordered, apart, not empty, and on
/// character boundaries of `text`: any other is searched.
fn valid(text: &str, kept: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut from = 0;
    kept.iter()
        .filter(|span| {
            let fits =
                from <= span.start && !span.is_empty() && text.get((*span).clone()).is_some();
            if fits {
                from = span.end;
            }
            fits
        })
        .cloned()
        .collect()
}

/// `text` redacted by `redactor` around `kept`, spans of it left whole,
/// each stretch between them on its own, and where the kept spans are in
/// it; `None` when none held a secret.
fn text_around(
    text: &str,
    kept: &[Range<usize>],
    redactor: &mut impl Redactor,
) -> Option<(String, Vec<Range<usize>>)> {
    if kept.is_empty() {
        return match redactor.text(text) {
            Cow::Owned(redacted) => Some((redacted, Vec::new())),
            Cow::Borrowed(_) => None,
        };
    }
    let valid_spans = valid(text, kept);
    if valid_spans.is_empty() {
        return match redactor.text(text) {
            Cow::Owned(redacted) => Some((redacted, Vec::new())),
            Cow::Borrowed(_) => None,
        };
    }
    let mut out: Option<String> = None;
    let mut spans = Vec::with_capacity(valid_spans.len());
    let mut from = 0;
    for span in valid_spans {
        let stretch = text.get(from..span.start).unwrap_or_default();
        let redacted = redactor.text(stretch);
        if let Cow::Owned(redacted) = redacted {
            let buf = out.get_or_insert_with(|| {
                let mut buf = String::with_capacity(text.len());
                buf.push_str(text.get(..from).unwrap_or_default());
                buf
            });
            buf.push_str(&redacted);
            let start = buf.len();
            buf.push_str(text.get(span.clone()).unwrap_or_default());
            spans.push(start..buf.len());
        } else if let Some(buf) = &mut out {
            buf.push_str(stretch);
            let start = buf.len();
            buf.push_str(text.get(span.clone()).unwrap_or_default());
            spans.push(start..buf.len());
        } else {
            spans.push(span.clone());
        }
        from = span.end;
    }
    let tail = text.get(from..).unwrap_or_default();
    match redactor.text(tail) {
        Cow::Owned(redacted) => {
            let buf = out.get_or_insert_with(|| {
                let mut buf = String::with_capacity(text.len());
                buf.push_str(text.get(..from).unwrap_or_default());
                buf
            });
            buf.push_str(&redacted);
        }
        Cow::Borrowed(_) => {
            if let Some(buf) = &mut out {
                buf.push_str(tail);
            }
        }
    }
    out.map(|buf| (buf, spans))
}

/// Whether the JSON text `raw` gives a key twice in one object: the value
/// it reads as holds the last only.
fn duplicated(raw: &str) -> bool {
    serde_json::from_str::<Unique>(raw).is_err()
}

/// JSON that gives no key twice in one object.
struct Unique;

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Unique)
    }
}

impl<'de> Visitor<'de> for Unique {
    type Value = Unique;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("JSON with no key given twice in one object")
    }

    fn visit_bool<E>(self, _: bool) -> Result<Unique, E> {
        Ok(Unique)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Unique, E> {
        Ok(Unique)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Unique, E> {
        Ok(Unique)
    }

    fn visit_i128<E>(self, _: i128) -> Result<Unique, E> {
        Ok(Unique)
    }

    fn visit_u128<E>(self, _: u128) -> Result<Unique, E> {
        Ok(Unique)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Unique, E> {
        Ok(Unique)
    }

    fn visit_str<E>(self, _: &str) -> Result<Unique, E> {
        Ok(Unique)
    }

    fn visit_unit<E>(self) -> Result<Unique, E> {
        Ok(Unique)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut items: A) -> Result<Unique, A::Error> {
        while items.next_element::<Unique>()?.is_some() {}
        Ok(Unique)
    }

    fn visit_map<A: MapAccess<'de>>(self, mut fields: A) -> Result<Unique, A::Error> {
        let mut seen: HashSet<Cow<'de, str>> = HashSet::new();
        while let Some(key) = fields.next_key::<Cow<'de, str>>()? {
            if !seen.insert(key) {
                return Err(de::Error::custom("a key given twice"));
            }
            fields.next_value::<Unique>()?;
        }
        Ok(Unique)
    }
}

/// The secret `rest` starts with, and its length in bytes.
fn secret_at(rest: &str) -> Option<(Kind, usize)> {
    secret_at_with_len(rest, token_len(rest))
}

fn secret_at_with_len(rest: &str, len: usize) -> Option<(Kind, usize)> {
    if rest.starts_with("-----BEGIN ") {
        return private_key(rest).map(|len| (Kind::PrivateKey, len));
    }
    if rest.starts_with("eyJ")
        && let Some(len) = json_web_token(rest)
    {
        return Some((Kind::JsonWebToken, len));
    }
    let token = rest.get(..len)?;
    if let Some(len) = aws_access_key(token) {
        return Some((Kind::AwsAccessKey, len));
    }
    let kind = TOKENS.iter().find_map(|&(prefix, min, kind)| {
        let tail = token.strip_prefix(prefix)?;
        is_plausible(tail, min).then_some(kind)
    })?;
    Some((kind, token.len()))
}

/// Token shapes: a prefix, the fewest characters after it, and the kind. A
/// longer prefix comes before a shorter one it starts with.
const TOKENS: &[(&str, usize, Kind)] = &[
    ("sk-ant-", 16, Kind::AnthropicApiKey),
    ("sk-proj-", 16, Kind::OpenAiApiKey),
    ("sk-svcacct-", 16, Kind::OpenAiApiKey),
    ("sk-", 32, Kind::OpenAiApiKey),
    ("ek_", 16, Kind::OpenAiApiKey),
    ("AIza", 20, Kind::GoogleApiKey),
    ("github_pat_", 22, Kind::GitHubToken),
    ("ghp_", 30, Kind::GitHubToken),
    ("gho_", 30, Kind::GitHubToken),
    ("ghu_", 30, Kind::GitHubToken),
    ("ghs_", 30, Kind::GitHubToken),
    ("ghr_", 30, Kind::GitHubToken),
    ("glpat-", 20, Kind::GitLabToken),
    ("xoxa-", 10, Kind::SlackToken),
    ("xoxb-", 10, Kind::SlackToken),
    ("xoxp-", 10, Kind::SlackToken),
    ("xoxr-", 10, Kind::SlackToken),
    ("xoxs-", 10, Kind::SlackToken),
    ("sk_live_", 16, Kind::StripeKey),
    ("sk_test_", 16, Kind::StripeKey),
    ("rk_live_", 16, Kind::StripeKey),
    ("rk_test_", 16, Kind::StripeKey),
    ("hf_", 30, Kind::HuggingFaceToken),
];

/// The names, or ends of names after a `_`, that say a variable holds a
/// secret.
const SECRET_NAMES: &[&str] = &[
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "API_KEY",
    "ACCESS_KEY",
    "SECRET_KEY",
    "PRIVATE_KEY",
];

/// Where the secret value assigned to the secret-named variable `rest`
/// starts with is, in `rest`: see [`Kind::Assigned`]. `None` when the value
/// is a key of a known shape, which the scan finds as its own kind.
fn assigned_with_len(rest: &str, len: usize) -> Option<Range<usize>> {
    let name = rest.get(..len).filter(|name| secret_named(name))?;
    // A quoted name's closing quote, then `=` or `:`, spaces around it.
    let after = rest.get(name.len()..)?;
    let after = after.strip_prefix(['"', '\'']).unwrap_or(after);
    let after = after.trim_start_matches([' ', '\t']);
    let after = after.strip_prefix(['=', ':'])?;
    let after = after.trim_start_matches([' ', '\t']);
    let start = rest.len() - after.len();
    let (from, value) = match after.chars().next()? {
        quote @ ('"' | '\'') => {
            let inner = after.get(1..)?;
            (start + 1, inner.get(..inner.find(quote)?)?)
        }
        _ => {
            let whole = after.get(..after.find(ends_value).unwrap_or(after.len()))?;
            // A sentence's closing punctuation is not part of the value,
            // unless the value is too short without it.
            let trimmed = whole.trim_end_matches(['.', ',', ':', '!', '?', ')']);
            (start, if trimmed.len() >= 8 { trimmed } else { whole })
        }
    };
    plausible(value).then(|| from..from + value.len())
}

/// Whether `name` is an upper-case variable name that is, or ends after a
/// `_` in, one of [`SECRET_NAMES`].
fn secret_named(name: &str) -> bool {
    let upper_snake = name.starts_with(|ch: char| ch.is_ascii_uppercase())
        && name
            .chars()
            .all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == '_');
    upper_snake
        && SECRET_NAMES.iter().any(|end| {
            name.strip_suffix(end)
                .is_some_and(|head| head.is_empty() || head.ends_with('_'))
        })
}

/// Whether `value`, assigned to a secret name, reads as a secret and not a
/// count, a reference, a short word, or a key of a known shape.
fn plausible(value: &str) -> bool {
    value.len() >= 8
        && value.chars().all(|ch| ch.is_ascii_graphic() || ch == ' ')
        && !value.starts_with('$')
        && !value.chars().all(|ch| ch.is_ascii_digit())
        && !value.contains(REDACTED)
        && secret_at(value).is_none()
}

/// Whether `ch` ends an unquoted assigned value: whitespace, a quote, or a
/// separator between assignments (`,`, `;`, `&`).
fn ends_value(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '"' | '\'' | '`' | ',' | ';' | '&')
}

/// Whether `tail`, the rest of a token after a key's prefix, is long
/// enough and has a letter, so `sk-` followed by a number or a short word
/// is not a key.
fn is_plausible(tail: &str, min: usize) -> bool {
    tail.len() >= min && tail.chars().any(|ch| ch.is_ascii_alphabetic())
}

/// The length of the AWS access key id `token` starts with: `AKIA` or
/// `ASIA` and 16 upper-case letters or digits, no more.
fn aws_access_key(token: &str) -> Option<usize> {
    let tail = token
        .strip_prefix("AKIA")
        .or_else(|| token.strip_prefix("ASIA"))?;
    let len = tail
        .chars()
        .take_while(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit())
        .count();
    (len == 16).then_some(4 + len)
}

/// The length of the JSON Web Token `rest` starts with: a header and a
/// payload of at least 10 base64url characters each, both starting `eyJ`
/// (`{"`), each followed by `.`, then the signature's base64url characters,
/// if any.
fn json_web_token(rest: &str) -> Option<usize> {
    let mut len = 0;
    for _ in 0..2 {
        let part = rest.get(len..)?;
        let segment = token_len(part);
        if !part.starts_with("eyJ") || segment < 10 || !part.get(segment..)?.starts_with('.') {
            return None;
        }
        len += segment + 1;
    }
    Some(len + token_len(rest.get(len..)?))
}

/// Whether `token` starts like a known key shape, private key header, or JWT.
fn may_be_shaped(token: &[u8]) -> bool {
    let first = token.first().copied().unwrap_or_default();
    let second = token.get(1).copied().unwrap_or_default();
    matches!(
        (first, second),
        (b's' | b'r', b'k')
            | (b'A', b'I' | b'K' | b'S')
            | (b'g', b'h' | b'i' | b'l')
            | (b'x', b'o')
            | (b'h', b'f')
            | (b'e', b'y' | b'k')
            | (b'-', b'-')
    )
}

/// Whether `token` is uppercase and ends like a secret variable name.
fn may_be_named(token: &[u8]) -> bool {
    let first = token.first().copied().unwrap_or_default();
    first.is_ascii_uppercase() && matches!(token.last(), Some(b'T' | b'N' | b'D' | b'Y'))
}

/// Whether a secret may start at `token`, a run of token characters: it
/// starts as a key's prefix, a private key's header or a JSON Web Token
/// does, or it is upper case and ends as a secret name does. A cheap test
/// before the full one.
#[cfg_attr(not(test), allow(dead_code))]
fn may_be_secret(token: &[u8]) -> bool {
    may_be_shaped(token) || may_be_named(token)
}

/// Whether `byte` may be part of a key: [`is_token_char`] for bytes.
#[inline]
fn is_token_byte(byte: u8) -> bool {
    (BYTE_CLASS.get(usize::from(byte)).copied().unwrap_or(0) & 1) != 0
}

/// The length of the private key block `rest` starts with, through its end
/// line, else through the end of `rest`.
fn private_key(rest: &str) -> Option<usize> {
    let header = rest.get("-----BEGIN ".len()..)?;
    let label = header.split_once("-----")?.0;
    let is_key = label.ends_with("PRIVATE KEY")
        && label.chars().all(|ch| ch.is_ascii_uppercase() || ch == ' ');
    if !is_key {
        return None;
    }
    let end = format!("-----END {label}-----");
    Some(
        rest.find(end.as_str())
            .map_or(rest.len(), |at| at + end.len()),
    )
}

/// The length of the run of token characters `rest` starts with.
fn token_len(rest: &str) -> usize {
    rest.find(|ch| !is_token_char(ch)).unwrap_or(rest.len())
}

/// Whether `ch` may be part of a key.
fn is_token_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-')
}

/// Whether a token starts at `at` in `input`: the character before is
/// neither a token character nor base64's `+` or `/`, so the same letters
/// inside a word or a base64 blob (a signature, ciphertext, an image) are
/// not read as the start of a key.
fn starts_token(input: &str, at: usize) -> bool {
    input
        .get(..at)
        .and_then(|before| before.chars().next_back())
        .is_none_or(|ch| !is_token_char(ch) && !matches!(ch, '+' | '/'))
}
