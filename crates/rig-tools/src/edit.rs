//! The `edit` tool: several replacements in one file per call, applied in
//! order, each to the text the ones before it left, and all of them or
//! none. A byte-order mark and CRLF line endings are kept. Text that does
//! not match exactly may still match line by line once trailing
//! whitespace and typographic quotes, dashes and spaces are evened out, but
//! only where exactly one place in the file matches. The result names the
//! lines that now hold the changed text and shows them, with a few lines
//! around each, as the file now holds them; a failure says what to send
//! instead, with the closest text to an `old_text` that was not found.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::ops::Range;
use std::path::{Path, PathBuf};

use rig_core::completion::ToolAnnotations;
use rig_core::tool::{
    FileChange, FileState, FilesChanged, HunkLine, Scope, Tool, ToolContext, ToolExecutionError,
    Touches, args_schema, content_hash,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::fs::{common_prefix_len, common_suffix_len, diff};
use crate::workspace::{Endings, Root, Workspace, line_range, text_error, text_of};
use crate::{Seen, Source, excerpt, shell_path};

/// Most matches an ambiguity error lists by line, and most changed places
/// a reply lists.
const MAX_LISTED: usize = 8;
/// Most lines of the closest text a not-found error shows, and the most
/// characters of each.
const MAX_CLOSEST: usize = 20;
const MAX_CLOSEST_CHARS: usize = 300;
/// Most guarded write rounds before reporting a concurrent-edit conflict.
const MAX_WRITE_TRIES: usize = 4;

/// Replaces text in a file. Publishes the file it changed
/// ([`FilesChanged`]): its [resolved](Workspace) path, and the
/// whole diff.
#[derive(Clone, Debug, Default)]
pub struct Edit {
    /// Where the files are, and the directory a relative path is taken from.
    pub root: Root,
    /// The files [`Read`](crate::Read) showed and edits left, shared with
    /// it: an `old_text` not found asks for a new read only of a file that
    /// changed since, and an edit of a file seen whole is made from that
    /// text, in one [`write_if`](Workspace::write_if).
    pub seen: Seen,
}

/// Arguments of [`Edit`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditArgs {
    /// The file to edit.
    pub path: String,
    /// The replacements, in order: each matches the text the ones before
    /// it left.
    #[schemars(length(min = 1))]
    pub edits: Vec<Replacement>,
}

impl EditArgs {
    /// Make `edits` to `path`.
    pub fn new(path: impl Into<String>, edits: impl IntoIterator<Item = Replacement>) -> Self {
        Self {
            path: path.into(),
            edits: edits.into_iter().collect(),
        }
    }
}

// One replacement of an `edit` call; not a doc comment, which the model would see.
#[allow(missing_docs)]
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Replacement {
    /// The text to replace, copied from the file.
    pub old_text: String,
    /// The replacement.
    pub new_text: String,
    /// Replace every match instead of exactly one.
    #[serde(default)]
    pub replace_all: bool,
}

impl Replacement {
    /// Replace the one match of `old_text` with `new_text`.
    pub fn new(old_text: impl Into<String>, new_text: impl Into<String>) -> Self {
        Self {
            old_text: old_text.into(),
            new_text: new_text.into(),
            replace_all: false,
        }
    }

    /// The same replacement, of every match.
    pub fn all(mut self) -> Self {
        self.replace_all = true;
        self
    }
}

impl Tool for Edit {
    const NAME: &'static str = "edit";
    type Args = EditArgs;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Replace text in one file. Copy each `old_text` exactly from `read` with enough \
         surrounding lines to match one place, or set `replace_all` to replace every exact \
         match. Batch all edits to one file in one call; all apply or none. The result shows \
         the changed lines with context, so do not re-read the file after."
            .to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        args_schema::<EditArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        crate::changing(false)
    }

    fn footprint(&self, args: &EditArgs) -> Touches {
        Touches::Writes(Scope::Paths(vec![self.root.resolve(&args.path)]))
    }

    async fn call(
        &self,
        context: &mut ToolContext,
        args: EditArgs,
    ) -> Result<String, ToolExecutionError> {
        let (workspace, path) = self.root.plan(&args.path)?;
        let seen = self.seen.clone();
        let (output, change) =
            crate::blocking(move || edit(&*workspace, &seen, path, args)).await?;
        crate::publish(context, output, FilesChanged(vec![change]), None)
    }
}

fn edit(
    workspace: &dyn Workspace,
    seen: &Seen,
    resolved: PathBuf,
    args: EditArgs,
) -> Result<(String, FileChange), ToolExecutionError> {
    let path = resolved.to_string_lossy();
    // From the text seen last, the edit is one write; else it is made from
    // what the file holds. Either is written only while the file still
    // holds the text it was made from, and made again from what it holds
    // instead.
    let cached = seen.text(&resolved);
    let mut held = cached
        .as_ref()
        .map(|(hash, text)| (hash.clone(), Cow::<str>::Borrowed(text)));
    let fresh = |text: String| (content_hash(text.as_bytes()), Cow::Owned(text));
    for _ in 0..MAX_WRITE_TRIES {
        let read = held.is_none();
        let (hash, raw) = match held.take() {
            Some(version) => version,
            None => fresh(workspace.read_text(&resolved)?),
        };
        let changed = seen.hash(&resolved).is_some_and(|seen| seen != hash);
        let applied = match apply_to(&path, &raw, &args.edits, changed) {
            Err(_) if !read => continue,
            applied => applied?,
        };
        let failed = |error| {
            seen.forget(&resolved);
            text_error(&path, error)
        };
        let now = workspace
            .write_if(&resolved, applied.text.as_bytes(), Some(&hash))
            .map_err(failed)?;
        match now.map(text_of).transpose().map_err(failed)? {
            None => return Ok(reply(seen, &resolved, &args, applied)),
            Some(now) => held = Some(fresh(now)),
        }
    }
    seen.forget(&resolved);
    Err(ToolExecutionError::other(format!(
        "{path} kept changing while editing; read it again and try once more"
    )))
}

/// What an edit that wrote `applied` to `resolved` answers and publishes,
/// noting the text it left as seen.
fn reply(seen: &Seen, resolved: &Path, args: &EditArgs, applied: Applied) -> (String, FileChange) {
    let after = applied.change.after.as_ref();
    match after.and_then(|state| state.hash.clone()) {
        Some(hash) => seen.remember(resolved, hash, &applied.text),
        None => seen.saw_whole(resolved, &applied.text),
    }
    let (places, changed) = summarize(&applied.change);
    let at = changed_at(&places, &applied.change, applied.replaced, args.edits.len());
    let mut out = format!("Edited {}: {at}.", args.path);
    for note in &applied.notes {
        let _ = write!(out, "\nNote: {note}");
    }
    around(&mut out, &applied, &places, &changed);
    (out, applied.change)
}

/// Lines shown before and after each changed place in an edit's reply.
const CONTEXT: usize = 3;
/// Most lines of the file an edit's reply shows, and most of one place;
/// a longer place shows its first and last lines.
const MAX_AROUND: usize = 60;
const MAX_PLACE: usize = 30;

/// Append the lines of the edited file at and around each of
/// `places`, as they are now: each run of them under a `[lines A-B]` line,
/// so the reply shows the result without a new read. A long line is cut;
/// one cut before the text the edit `changed` in it says where that text
/// is, with a command to show it when the shell can reach the file.
fn around(
    out: &mut String,
    applied: &Applied,
    places: &[Place],
    changed: &[(usize, Range<usize>)],
) {
    let bom = applied.text.strip_prefix('\u{feff}');
    let text = bom.unwrap_or(&applied.text);
    if text.is_empty() {
        return;
    }
    let path = shell_path(&applied.change.path);
    let total = applied
        .change
        .after
        .as_ref()
        .and_then(|state| state.lines)
        .unwrap_or_else(|| text.lines().count());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for place in places {
        let (first, last) = match *place {
            Place::Lines(first, last) => (first, last),
            Place::Removed(at) => (at, at.saturating_sub(1)),
        };
        let first = first.saturating_sub(CONTEXT).max(1);
        let last = (last + CONTEXT).min(total);
        match runs.last_mut() {
            Some((_, end)) if first <= *end + 1 => *end = (*end).max(last),
            _ if first <= last => runs.push((first, last)),
            _ => {}
        }
    }
    let mut shown = 0;
    let mut lines = text.lines();
    let mut next = 1;
    let mut spans = changed.iter().peekable();
    for (index, &(first, last)) in runs.iter().enumerate() {
        if shown >= MAX_AROUND {
            let _ = write!(
                out,
                "\n[{} more changed places not shown; read them to see them]",
                runs.len() - index
            );
            break;
        }
        let _ = write!(out, "\n[lines {first}-{last}]");
        let count = last - first + 1;
        let half = MAX_PLACE / 2;
        let run = lines.by_ref().skip(first - next).take(count);
        next = last + 1;
        for (number, line) in (first..=last).zip(run) {
            if count > MAX_PLACE && number == first + half {
                let _ = write!(out, "\n[… {} lines]", count - 2 * half);
            }
            if count > MAX_PLACE && number >= first + half && number <= last - half {
                continue;
            }
            let before = if number == 1 {
                applied.text.len() - text.len()
            } else {
                0
            };
            while spans.next_if(|(at, _)| *at < number).is_some() {}
            let span = spans
                .next_if(|(at, _)| *at == number)
                .map(|(_, span)| span.clone());
            let cut = excerpt(line, span, MAX_CLOSEST_CHARS).after(before);
            let source = path.as_deref().map(|path| Source { path, line: number });
            out.push('\n');
            out.push_str(cut.kept());
            out.push_str(&cut.mark("the change", source));
            shown += 1;
        }
    }
}

/// Where `change` left the changed text, its `places`, as an `edit` reply
/// says it: how many places were replaced when that is not one per edit
/// (`replace_all`), each place by its lines in the file after the change
/// (a place that only removed lines by the line now where they were), and
/// how many lines the file grew or shrank by.
fn changed_at(places: &[Place], change: &FileChange, replaced: usize, edits: usize) -> String {
    let mut out = String::new();
    if replaced != edits {
        let _ = write!(out, "{replaced} replacements, ");
    }
    out.push_str(match places {
        [Place::Removed(_)] => "line ",
        [Place::Lines(first, last)] if first == last => "line ",
        // Each removal names its own line.
        [Place::Removed(_), ..] => "",
        _ => "lines ",
    });
    let listed: Vec<String> = places
        .iter()
        .take(MAX_LISTED)
        .map(|place| match *place {
            Place::Lines(first, last) if first == last => first.to_string(),
            Place::Lines(first, last) => format!("{first}-{last}"),
            Place::Removed(at) if places.len() == 1 => at.to_string(),
            Place::Removed(at) => format!("line {at}"),
        })
        .collect();
    out.push_str(&listed.join(", "));
    let more = places.len().saturating_sub(MAX_LISTED);
    if more > 0 {
        let _ = write!(out, ", and {more} more");
    }
    let shift = change.added as i64 - change.removed as i64;
    if shift != 0 {
        let noun = if shift.abs() == 1 { "line" } else { "lines" };
        let _ = write!(out, " ({shift:+} {noun})");
    }
    out
}

/// A place a change changed, by its lines in the file after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// It added or rewrote these lines, both ends included.
    Lines(usize, usize),
    /// It only removed lines, where this line now is.
    Removed(usize),
}

/// `line`'s text without its line end.
fn text(line: &HunkLine) -> &str {
    line.text().trim_end_matches(['\n', '\r'])
}

/// The bytes of `new` that differ from `old`: after what both start with
/// and before what both then end with.
fn differs(old: &str, new: &str) -> Range<usize> {
    let (start, end) = common_ends(new, old);
    start.len()..new.len() - end.len()
}

/// What `one` starts with as `other` does, and what the rest of it ends
/// with as the rest of `other` does.
fn common_ends<'a>(one: &'a str, other: &str) -> (&'a str, &'a str) {
    let prefix = common_prefix_len(one.as_bytes(), other.as_bytes());
    let (head, rest) = one.split_at(one.floor_char_boundary(prefix));
    let (_, other) = other.split_at(head.len());
    let suffix = common_suffix_len(rest.as_bytes(), other.as_bytes());
    let start = rest.ceil_char_boundary(rest.len() - suffix);
    (head, rest.split_at(start).1)
}

/// Each run of changed lines in `change`'s hunks, in order, and the
/// changed bytes of each line it added, by its number in the file after
/// it: what differs from the removed line it is paired with in order, or
/// all of it when it is paired with none.
fn summarize(change: &FileChange) -> (Vec<Place>, Vec<(usize, Range<usize>)>) {
    let (mut places, mut spans) = (Vec::new(), Vec::with_capacity(change.added));
    for hunk in &change.hunks {
        let kept = |line: &HunkLine| matches!(line, HunkLine::Same(_));
        let mut runs = hunk.lines.chunk_by(|a, b| kept(a) == kept(b)).peekable();
        // The line of the file after the change that the next run starts at.
        let mut at = hunk.new.start;
        while let Some(run) = runs.next() {
            if run.first().is_some_and(kept) {
                at += run.len();
                continue;
            }
            let mut removed = run
                .iter()
                .filter(|line| matches!(line, HunkLine::Removed(_)));
            let first = at;
            for line in run.iter().filter(|line| matches!(line, HunkLine::Added(_))) {
                let new = text(line);
                let span = removed
                    .next()
                    .map_or(0..new.len(), |old| differs(text(old), new));
                spans.push((at, span));
                at += 1;
            }
            places.push(match at - first {
                // Hunks keep the lines after a change, so a run that ends
                // its hunk ends the file: lines removed there are at its last.
                0 if runs.peek().is_none() => Place::Removed(at.saturating_sub(1).max(1)),
                0 => Place::Removed(at),
                _ => Place::Lines(first, at - 1),
            });
        }
    }
    (places, spans)
}

/// What [`apply`] makes of a file's text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Applied {
    /// The edited text, with the byte-order mark and line endings the file
    /// had: what [`Edit`] writes.
    pub text: String,
    /// What the edit does to the file, with its hunks, the hash of the text
    /// it was made to and that of [`text`](Self::text).
    pub change: FileChange,
    /// How many places were replaced.
    pub replaced: usize,
    /// How each edit that matched only loosely was matched, for the model.
    pub notes: Vec<String>,
}

/// Makes `edits` to `text`, the whole text of the file at `path`, exactly
/// as [`Edit`] does, without touching the file: each edit is matched,
/// exactly or loosely, against the text the edits before it left, and all
/// are applied or none. A byte-order mark and CRLF line endings are kept.
/// `path` names the file in the [`FileChange`] and in an error.
///
/// ```
/// use rig_tools::{Replacement, edit::apply};
///
/// let applied = apply("a.txt", "one\r\ntwo\r\n", &[Replacement::new("two", "2")])?;
/// assert_eq!(applied.text, "one\r\n2\r\n");
/// assert_eq!((applied.change.added, applied.change.removed), (1, 1));
/// let missed = apply("a.txt", "one\n", &[Replacement::new("three", "3")]);
/// assert!(missed.is_err_and(|error| error.to_string().contains("`a.txt` was not changed")));
/// # Ok::<(), rig_core::tool::ToolExecutionError>(())
/// ```
///
/// # Errors
///
/// When an edit matches nowhere or more than once, or the edits change
/// nothing: the error says what to send instead.
pub fn apply(path: &str, text: &str, edits: &[Replacement]) -> Result<Applied, ToolExecutionError> {
    apply_to(path, text, edits, false)
}

/// [`apply`], `changed` when the file changed since it was last read: an
/// `old_text` not found then asks for a new read.
fn apply_to(
    path: &str,
    text: &str,
    edits: &[Replacement],
    changed: bool,
) -> Result<Applied, ToolExecutionError> {
    if edits.is_empty() {
        return Err(ToolExecutionError::invalid_args(format!(
            "`edits` is empty, so `{path}` was not changed; give at least one \
             {{\"old_text\", \"new_text\"}}"
        )));
    }
    let whole = text;
    let body = whole.strip_prefix('\u{feff}');
    let raw = body.unwrap_or(whole);
    // Leave mixed endings untouched, even in the text used for matching.
    let crlf = Endings::of(raw) == Endings::Crlf;
    let normalized = if crlf { lf(raw) } else { Cow::Borrowed(raw) };
    let text = normalized.as_ref();
    let count = edits.len();
    let many = count > 1;
    // The text as the edits applied so far left it; borrowed until the first
    // replacement avoids a full-file copy on single-edit calls.
    let mut edited: Cow<'_, str> = Cow::Borrowed(text);
    let mut applied: Vec<usize> = Vec::new();
    let mut replaced = 0;
    let mut notes = Vec::new();
    // Every edit is checked, so one reply names all that need fixing.
    let mut failed: Vec<String> = Vec::new();
    // The closest text to each `old_text` not found, shown after them.
    let mut closest: Vec<String> = Vec::new();
    for (index, replacement) in edits.iter().enumerate() {
        let label = if many {
            format!("edits[{index}]: ")
        } else {
            String::new()
        };
        let old = lf(&replacement.old_text);
        let new = lf(&replacement.new_text);
        if old.is_empty() {
            failed.push(format!(
                "{label}`old_text` is empty; to add text, replace a nearby line with itself plus the new text"
            ));
            continue;
        }
        if old == new {
            failed.push(format!(
                "{label}`old_text` and `new_text` are the same, so it changes nothing; drop it or fix `new_text`"
            ));
            continue;
        }
        match locate(&edited, &old, replacement.replace_all) {
            Err(Miss::NotFound) => {
                if let Some(earlier) = changed_by(text, edits, &applied, &old, replacement) {
                    failed.push(format!(
                        "{label}`old_text` was in the file, but edits[{earlier}], applied before \
                         it, changed that text; match the text as edits[{earlier}] leaves it, or \
                         make this change in edits[{earlier}]"
                    ));
                    continue;
                }
                let near = (!changed).then(|| nearest(&edited, &old)).flatten();
                failed.push(format!(
                    "{label}{}",
                    not_found(path, changed, near.is_some())
                ));
                if let Some(near) = near {
                    let whose = if many {
                        format!("of edits[{index}] ")
                    } else {
                        String::new()
                    };
                    closest.push(format!(
                        "The closest text to the `old_text` {whose}is {near}"
                    ));
                }
            }
            Err(Miss::Ambiguous(why)) => failed.push(format!("{label}{why}")),
            Ok(found) => {
                if found.loose {
                    notes.push(format!(
                        "{label}`old_text` matched only after evening out trailing whitespace and quote, dash or \
                         space characters; copy text exactly next time"
                    ));
                }
                replaced += found.starts.len();
                edited = Cow::Owned(found.splice(&edited, &new));
                applied.push(index);
            }
        }
    }
    if !failed.is_empty() {
        let mut why = batch_failure(path, count, &failed);
        for near in closest {
            let _ = write!(why, "\n{near}");
        }
        return Err(ToolExecutionError::invalid_args(why));
    }
    let edited = edited.into_owned();
    if edited == text {
        return Err(ToolExecutionError::invalid_args(format!(
            "the edits leave the file as it was; check `new_text`. `{path}` was not changed; \
             fix the call and send all of its edits again."
        )));
    }
    let change = diff(path, Some(text), Some(&edited))
        .with_before_text(normalized.into_owned())
        .with_before(FileState::of(whole.as_bytes()));
    let mut encoded = if crlf {
        edited.replace('\n', "\r\n")
    } else {
        edited
    };
    if body.is_some() {
        encoded.insert(0, '\u{feff}');
    }
    Ok(Applied {
        change: change.with_after(FileState::of(encoded.as_bytes())),
        text: encoded,
        replaced,
        notes,
    })
}

impl Found {
    /// All matches are disjoint and the same length. A loose match stands alone.
    fn splice(self, text: &str, new: &str) -> String {
        let count = self.starts.len();
        let kept = text.len() - count * self.bytes;
        let mut out = String::with_capacity(kept.saturating_add(count.saturating_mul(new.len())));
        let mut at = 0;
        for start in self.starts {
            out.push_str(text.get(at..start).unwrap_or_default());
            out.push_str(new);
            at = start + self.bytes;
        }
        out.push_str(text.split_at(at).1);
        out
    }
}

/// Which of the edits `applied` before it, made in order to `text`, took
/// away the text `old` of `replacement` matched there; `None` when it
/// matched nowhere to begin with. Only worked out for a refusal.
fn changed_by(
    text: &str,
    edits: &[Replacement],
    applied: &[usize],
    old: &str,
    replacement: &Replacement,
) -> Option<usize> {
    applied.first()?;
    locate(text, old, replacement.replace_all).ok()?;
    let mut before = Cow::Borrowed(text);
    for &index in applied {
        let earlier = edits.get(index)?;
        let found = locate(&before, &lf(&earlier.old_text), earlier.replace_all).ok()?;
        before = Cow::Owned(found.splice(&before, &lf(&earlier.new_text)));
        if locate(&before, old, replacement.replace_all).is_err() {
            return Some(index);
        }
    }
    None
}

/// `text` with CRLF line endings made LF, as the file is matched.
fn lf(text: &str) -> Cow<'_, str> {
    if memchr::memchr(b'\r', text.as_bytes()).is_none() {
        Cow::Borrowed(text)
    } else {
        Cow::Owned(text.replace("\r\n", "\n"))
    }
}

/// The refusal for edits of `path` that failed: each one's reason, and, in
/// a batch, that the edits that matched were not applied either and must
/// be sent again with the fixed ones.
fn batch_failure(path: &str, count: usize, failed: &[String]) -> String {
    let [why] = failed else {
        return format!(
            "{} of the {count} edits failed:\n{}.\nNo edit was applied, so `{path}` was not \
             changed. Send all {count} edits again, with these fixed.",
            failed.len(),
            failed.join(".\n"),
        );
    };
    if count == 1 {
        return format!("{why}. `{path}` was not changed; fix the edit and send it again.");
    }
    format!(
        "{why}. No edit was applied, so `{path}` was not changed. Send all {count} edits again, \
         with this one fixed."
    )
}

/// Byte offsets and common length of an edit's matches.
struct Found {
    starts: Vec<usize>,
    bytes: usize,
    loose: bool,
}

/// Why an edit's `old_text` did not match once.
enum Miss {
    /// It matches nowhere.
    NotFound,
    /// More than one match, with the first line numbers.
    Ambiguous(String),
}

/// One exact byte offset in `file`, or one loose line number without it.
/// Count all matches but locate only the ones the model will see.
fn unique(mut matches: impl Iterator<Item = usize>, file: Option<&str>) -> Result<usize, Miss> {
    let first = matches.next().ok_or(Miss::NotFound)?;
    let Some(second) = matches.next() else {
        return Ok(first);
    };
    let mut all = [first, second].into_iter().chain(matches);
    let listed: Vec<_> = all
        .by_ref()
        .take(MAX_LISTED)
        .map(|at| {
            let line = file.map_or(at, |text| {
                memchr::memchr_iter(b'\n', text.as_bytes().split_at(at).0).count() + 1
            });
            line.to_string()
        })
        .collect();
    let count = listed.len() + all.count();
    let more = match count.saturating_sub(MAX_LISTED) {
        0 => String::new(),
        n => format!(" and {n} more"),
    };
    // `replace_all` takes exact matches only.
    let (how, all) = match file.is_none() {
        true => ("does not match exactly, and loosely ", ""),
        false => ("", ", or set `replace_all` to change every one"),
    };
    Err(Miss::Ambiguous(format!(
        "`old_text` {how}matches {count} places, starting at lines {}{more}; add the lines around the \
         one to change so it matches once{all}",
        listed.join(", ")
    )))
}

/// Why an `old_text` matched nowhere in `path`, which `changed` since it
/// was last read, and what to do: read it again when it changed, else copy
/// the text from the closest place when there is one (`near`).
fn not_found(path: &str, changed: bool, near: bool) -> String {
    let what = "`old_text` was not found, not even ignoring trailing whitespace";
    if changed {
        format!(
            "{what}: `{path}` changed since it was last read, so read it again and copy \
             `old_text` from what it holds now"
        )
    } else if near {
        format!("{what}; copy it from the closest text in the file, shown below")
    } else {
        format!("{what}, and nothing in the file is close to it; check the path and the text")
    }
}

/// One comparison key per line. Keep the original text for excerpts and byte offsets.
fn keys(text: &str) -> Vec<String> {
    text.split_terminator('\n').map(loose_key).collect()
}

/// The run of `text`'s lines most like `old`'s, as many as `old` has: each
/// line compared by how much of its start and end match once evened out as
/// a loose match is. `None` when no run is even half alike.
fn nearest(text: &str, old: &str) -> Option<String> {
    let file = keys(text);
    let wanted = keys(old);
    let size = wanted.len().min(file.len()).max(1);
    // Only the first lines of a long `old_text` are compared, so a large
    // file is searched quickly.
    let compared = size.min(MAX_CLOSEST);
    let mut best: Option<(f64, usize)> = None;
    for (start, window) in file.windows(size).enumerate() {
        let score: f64 = wanted
            .iter()
            .zip(window)
            .take(compared)
            .map(|(want, have)| alike(want, have))
            .sum::<f64>()
            / compared as f64;
        if best.is_none_or(|(most, _)| score > most) {
            best = Some((score, start));
        }
    }
    let (score, start) = best?;
    if score < 0.5 {
        return None;
    }
    let mut near = match size {
        1 => format!("line {}:", start + 1),
        _ => format!("lines {}-{}:", start + 1, start + size),
    };
    for line in text.split_terminator('\n').skip(start).take(compared) {
        near.push('\n');
        near.push_str(&excerpt(line, None, MAX_CLOSEST_CHARS).shown());
    }
    if size > compared {
        let _ = write!(near, "\n[… {} more lines]", size - compared);
    }
    Some(near)
}

/// How alike two lines are, from 0 to 1: the characters their starts and
/// ends share, over the longer one's.
fn alike(one: &str, other: &str) -> f64 {
    let (ones, others) = (one.chars().count(), other.chars().count());
    let longest = ones.max(others);
    if longest == 0 {
        return 1.0;
    }
    let (start, end) = common_ends(one, other);
    (start.chars().count() + end.chars().count()) as f64 / longest as f64
}

/// Finds `old` in `text`: exactly, else line by line with trailing
/// whitespace and typographic punctuation evened out. A loose match must be
/// the only one; `replace_all` takes exact matches only.
fn locate(text: &str, old: &str, replace_all: bool) -> Result<Found, Miss> {
    let find = memchr::memmem::Finder::new(old);
    if find.find(text.as_bytes()).is_some() {
        let starts = if replace_all {
            find.find_iter(text.as_bytes()).collect()
        } else {
            // Places may overlap, such as `}\n}` in `}\n}\n}`.
            let mut from = 0;
            let places = std::iter::from_fn(|| {
                let at = from + find.find(text.as_bytes().get(from..)?)?;
                from = at + 1;
                Some(at)
            });
            vec![unique(places, Some(text))?]
        };
        return Ok(Found {
            starts,
            bytes: old.len(),
            loose: false,
        });
    }
    if replace_all {
        return Err(Miss::NotFound);
    }
    let wanted = keys(old);
    if wanted.iter().all(String::is_empty) {
        return Err(Miss::NotFound);
    }
    let file = keys(text);
    let lines = file
        .windows(wanted.len())
        .enumerate()
        .filter(|(_, window)| *window == wanted.as_slice())
        .map(|(start, _)| start + 1);
    let first = unique(lines, None)?;
    // Resolve only the winning window. Keep its final LF unless the edit includes it.
    let mut span = line_range(text, first, wanted.len());
    if !old.ends_with('\n') && text.split_at(span.end).0.ends_with('\n') {
        span.end -= 1;
    }
    Ok(Found {
        starts: vec![span.start],
        bytes: span.len(),
        loose: true,
    })
}

/// `line` as loosely compared: without trailing whitespace, and with
/// typographic quotes, dashes and spaces made ASCII.
fn loose_key(line: &str) -> String {
    line.trim_end().chars().map(plain).collect()
}

/// The ASCII form of a typographic quote, dash or space.
fn plain(c: char) -> char {
    match c {
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => '\'',
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => '"',
        '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
        '\u{00A0}' | '\u{2002}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => ' ',
        c => c,
    }
}

#[cfg(test)]
mod tests;
