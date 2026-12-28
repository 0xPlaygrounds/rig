//! The driver-adoption source guards, run by `verify --check source-guards`.
//!
//! The reply reader in `rig-core/src/wire/document.rs` and the driver's
//! `triage` are the only places that decide what happens to
//! `WireEvent::Unknown` and `WireEvent::Corrupt` frames. Provider code may
//! classify a frame but never triage it, so a mention of either variant
//! outside them, the classify layers and test code is a second policy table.
//! The same walk keeps raw serde parsing out
//! of streaming modules (exceptions live in `serde_policy_allowlist.txt`),
//! keeps wire payloads out of WARN logs, keeps runtimes from building
//! assistant turns by hand, and keeps encoders reading provider items only
//! through `AssistantContent::replay`.
//!
//! Every scan reads the shipped portion of each `.rs` file under `crates/`:
//! `#[cfg(test)]` items are skipped and test-only sibling modules skipped.
//! The scans are syntactic tripwires against drift, not security boundaries.

use std::collections::BTreeSet;
use std::path::Path;

use proc_macro2::{Delimiter, TokenStream, TokenTree};

/// The serde wall's exceptions: `path suffix | line snippet | justification`.
const SERDE_POLICY_ALLOWLIST: &str = include_str!("driver_adoption/serde_policy_allowlist.txt");
const SERDE_POLICY_ALLOWLIST_PATH: &str = "xtask/src/driver_adoption/serde_policy_allowlist.txt";

/// Path suffixes of the only files where the policy table and classifiers
/// name the triage variants. Matching the full suffix, not the basename,
/// keeps a foreign `adapter.rs` in scope.
const ALLOWED_POLICY_HOMES: &[&str] = &[
    // The reader each reply runs on, the driver and its HTTP framing half.
    "rig-core/src/wire/document.rs",
    "rig-core/src/driver.rs",
    "rig-core/src/driver/http_transport.rs",
    // The `Decoder` contract and `WireFrame`, which the variants are about.
    "rig-core/src/wire.rs",
    "rig-core/src/providers/internal/wire.rs",
];

/// Whether `path` is one of [`ALLOWED_POLICY_HOMES`]: the exemption both
/// guards share.
fn is_named_policy_home(path: &str) -> bool {
    ALLOWED_POLICY_HOMES
        .iter()
        .any(|suffix| path.ends_with(suffix))
}

/// Whether `path` may name the triage variants, for the triage guard only.
///
/// A provider's own `wire.rs`, and the modules under its `wire/`, is its
/// classify layer. Naming the variants there is not licence to raw-parse the
/// wire, so [`is_serde_wall_target`] does not consult this predicate.
fn is_policy_home(path: &str) -> bool {
    if let Some((_, providers)) = path.split_once("rig-core/src/providers/")
        && (providers.ends_with("/wire.rs") || providers.contains("/wire/"))
    {
        return true;
    }
    is_named_policy_home(path)
}

/// Directories that hold test harness code rather than shipped policy.
const SKIPPED_DIRS: &[&str] = &["tests", "test_utils", "fixtures", "target"];

struct Source {
    path: String,
    text: String,
    scan: Scan,
}

/// Keep source coordinates, not rendered tokens, for diagnostics and the allowlist.
#[derive(Default)]
struct Scan {
    wire: bool,
    policy_home_mentions: usize,
    triage: BTreeSet<usize>,
    serde: BTreeSet<usize>,
    warnings: Vec<String>,
    builds_turn: bool,
    reads_item: bool,
}

impl Source {
    fn new(path: String, text: String, tokens: TokenStream) -> Self {
        let mut scan = Scan::default();
        scan.visit(tokens, &text, false, false);
        Self { path, text, scan }
    }

    fn lines<'a>(&'a self, hits: &'a BTreeSet<usize>) -> impl Iterator<Item = (usize, &'a str)> {
        self.text
            .lines()
            .enumerate()
            .filter_map(move |(i, line)| hits.contains(&(i + 1)).then_some((i + 1, line)))
    }
}

/// Match within a delimiter at a time. Groups occupy one slot, so a gated
/// function's body ends its item regardless of what is inside it.
impl Scan {
    fn visit(&mut self, stream: TokenStream, text: &str, mut in_use: bool, mut tracing: bool) {
        let tokens: Vec<_> = stream.into_iter().collect();
        let words: Vec<_> = tokens
            .iter()
            .map(|token| match token {
                TokenTree::Group(group) => match group.delimiter() {
                    Delimiter::Brace => "{}".to_owned(),
                    Delimiter::Parenthesis => "()".to_owned(),
                    _ => "[]".to_owned(),
                },
                _ => token.to_string(),
            })
            .collect();
        let words: Vec<_> = words.iter().map(String::as_str).collect();
        let mut where_clause = false;
        let mut gated = false;
        let mut angles = 0usize;
        let mut frame_alias = false;
        for (i, token) in tokens.iter().enumerate() {
            let rest = words.get(i..).unwrap_or_default();
            let before = words.get(..i).unwrap_or_default();
            if let TokenTree::Group(group) = token {
                if before.ends_with(&["#"]) && group.delimiter() == Delimiter::Bracket {
                    match group.stream().to_string().as_str() {
                        "cfg (test)" => {
                            gated = true;
                            angles = 0;
                            where_clause = false;
                        }
                        "serde (other)" | "serde (untagged)" if !gated => {
                            self.serde.insert(group.span().start().line);
                        }
                        _ => {}
                    }
                }
                if !gated {
                    self.visit(group.stream(), text, in_use, tracing);
                }
            }
            if gated {
                // A comma ends a field, variant or arm, not a generic argument list.
                match rest {
                    ["<", ..] => angles += 1,
                    [">", ..] => angles = angles.saturating_sub(1),
                    ["where", ..] => where_clause = true,
                    [",", ..] if angles == 0 && !where_clause => gated = false,
                    [";" | "{}", ..] => gated = false,
                    _ => {}
                }
                continue;
            }
            let line = token.span().start().line;
            match rest {
                ["type", "Frame", "=", ..] => frame_alias = true,
                [";", ..] => {
                    frame_alias = false;
                    in_use = false;
                    tracing = false;
                }
                ["use", ..] => in_use = true,
                ["tracing", ..] if in_use => tracing = true,
                ["WireEvent" | "WireFrame", ..] if !frame_alias => self.wire = true,
                ["triage", "()", ..] => self.wire = true,
                [
                    "serde_json",
                    ":",
                    ":",
                    "from_str" | "from_slice" | "from_value",
                    ..,
                ] => {
                    self.serde.insert(line);
                }
                ["AssistantMessage", ":", ":", "new", "()", ..] => self.builds_turn = true,
                ["native_item" | "stale_item", "()", ..] => self.reads_item = true,
                [".", "native", tail @ ..] if !matches!(tail, ["=", ..] | [":", ":", ..]) => {
                    self.reads_item = true
                }
                [name @ ("warn" | "event"), "as", ..] if tracing => {
                    self.warnings.push(format!(
                        "{line}: a `use … {name} as …` alias hides WARN call sites from this scan"
                    ));
                }
                [name @ ("warn" | "event"), "!", ..] => {
                    if let Some(TokenTree::Group(body)) = tokens.get(i + 2)
                        && (*name == "warn" || body.stream().to_string().contains("Level :: WARN"))
                        && debug_capture(body.stream())
                    {
                        let range = token.span().byte_range().start..body.span().byte_range().end;
                        let first = text
                            .get(range)
                            .and_then(|s| s.lines().next())
                            .unwrap_or_default();
                        self.warnings.push(format!("{line}: {}", first.trim()));
                    }
                }
                _ => {}
            }
            if let ["WireEvent", ":", ":", variant, ..] = rest {
                self.policy_home_mentions += 1;
                if matches!(*variant, "Unknown" | "Corrupt") {
                    self.triage.insert(line);
                }
            }
        }
    }
}

/// Debug format specs end in `?}`. A `?field` capture may log only the discriminant.
fn debug_capture(stream: TokenStream) -> bool {
    let mut tokens = stream.into_iter().peekable();
    let mut field_start = true;
    while let Some(token) = tokens.next() {
        match &token {
            TokenTree::Literal(literal) if literal.to_string().contains("?}") => return true,
            TokenTree::Group(group) if debug_capture(group.stream()) => return true,
            TokenTree::Punct(p)
                if field_start
                    && p.as_char() == '?'
                    && matches!(tokens.peek(), Some(TokenTree::Ident(_))) =>
            {
                let capture: TokenStream = tokens
                    .by_ref()
                    .take_while(|t| !matches!(t, TokenTree::Punct(p) if p.as_char() == ','))
                    .collect();
                if !capture.to_string().contains("std :: mem :: discriminant") {
                    return true;
                }
                field_start = true;
                continue;
            }
            _ => {}
        }
        field_start = matches!(token, TokenTree::Punct(p) if matches!(p.as_char(), ',' | '='));
    }
    false
}

fn shipped_sources(workspace: &Path) -> Result<Vec<Source>, String> {
    let crates = workspace.join("crates");
    let mut parsed = Vec::new();
    let mut sources = Vec::new();
    for path in crate::support::files_under(&crates, Some("rs"))? {
        let relative = path.strip_prefix(&crates).unwrap_or(&path);
        if relative
            .components()
            .any(|part| SKIPPED_DIRS.iter().any(|skip| part.as_os_str() == *skip))
        {
            continue;
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|error| format!("could not read {}: {error}", path.display()))?;
        let tokens = text
            .parse::<TokenStream>()
            .map_err(|error| format!("could not tokenize {}: {error}", path.display()))?;
        let file = syn::parse2(tokens.clone())
            .map_err(|error| format!("could not parse {}: {error}", path.display()))?;
        parsed.push((path.clone(), file));
        sources.push((path, text, tokens));
    }
    let tests = crate::test_layout::test_only_files(&parsed);
    drop(parsed);
    Ok(sources
        .into_iter()
        .filter(|(path, ..)| !tests.contains(path))
        .map(|(path, text, tokens)| {
            let path = path
                .strip_prefix(workspace)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            Source::new(path, text, tokens)
        })
        .collect())
}

/// Files the walk must find, or it has collapsed (a moved crate, a renamed
/// directory) and every scan passes vacuously.
const WALK_FLOOR_FILES: &[&str] = &[
    "rig-core/src/operation/completion.rs",
    "rig-core/src/providers/internal/wire.rs",
    "rig-core/src/providers/anthropic/streaming.rs",
    "rig-core/src/providers/openai/responses_api/streaming.rs",
    "rig-bedrock/src/streaming.rs",
];

fn walk_floor(sources: &[Source]) -> Result<(), String> {
    let missing: Vec<&&str> = WALK_FLOOR_FILES
        .iter()
        .filter(|suffix| !sources.iter().any(|source| source.path.ends_with(*suffix)))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    Err(format!(
        "the source walk found nothing at {missing:?} — a collapsed walk \
         (moved crate, renamed directory) must fail loudly rather than let \
         every scan pass vacuously; walked {} files",
        sources.len()
    ))
}

/// Run every driver-adoption guard over the shipped sources under
/// `workspace/crates`, reporting each failing guard's message.
pub(crate) fn check(workspace: &Path) -> Result<(), String> {
    let sources = shipped_sources(workspace)?;
    walk_floor(&sources)?;
    let failures: Vec<String> = [
        every_triage_site_runs_on_the_single_policy_driver(&sources),
        streaming_modules_never_debug_print_wire_payloads_in_warn_logs(&sources),
        provider_streaming_modules_never_raw_parse_the_wire(&sources, SERDE_POLICY_ALLOWLIST),
        runtime_turns_come_from_folds(&sources),
        encoders_read_provider_items_only_through_replay(&sources),
    ]
    .into_iter()
    .filter_map(Result::err)
    .collect();
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n\n"))
    }
}

/// No provider restates the driver's Unknown/Corrupt policy table.
fn every_triage_site_runs_on_the_single_policy_driver(sources: &[Source]) -> Result<(), String> {
    let mut violations = Vec::new();
    let mut policy_home_mentions = 0usize;
    for source in sources {
        let path = &source.path;
        if is_policy_home(path) {
            policy_home_mentions += source.scan.policy_home_mentions;
            continue;
        }
        for (number, line) in source.lines(&source.scan.triage) {
            violations.push(format!("{path}:{number}: {}", line.trim()));
        }
    }
    if policy_home_mentions == 0 {
        return Err(
            "the policy homes no longer mention `WireEvent::` — the marker this \
             scan greps for cannot occur, so the scan is vacuous"
                .to_owned(),
        );
    }
    if !violations.is_empty() {
        return Err(format!(
            "Unknown/Corrupt triage restated outside the reply reader (wire/document.rs), \
             driver (driver.rs) and classify layer (wire.rs) — route it through \
             `Reader` / `triage` instead:\n{}",
            violations.join("\n")
        ));
    }
    Ok(())
}

/// Single-file providers whose streaming code sits in files the basename
/// pattern misses.
const SINGLE_FILE_STREAMING_MODULES: &[&str] =
    &["providers/copilot/mod.rs", "providers/chatgpt/mod.rs"];

/// Whether the serde wall scans `path`: its basename says streaming or
/// websocket, it is in [`SINGLE_FILE_STREAMING_MODULES`], or its shipped
/// content names the wire machinery, so a new helper is scanned the moment
/// it touches a frame. [`ALLOWED_POLICY_HOMES`], `rig-agent` (consumer-side)
/// and `test_utils` are exempt.
fn is_serde_wall_target(source: &Source) -> bool {
    let path = source.path.as_str();
    if path.contains("/rig-agent/") || path.contains("/test_utils/") {
        return false;
    }
    if is_named_policy_home(path) {
        return false;
    }
    let name = path.rsplit('/').next().unwrap_or(path);
    SINGLE_FILE_STREAMING_MODULES
        .iter()
        .any(|suffix| path.ends_with(suffix))
        || name.contains("streaming")
        || name.contains("websocket")
        || source.scan.wire
}

/// One allowlist entry: `path suffix | line snippet | justification`.
struct AllowlistEntry {
    path_suffix: String,
    snippet: String,
    used: bool,
}

fn parse_allowlist(raw: &str) -> Result<Vec<AllowlistEntry>, String> {
    raw.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let mut fields = line.splitn(3, '|').map(str::trim);
            let path_suffix = fields.next().unwrap_or_default().to_string();
            let snippet = fields.next().unwrap_or_default().to_string();
            let justification = fields.next().unwrap_or_default();
            if path_suffix.is_empty() || snippet.is_empty() || justification.is_empty() {
                return Err(format!(
                    "malformed serde_policy_allowlist.txt entry (need `path | snippet | justification`): {line}"
                ));
            }
            Ok(AllowlistEntry {
                path_suffix,
                snippet,
                used: false,
            })
        })
        .collect()
}

/// Scans one shipped source for raw serde markers, marking the allowlist
/// entries that cover them used. Returns the uncovered violations.
fn scan_streaming_source(source: &Source, allowlist: &mut [AllowlistEntry]) -> Vec<String> {
    let mut violations = Vec::new();
    let path = &source.path;
    for (number, line) in source.lines(&source.scan.serde) {
        let mut covered = false;
        for entry in allowlist.iter_mut() {
            if path.ends_with(entry.path_suffix.as_str()) && line.contains(&entry.snippet) {
                entry.used = true;
                covered = true;
            }
        }
        if !covered {
            violations.push(format!("{path}:{number}: {}", line.trim()));
        }
    }
    violations
}

/// Shipped streaming code never Debug-prints a wire payload into a WARN log.
/// Unmodeled frames can carry model output, and the one redaction policy
/// (kind and byte size only) is the reply's `Note::Unmodeled`. The scan
/// matters for payload types rig does not own (SDK frames, protos), whose
/// derived `Debug` prints wire content.
fn streaming_modules_never_debug_print_wire_payloads_in_warn_logs(
    sources: &[Source],
) -> Result<(), String> {
    let mut violations = Vec::new();
    let mut scanned_targets = 0usize;
    for source in sources.iter().filter(|source| is_serde_wall_target(source)) {
        scanned_targets += 1;
        violations.extend(
            source
                .scan
                .warnings
                .iter()
                .map(|warning| format!("{}:{warning}", source.path)),
        );
    }
    if scanned_targets <= 5 {
        return Err(format!(
            "the payload-warn scan scoped almost nothing ({scanned_targets} files) — vacuous"
        ));
    }
    if !violations.is_empty() {
        return Err(format!(
            "a WARN log Debug-captures a wire payload — queue a \
             `Note::Unmodeled` instead (kind + byte size only):\n{}",
            violations.join("\n")
        ));
    }
    Ok(())
}

/// Streaming modules the serde wall must scan, or its scoping collapsed. A
/// provider's classify layer is the triage guard's policy home and still a
/// serde wall target.
const SERDE_WALL_FLOOR: &[&str] = &[
    "rig-core/src/providers/anthropic/streaming.rs",
    "rig-core/src/providers/openai/responses_api/streaming.rs",
    "rig-bedrock/src/streaming.rs",
    "rig-core/src/providers/openai/wire/chat.rs",
];

/// Shipped provider streaming code never raw-parses the wire: decoding goes
/// through the `wire.rs` classifiers, and every exception is in `allowlist`
/// with a justification. An entry that covers nothing is stale.
fn provider_streaming_modules_never_raw_parse_the_wire(
    sources: &[Source],
    allowlist: &str,
) -> Result<(), String> {
    let mut allowlist = parse_allowlist(allowlist)?;
    let mut violations = Vec::new();
    let mut scanned_targets = Vec::new();
    for source in sources.iter().filter(|source| is_serde_wall_target(source)) {
        scanned_targets.push(source.path.as_str());
        violations.extend(scan_streaming_source(source, &mut allowlist));
    }

    for suffix in SERDE_WALL_FLOOR {
        if !scanned_targets.iter().any(|path| path.ends_with(suffix)) {
            return Err(format!(
                "the serde wall no longer scans {suffix} — its scoping collapsed; \
                 scanned {} targets",
                scanned_targets.len()
            ));
        }
    }

    if !violations.is_empty() {
        return Err(format!(
            "raw serde parsing in a provider streaming module — route wire decoding \
             through the `wire.rs` classify layer, or (for a genuine non-triage use) \
             add a `path | snippet | justification` entry to \
             {SERDE_POLICY_ALLOWLIST_PATH}:\n{}",
            violations.join("\n")
        ));
    }

    let stale: Vec<&str> = allowlist
        .iter()
        .filter(|entry| !entry.used)
        .map(|entry| entry.snippet.as_str())
        .collect();
    if !stale.is_empty() {
        return Err(format!(
            "stale serde_policy_allowlist.txt entries (the code they covered is gone \
             — delete them): {stale:?}"
        ));
    }
    Ok(())
}

/// Runtimes never build an assistant turn by hand: a turn that enters
/// history comes from a fold (`CompletionResponse::message`, `head`,
/// `continued`), so it keeps its origin and provider items.
fn runtime_turns_come_from_folds(sources: &[Source]) -> Result<(), String> {
    if !sources
        .iter()
        .any(|source| source.path.ends_with("rig-agent/src/run/streamed.rs"))
    {
        return Err("the walk covers the runtime".to_owned());
    }
    let offenders: Vec<&str> = sources
        .iter()
        .filter(|source| source.path.contains("/rig-agent/src/") && source.scan.builds_turn)
        .map(|source| source.path.as_str())
        .collect();
    if !offenders.is_empty() {
        return Err(format!(
            "runtime code builds assistant turns by hand: {offenders:?}"
        ));
    }
    Ok(())
}

/// The encoder roots whose provider-item reads go through `replay`.
const ENCODER_ROOTS: &[&str] = &[
    "/rig-core/src/providers/",
    "/rig-bedrock/src/",
    "/rig-vertexai/src/",
    "/rig-gemini-grpc/src/",
    "/rig-candle/src/",
];

/// Encoders read provider items only through `AssistantContent::replay`, so
/// the core alone decides what a current, edited or foreign item becomes.
fn encoders_read_provider_items_only_through_replay(sources: &[Source]) -> Result<(), String> {
    let mut offenders = Vec::new();
    for source in sources {
        if source.scan.reads_item && ENCODER_ROOTS.iter().any(|root| source.path.contains(root)) {
            offenders.push(source.path.as_str());
        }
    }
    if !offenders.is_empty() {
        return Err(format!(
            "encoders read provider items directly instead of through `replay`: {offenders:?}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
