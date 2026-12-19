//! A script in the live model's place: `[voice] script = "file.jsonl"`. It
//! tells the holder what a model would (heard, said, calls) and reads what
//! the holder answers, so the plugin's side of a voice session runs whole,
//! with rig's real tools, and no provider is dialed. For tests.
//!
//! Each non-empty, non-comment (`#` or `//`) line of the script file is one
//! JSON object representing a step:
//!
//! - `{"heard": "text"}` — sends [`Up::Heard`].
//! - `{"said": "text"}` — sends [`Up::Said`].
//! - `{"call": {"name": "...", "arguments": {...}}, "expect": "regex"?, "reject": "regex"?, "timeout_ms": N?, "capture": {"var": "regex"}?}`
//!   — sends [`Up::Call`] with a fresh monotonic id, waits up to `timeout_ms`
//!   (default 30 000) for the matching [`Down::Result`], checks optional
//!   `expect`/`reject` regexes and captures optional named groups.
//! - `{"sleep_ms": N}` — waits `N` milliseconds while buffering any arriving
//!   [`Down::Note`]s and reacting immediately to [`Down::Stop`].
//! - `{"await_note": "regex", "timeout_ms": N?, "reject": "regex"?, "capture": {"var": "regex"}?}`
//!   — waits for a queued or newly arriving [`Down::Note`] matching the regex.
//!   Notes that arrive while waiting for something else are kept in arrival
//!   order and matched by later `await_note` steps.
//! - `{"no_note": "regex", "for_ms": N}` — asserts no queued or arriving
//!   [`Down::Note`] matches the regex for `N` milliseconds.
//! - `{"expect_instructions": "regex", "reject": "regex"?}` — checks
//!   `config.instructions` against the given regex(es).
//! - `{"mark": "label"}` — records a `script_mark` event in the debug trace
//!   so external test drivers can synchronize without races.
//!
//! String values in steps may reference variables captured by earlier steps
//! with `{{var}}`. Every step and its pass/fail outcome is recorded through
//! `config.trace` (`script_start`, `script_step`, `script_mark`,
//! `script_note_queued`, `script_done`). After the last step the source stays
//! listening until [`Down::Stop`] or channel disconnect, then returns `Ok(())`.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use regex::Regex;
use serde_json::{Map, Value, json};

use crate::engine::{Config, Down, Up};
use crate::trace::Trace;

/// Default timeout for waiting on a tool result or note, in milliseconds.
const DEFAULT_TIMEOUT_MS: u64 = 30_000;

/// Runs the script until it was told to stop. `Ok` when stopped.
pub fn run(
    script: &Path,
    config: &Config,
    downs: &Receiver<Down>,
    tell: &impl Fn(Up),
) -> Result<(), String> {
    let raw = std::fs::read_to_string(script)
        .map_err(|error| format!("cannot read voice script {}: {error}", script.display()))?;
    let steps = parse_script(&raw)?;

    config.trace.record(
        "script_start",
        json!({
            "path": script.display().to_string(),
            "steps": steps.len(),
        }),
    );

    tell(Up::Listening);

    let mut runner = Runner {
        trace: &config.trace,
        instructions: &config.instructions,
        downs,
        tell,
        next_call_id: 0,
        pending_notes: VecDeque::new(),
        vars: BTreeMap::new(),
        passed: 0,
        failed: 0,
    };

    let mut stopped = false;
    for step in &steps {
        if runner.execute(step) == Flow::Stop {
            stopped = true;
            break;
        }
    }

    config.trace.record(
        "script_done",
        json!({
            "ok": runner.failed == 0 && !stopped,
            "steps": steps.len(),
            "passed": runner.passed,
            "failed": runner.failed,
            "stopped": stopped,
            "pending_notes": runner.pending_notes.len(),
        }),
    );

    if !stopped {
        runner.wait_for_stop();
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    Continue,
    Stop,
}

struct Runner<'a, F> {
    trace: &'a Trace,
    instructions: &'a str,
    downs: &'a Receiver<Down>,
    tell: &'a F,
    next_call_id: u64,
    pending_notes: VecDeque<String>,
    vars: BTreeMap<String, String>,
    passed: usize,
    failed: usize,
}

impl<F: Fn(Up)> Runner<'_, F> {
    fn execute(&mut self, step: &Step) -> Flow {
        match &step.kind {
            StepKind::Heard(text) => self.run_heard(step.line, text),
            StepKind::Said(text) => self.run_said(step.line, text),
            StepKind::Call(call) => self.run_call(step.line, call),
            StepKind::SleepMs(ms) => self.run_sleep(step.line, *ms),
            StepKind::AwaitNote(await_note) => self.run_await_note(step.line, await_note),
            StepKind::NoNote(no_note) => self.run_no_note(step.line, no_note),
            StepKind::ExpectInstructions(check) => self.run_expect_instructions(step.line, check),
            StepKind::Mark(label) => self.run_mark(step.line, label),
        }
    }

    fn finish_step(&mut self, pass: bool, mut fields: Map<String, Value>) {
        if pass {
            self.passed += 1;
        } else {
            self.failed += 1;
        }
        fields.insert("pass".to_owned(), json!(pass));
        self.trace.record("script_step", Value::Object(fields));
    }

    fn queue_note(&mut self, text: String) {
        self.trace
            .record("script_note_queued", json!({"text": text}));
        self.pending_notes.push_back(text);
    }

    fn run_heard(&mut self, line: usize, template: &str) -> Flow {
        let mut fields = Map::new();
        fields.insert("line".to_owned(), json!(line));
        fields.insert("kind".to_owned(), json!("heard"));
        match interpolate(template, &self.vars) {
            Ok(text) => {
                fields.insert("text".to_owned(), json!(text));
                (self.tell)(Up::Heard(text));
                self.finish_step(true, fields);
            }
            Err(reason) => {
                fields.insert("reason".to_owned(), json!(reason));
                self.finish_step(false, fields);
            }
        }
        Flow::Continue
    }

    fn run_said(&mut self, line: usize, template: &str) -> Flow {
        let mut fields = Map::new();
        fields.insert("line".to_owned(), json!(line));
        fields.insert("kind".to_owned(), json!("said"));
        match interpolate(template, &self.vars) {
            Ok(text) => {
                fields.insert("text".to_owned(), json!(text));
                (self.tell)(Up::Said(text));
                self.finish_step(true, fields);
            }
            Err(reason) => {
                fields.insert("reason".to_owned(), json!(reason));
                self.finish_step(false, fields);
            }
        }
        Flow::Continue
    }

    fn run_mark(&mut self, line: usize, label: &str) -> Flow {
        self.trace
            .record("script_mark", json!({"line": line, "mark": label}));
        let mut fields = Map::new();
        fields.insert("line".to_owned(), json!(line));
        fields.insert("kind".to_owned(), json!("mark"));
        fields.insert("mark".to_owned(), json!(label));
        self.finish_step(true, fields);
        Flow::Continue
    }

    fn run_sleep(&mut self, line: usize, ms: u64) -> Flow {
        let deadline = Instant::now() + Duration::from_millis(ms);
        loop {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            if remaining.is_zero() {
                break;
            }
            match self.downs.recv_timeout(remaining) {
                Ok(Down::Stop) | Err(RecvTimeoutError::Disconnected) => return Flow::Stop,
                Ok(Down::Note(text) | Down::Reminder { text, .. }) => self.queue_note(text),
                Ok(Down::Result { id, output }) => {
                    self.trace.record(
                        "script_unexpected_result",
                        json!({"line": line, "id": id, "output": output}),
                    );
                }
                Err(RecvTimeoutError::Timeout) => break,
            }
        }
        let mut fields = Map::new();
        fields.insert("line".to_owned(), json!(line));
        fields.insert("kind".to_owned(), json!("sleep_ms"));
        fields.insert("ms".to_owned(), json!(ms));
        self.finish_step(true, fields);
        Flow::Continue
    }

    fn run_call(&mut self, line: usize, call: &CallStep) -> Flow {
        let mut fields = Map::new();
        fields.insert("line".to_owned(), json!(line));
        fields.insert("kind".to_owned(), json!("call"));
        fields.insert("name".to_owned(), json!(call.name));

        let arguments = match interpolate_json(&call.arguments, &self.vars) {
            Ok(value) => value,
            Err(reason) => {
                fields.insert("reason".to_owned(), json!(reason));
                self.finish_step(false, fields);
                return Flow::Continue;
            }
        };
        let arguments_json = match serde_json::to_string(&arguments) {
            Ok(serialized) => serialized,
            Err(error) => {
                fields.insert(
                    "reason".to_owned(),
                    json!(format!("cannot serialize arguments: {error}")),
                );
                self.finish_step(false, fields);
                return Flow::Continue;
            }
        };
        fields.insert("arguments".to_owned(), arguments);

        self.next_call_id += 1;
        let call_id = self.next_call_id;
        fields.insert("id".to_owned(), json!(call_id));

        (self.tell)(Up::Call {
            id: call_id,
            name: call.name.clone(),
            arguments: arguments_json,
        });

        let deadline = Instant::now() + Duration::from_millis(call.timeout_ms);
        let output = loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                fields.insert(
                    "reason".to_owned(),
                    json!(format!(
                        "timed out after {} ms waiting for result of call {call_id} ({})",
                        call.timeout_ms, call.name
                    )),
                );
                self.finish_step(false, fields);
                return Flow::Continue;
            }
            match self.downs.recv_timeout(remaining) {
                Ok(Down::Stop) | Err(RecvTimeoutError::Disconnected) => return Flow::Stop,
                Ok(Down::Note(text) | Down::Reminder { text, .. }) => self.queue_note(text),
                Ok(Down::Result { id, output }) if id == call_id => break output,
                Ok(Down::Result { id, output }) => {
                    self.trace.record(
                        "script_unexpected_result",
                        json!({"line": line, "expected_id": call_id, "id": id, "output": output}),
                    );
                }
                Err(RecvTimeoutError::Timeout) => {
                    fields.insert(
                        "reason".to_owned(),
                        json!(format!(
                            "timed out after {} ms waiting for result of call {call_id} ({})",
                            call.timeout_ms, call.name
                        )),
                    );
                    self.finish_step(false, fields);
                    return Flow::Continue;
                }
            }
        };

        fields.insert("output".to_owned(), json!(output));
        let (pass, reason, captured) = self.check_text(
            &output,
            call.expect.as_ref(),
            call.reject.as_ref(),
            &call.capture,
        );
        if let Some(expect) = &call.expect {
            fields.insert("expect".to_owned(), json!(expect.raw()));
        }
        if let Some(reject) = &call.reject {
            fields.insert("reject".to_owned(), json!(reject.raw()));
        }
        if !captured.is_empty() {
            fields.insert("captured".to_owned(), json!(captured));
        }
        if let Some(reason) = reason {
            fields.insert("reason".to_owned(), json!(reason));
        }
        self.finish_step(pass, fields);
        Flow::Continue
    }

    fn run_await_note(&mut self, line: usize, step: &AwaitNoteStep) -> Flow {
        let mut fields = Map::new();
        fields.insert("line".to_owned(), json!(line));
        fields.insert("kind".to_owned(), json!("await_note"));
        fields.insert("pattern".to_owned(), json!(step.pattern.raw()));

        let matcher = match step.pattern.resolve(&self.vars) {
            Ok(regex) => regex,
            Err(reason) => {
                fields.insert("reason".to_owned(), json!(reason));
                self.finish_step(false, fields);
                return Flow::Continue;
            }
        };

        let queued_hit = self
            .pending_notes
            .iter()
            .position(|note| matcher.is_match(note))
            .and_then(|index| self.pending_notes.remove(index));

        let matched = if let Some(note) = queued_hit {
            Some(note)
        } else {
            let deadline = Instant::now() + Duration::from_millis(step.timeout_ms);
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break None;
                }
                match self.downs.recv_timeout(remaining) {
                    Ok(Down::Stop) | Err(RecvTimeoutError::Disconnected) => return Flow::Stop,
                    Ok(Down::Note(text) | Down::Reminder { text, .. }) => {
                        if matcher.is_match(&text) {
                            break Some(text);
                        }
                        self.queue_note(text);
                    }
                    Ok(Down::Result { id, output }) => {
                        self.trace.record(
                            "script_unexpected_result",
                            json!({"line": line, "id": id, "output": output}),
                        );
                    }
                    Err(RecvTimeoutError::Timeout) => break None,
                }
            }
        };

        let Some(note) = matched else {
            let queued: Vec<&str> = self.pending_notes.iter().map(String::as_str).collect();
            fields.insert("pending_notes".to_owned(), json!(queued));
            fields.insert(
                "reason".to_owned(),
                json!(format!(
                    "timed out after {} ms waiting for note matching {:?}",
                    step.timeout_ms,
                    step.pattern.raw()
                )),
            );
            self.finish_step(false, fields);
            return Flow::Continue;
        };

        fields.insert("note".to_owned(), json!(note));
        let (pass, reason, captured) =
            self.check_text(&note, None, step.reject.as_ref(), &step.capture);
        if let Some(reject) = &step.reject {
            fields.insert("reject".to_owned(), json!(reject.raw()));
        }
        if !captured.is_empty() {
            fields.insert("captured".to_owned(), json!(captured));
        }
        if let Some(reason) = reason {
            fields.insert("reason".to_owned(), json!(reason));
        }
        self.finish_step(pass, fields);
        Flow::Continue
    }

    fn run_no_note(&mut self, line: usize, step: &NoNoteStep) -> Flow {
        let mut fields = Map::new();
        fields.insert("line".to_owned(), json!(line));
        fields.insert("kind".to_owned(), json!("no_note"));
        fields.insert("pattern".to_owned(), json!(step.pattern.raw()));
        fields.insert("for_ms".to_owned(), json!(step.for_ms));

        let matcher = match step.pattern.resolve(&self.vars) {
            Ok(regex) => regex,
            Err(reason) => {
                fields.insert("reason".to_owned(), json!(reason));
                self.finish_step(false, fields);
                return Flow::Continue;
            }
        };

        if let Some(index) = self
            .pending_notes
            .iter()
            .position(|note| matcher.is_match(note))
        {
            let note = self.pending_notes.remove(index).unwrap_or_default();
            fields.insert("note".to_owned(), json!(note));
            fields.insert(
                "reason".to_owned(),
                json!(format!(
                    "unexpected note already queued matching {:?}",
                    step.pattern.raw()
                )),
            );
            self.finish_step(false, fields);
            return Flow::Continue;
        }

        let deadline = Instant::now() + Duration::from_millis(step.for_ms);
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.finish_step(true, fields);
                return Flow::Continue;
            }
            match self.downs.recv_timeout(remaining) {
                Ok(Down::Stop) | Err(RecvTimeoutError::Disconnected) => return Flow::Stop,
                Ok(Down::Note(text) | Down::Reminder { text, .. }) => {
                    if matcher.is_match(&text) {
                        fields.insert("note".to_owned(), json!(text));
                        fields.insert(
                            "reason".to_owned(),
                            json!(format!(
                                "unexpected note arrived matching {:?}",
                                step.pattern.raw()
                            )),
                        );
                        self.finish_step(false, fields);
                        return Flow::Continue;
                    }
                    self.queue_note(text);
                }
                Ok(Down::Result { id, output }) => {
                    self.trace.record(
                        "script_unexpected_result",
                        json!({"line": line, "id": id, "output": output}),
                    );
                }
                Err(RecvTimeoutError::Timeout) => {
                    self.finish_step(true, fields);
                    return Flow::Continue;
                }
            }
        }
    }

    fn run_expect_instructions(&mut self, line: usize, check: &InstructionsStep) -> Flow {
        let mut fields = Map::new();
        fields.insert("line".to_owned(), json!(line));
        fields.insert("kind".to_owned(), json!("expect_instructions"));
        fields.insert("pattern".to_owned(), json!(check.expect.raw()));
        if let Some(reject) = &check.reject {
            fields.insert("reject".to_owned(), json!(reject.raw()));
        }
        let (pass, reason, captured) = self.check_text(
            self.instructions,
            Some(&check.expect),
            check.reject.as_ref(),
            &check.capture,
        );
        if !captured.is_empty() {
            fields.insert("captured".to_owned(), json!(captured));
        }
        if let Some(reason) = reason {
            fields.insert("reason".to_owned(), json!(reason));
        }
        self.finish_step(pass, fields);
        Flow::Continue
    }

    fn check_text(
        &mut self,
        text: &str,
        expect: Option<&PatternSpec>,
        reject: Option<&PatternSpec>,
        captures: &[(String, PatternSpec)],
    ) -> (bool, Option<String>, BTreeMap<String, String>) {
        let mut errors = Vec::new();
        let mut captured = BTreeMap::new();

        if let Some(expect) = expect {
            match expect.resolve(&self.vars) {
                Ok(regex) => {
                    if !regex.is_match(text) {
                        errors.push(format!("did not match expect {:?}", expect.raw()));
                    }
                }
                Err(reason) => errors.push(reason),
            }
        }
        if let Some(reject) = reject {
            match reject.resolve(&self.vars) {
                Ok(regex) => {
                    if regex.is_match(text) {
                        errors.push(format!("matched forbidden reject {:?}", reject.raw()));
                    }
                }
                Err(reason) => errors.push(reason),
            }
        }
        for (name, spec) in captures {
            match spec.resolve(&self.vars) {
                Ok(regex) => {
                    let hit = regex.captures(text).and_then(|caps| {
                        caps.get(1)
                            .or_else(|| caps.get(0))
                            .map(|m| m.as_str().to_owned())
                    });
                    match hit {
                        Some(value) => {
                            self.vars.insert(name.clone(), value.clone());
                            captured.insert(name.clone(), value);
                        }
                        None => {
                            errors.push(format!(
                                "capture {name:?} pattern {:?} did not match",
                                spec.raw()
                            ));
                        }
                    }
                }
                Err(reason) => errors.push(reason),
            }
        }

        if errors.is_empty() {
            (true, None, captured)
        } else {
            (false, Some(errors.join("; ")), captured)
        }
    }

    fn wait_for_stop(&self) {
        while let Ok(down) = self.downs.recv() {
            match down {
                Down::Stop => break,
                Down::Note(text) | Down::Reminder { text, .. } => {
                    self.trace
                        .record("script_note_trailing", json!({"text": text}));
                }
                Down::Result { id, output } => {
                    self.trace.record(
                        "script_unexpected_result",
                        json!({"id": id, "output": output}),
                    );
                }
            }
        }
    }
}

struct Step {
    line: usize,
    kind: StepKind,
}

enum StepKind {
    Heard(String),
    Said(String),
    Call(CallStep),
    SleepMs(u64),
    AwaitNote(AwaitNoteStep),
    NoNote(NoNoteStep),
    ExpectInstructions(InstructionsStep),
    Mark(String),
}

struct CallStep {
    name: String,
    arguments: Value,
    expect: Option<PatternSpec>,
    reject: Option<PatternSpec>,
    timeout_ms: u64,
    capture: Vec<(String, PatternSpec)>,
}

struct AwaitNoteStep {
    pattern: PatternSpec,
    reject: Option<PatternSpec>,
    timeout_ms: u64,
    capture: Vec<(String, PatternSpec)>,
}

struct NoNoteStep {
    pattern: PatternSpec,
    for_ms: u64,
}

struct InstructionsStep {
    expect: PatternSpec,
    reject: Option<PatternSpec>,
    capture: Vec<(String, PatternSpec)>,
}

/// A regex pattern that is either precompiled (no `{{var}}` placeholders) or
/// compiled after interpolation at run time.
enum PatternSpec {
    Compiled { raw: String, regex: Regex },
    Template(String),
}

impl PatternSpec {
    fn parse(raw: String, line: usize, field: &str) -> Result<Self, String> {
        if raw.contains("{{") {
            Ok(Self::Template(raw))
        } else {
            let regex = Regex::new(&raw)
                .map_err(|error| format!("script line {line}: invalid {field} regex: {error}"))?;
            Ok(Self::Compiled { raw, regex })
        }
    }

    fn raw(&self) -> &str {
        match self {
            Self::Compiled { raw, .. } | Self::Template(raw) => raw,
        }
    }

    fn resolve(&self, vars: &BTreeMap<String, String>) -> Result<Regex, String> {
        match self {
            Self::Compiled { regex, .. } => Ok(regex.clone()),
            Self::Template(template) => {
                let expanded = interpolate(template, vars)?;
                Regex::new(&expanded)
                    .map_err(|error| format!("invalid expanded regex {expanded:?}: {error}"))
            }
        }
    }
}

fn parse_script(raw: &str) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    for (index, line_text) in raw.lines().enumerate() {
        let line = index + 1;
        let trimmed = line_text.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
            continue;
        }
        let value: Value = serde_json::from_str(trimmed)
            .map_err(|error| format!("script line {line}: invalid JSON: {error}"))?;
        let object = value
            .as_object()
            .ok_or_else(|| format!("script line {line}: expected a JSON object"))?;
        let kind = parse_step(line, object)?;
        steps.push(Step { line, kind });
    }
    Ok(steps)
}

fn parse_step(line: usize, object: &Map<String, Value>) -> Result<StepKind, String> {
    let primary_keys = [
        "heard",
        "said",
        "call",
        "sleep_ms",
        "await_note",
        "no_note",
        "expect_instructions",
        "mark",
    ];
    let matched: Vec<&str> = primary_keys
        .iter()
        .copied()
        .filter(|key| object.contains_key(*key))
        .collect();
    if matched.len() != 1 {
        return Err(format!(
            "script line {line}: expected exactly one step key ({}), found {:?}",
            primary_keys.join(", "),
            matched
        ));
    }

    match matched[0] {
        "heard" => {
            check_allowed_keys(line, object, &["heard"])?;
            Ok(StepKind::Heard(req_string(line, object, "heard")?))
        }
        "said" => {
            check_allowed_keys(line, object, &["said"])?;
            Ok(StepKind::Said(req_string(line, object, "said")?))
        }
        "mark" => {
            check_allowed_keys(line, object, &["mark"])?;
            Ok(StepKind::Mark(req_string(line, object, "mark")?))
        }
        "sleep_ms" => {
            check_allowed_keys(line, object, &["sleep_ms"])?;
            Ok(StepKind::SleepMs(req_u64(line, object, "sleep_ms")?))
        }
        "call" => {
            check_allowed_keys(
                line,
                object,
                &["call", "expect", "reject", "timeout_ms", "capture"],
            )?;
            let call_obj = object
                .get("call")
                .and_then(Value::as_object)
                .ok_or_else(|| format!("script line {line}: `call` must be an object"))?;
            check_allowed_keys(line, call_obj, &["name", "arguments"])?;
            let name = req_string(line, call_obj, "name")?;
            let arguments = call_obj
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return Err(format!(
                    "script line {line}: `call.arguments` must be a JSON object"
                ));
            }
            let expect = opt_pattern(line, object, "expect")?;
            let reject = opt_pattern(line, object, "reject")?;
            let timeout_ms = opt_u64(line, object, "timeout_ms")?.unwrap_or(DEFAULT_TIMEOUT_MS);
            let capture = opt_captures(line, object)?;
            Ok(StepKind::Call(CallStep {
                name,
                arguments,
                expect,
                reject,
                timeout_ms,
                capture,
            }))
        }
        "await_note" => {
            check_allowed_keys(
                line,
                object,
                &["await_note", "timeout_ms", "reject", "capture"],
            )?;
            let raw = req_string(line, object, "await_note")?;
            let pattern = PatternSpec::parse(raw, line, "await_note")?;
            let reject = opt_pattern(line, object, "reject")?;
            let timeout_ms = opt_u64(line, object, "timeout_ms")?.unwrap_or(DEFAULT_TIMEOUT_MS);
            let capture = opt_captures(line, object)?;
            Ok(StepKind::AwaitNote(AwaitNoteStep {
                pattern,
                reject,
                timeout_ms,
                capture,
            }))
        }
        "no_note" => {
            check_allowed_keys(line, object, &["no_note", "for_ms"])?;
            let raw = req_string(line, object, "no_note")?;
            let pattern = PatternSpec::parse(raw, line, "no_note")?;
            let for_ms = req_u64(line, object, "for_ms")?;
            Ok(StepKind::NoNote(NoNoteStep { pattern, for_ms }))
        }
        "expect_instructions" => {
            check_allowed_keys(
                line,
                object,
                &["expect_instructions", "reject", "capture"],
            )?;
            let raw = req_string(line, object, "expect_instructions")?;
            let expect = PatternSpec::parse(raw, line, "expect_instructions")?;
            let reject = opt_pattern(line, object, "reject")?;
            let capture = opt_captures(line, object)?;
            Ok(StepKind::ExpectInstructions(InstructionsStep {
                expect,
                reject,
                capture,
            }))
        }
        other => Err(format!("script line {line}: unknown step {other:?}")),
    }
}

fn check_allowed_keys(
    line: usize,
    object: &Map<String, Value>,
    allowed: &[&str],
) -> Result<(), String> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "script line {line}: unknown field {key:?} (allowed: {})",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

fn req_string(line: usize, object: &Map<String, Value>, key: &str) -> Result<String, String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("script line {line}: `{key}` must be a string"))
}

fn req_u64(line: usize, object: &Map<String, Value>, key: &str) -> Result<u64, String> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("script line {line}: `{key}` must be a non-negative integer"))
}

fn opt_u64(line: usize, object: &Map<String, Value>, key: &str) -> Result<Option<u64>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("script line {line}: `{key}` must be a non-negative integer")),
    }
}

fn opt_pattern(
    line: usize,
    object: &Map<String, Value>,
    key: &str,
) -> Result<Option<PatternSpec>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let raw = value
                .as_str()
                .ok_or_else(|| format!("script line {line}: `{key}` must be a string"))?;
            PatternSpec::parse(raw.to_owned(), line, key).map(Some)
        }
    }
}

fn opt_captures(
    line: usize,
    object: &Map<String, Value>,
) -> Result<Vec<(String, PatternSpec)>, String> {
    let Some(value) = object.get("capture") else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let map = value
        .as_object()
        .ok_or_else(|| format!("script line {line}: `capture` must be an object"))?;
    let mut out = Vec::with_capacity(map.len());
    for (name, pattern_val) in map {
        let raw = pattern_val.as_str().ok_or_else(|| {
            format!("script line {line}: `capture.{name}` must be a regex string")
        })?;
        let spec = PatternSpec::parse(raw.to_owned(), line, &format!("capture.{name}"))?;
        out.push((name.clone(), spec));
    }
    Ok(out)
}

fn interpolate(template: &str, vars: &BTreeMap<String, String>) -> Result<String, String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(start) = rest.find("{{") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find("}}") else {
            return Err(format!("unclosed template placeholder in {template:?}"));
        };
        let name = after[..end].trim();
        let value = vars
            .get(name)
            .ok_or_else(|| format!("missing captured variable {name:?}"))?;
        out.push_str(value);
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    Ok(out)
}

fn interpolate_json(value: &Value, vars: &BTreeMap<String, String>) -> Result<Value, String> {
    match value {
        Value::String(text) => interpolate(text, vars).map(Value::String),
        Value::Array(items) => items
            .iter()
            .map(|item| interpolate_json(item, vars))
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (key, val) in map {
                out.insert(key.clone(), interpolate_json(val, vars)?);
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Provider;
    use std::path::PathBuf;
    use std::sync::mpsc::channel;
    use std::sync::{Arc, Mutex};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let base = std::env::var_os("TMPDIR")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let dir = base.join(format!("rig-voice-script-{tag}-{}-{id}", std::process::id()));
            let _ = std::fs::create_dir_all(&dir);
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_config(trace_path: &Path, instructions: &str) -> Config {
        Config {
            provider: Provider::OpenAi,
            model: "test".to_owned(),
            voice: None,
            key: String::new(),
            instructions: instructions.to_owned(),
            tools: Vec::new(),
            source: crate::engine::Source::Script(PathBuf::new()),
            wire_out: None,
            speaker: false,
            barge_in: false,
            gate: 0,
            idle_close: None,
            trace: Trace::open(trace_path),
            record: None,
            turn_detection: None,
            recover_bursts: false,
        }
    }

    fn read_trace(path: &Path) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .collect()
    }

    #[test]
    fn missing_and_malformed_scripts_return_error_naming_line() {
        let dir = TempDir::new("errors");
        let cfg = test_config(&dir.path().join("debug.jsonl"), "");
        let (_tx, rx) = channel::<Down>();

        let missing = run(&dir.path().join("nope.jsonl"), &cfg, &rx, &|_| {});
        assert!(missing.is_err());

        let bad_json = dir.path().join("bad-json.jsonl");
        std::fs::write(&bad_json, "{\"heard\": \"hi\"}\n{not json\n").expect("write");
        let err = run(&bad_json, &cfg, &rx, &|_| {}).expect_err("must fail");
        assert!(err.contains("line 2"), "unexpected err: {err}");

        let bad_regex = dir.path().join("bad-regex.jsonl");
        std::fs::write(
            &bad_regex,
            "\n# comment\n{\"await_note\": \"[broken\", \"timeout_ms\": 50}\n",
        )
        .expect("write");
        let err = run(&bad_regex, &cfg, &rx, &|_| {}).expect_err("must fail");
        assert!(err.contains("line 3"), "unexpected err: {err}");

        let bad_key = dir.path().join("bad-key.jsonl");
        std::fs::write(&bad_key, "{\"heard\": \"ok\", \"extra\": 1}\n").expect("write");
        let err = run(&bad_key, &cfg, &rx, &|_| {}).expect_err("must fail");
        assert!(err.contains("line 1"), "unexpected err: {err}");
    }

    #[test]
    fn plays_steps_buffers_notes_captures_ids_and_stops_cleanly() {
        let dir = TempDir::new("full");
        let script_path = dir.path().join("s.jsonl");
        let trace_path = dir.path().join("debug.jsonl");
        std::fs::write(
            &script_path,
            concat!(
                "# full flow test\n",
                "{\"expect_instructions\": \"Agent 1.*main\"}\n",
                "{\"heard\": \"switch to two\"}\n",
                "{\"call\": {\"name\": \"switch_agent\", \"arguments\": {\"agent\": 2}}, \"expect\": \"Agent 2 \\\\(api\\\\)\"}\n",
                "{\"said\": \"Switched to two.\"}\n",
                "{\"mark\": \"after_switch\"}\n",
                "{\"await_note\": \"Agent 2.*asks question\", \"timeout_ms\": 2000, \"capture\": {\"qid\": \"question ([a-z0-9-]+)\"}}\n",
                "{\"call\": {\"name\": \"answer_question\", \"arguments\": {\"question\": \"{{qid}}\", \"choice\": \"allow\"}}, \"expect\": \"Answered q-77\"}\n",
                "{\"await_note\": \"Agent 2.*finished\", \"timeout_ms\": 2000}\n",
                "{\"no_note\": \"Agent 3.*finished\", \"for_ms\": 40}\n",
            ),
        )
        .expect("write");

        let cfg = test_config(&trace_path, "Roster:\nAgent 1 (main) [selected]\n");
        let (down_tx, down_rx) = channel::<Down>();
        let (up_tx, up_rx) = channel::<Up>();

        let cfg_clone = cfg.clone();
        let script_clone = script_path.clone();
        let handle = std::thread::spawn(move || {
            run(&script_clone, &cfg_clone, &down_rx, &|up| {
                let _ = up_tx.send(up);
            })
        });

        assert_eq!(
            up_rx.recv_timeout(Duration::from_secs(2)).ok(),
            Some(Up::Listening)
        );
        assert_eq!(
            up_rx.recv_timeout(Duration::from_secs(2)).ok(),
            Some(Up::Heard("switch to two".to_owned()))
        );

        // First call: switch_agent. Send TWO notes BEFORE sending the result
        // to prove notes arriving while waiting for a result are buffered in order.
        let call1 = up_rx.recv_timeout(Duration::from_secs(2)).expect("call1");
        let Up::Call {
            id: id1,
            name,
            arguments,
        } = call1
        else {
            panic!("expected Call, got {call1:?}");
        };
        assert_eq!(name, "switch_agent");
        assert!(arguments.contains("\"agent\":2"));
        down_tx
            .send(Down::Note(
                "Agent 2 (api) asks question q-77: Allow?".to_owned(),
            ))
            .expect("send note 1");
        down_tx
            .send(Down::Note("Agent 2 (api) finished its turn.".to_owned()))
            .expect("send note 2");
        down_tx
            .send(Down::Result {
                id: id1,
                output: "Selected: Agent 2 (api) — idle.".to_owned(),
            })
            .expect("send result 1");

        assert_eq!(
            up_rx.recv_timeout(Duration::from_secs(2)).ok(),
            Some(Up::Said("Switched to two.".to_owned()))
        );

        // Second call must have interpolated `{{qid}}` = "q-77".
        let call2 = up_rx.recv_timeout(Duration::from_secs(2)).expect("call2");
        let Up::Call {
            id: id2,
            name,
            arguments,
        } = call2
        else {
            panic!("expected Call, got {call2:?}");
        };
        assert_eq!(name, "answer_question");
        assert_ne!(id1, id2);
        let args: Value = serde_json::from_str(&arguments).expect("json");
        assert_eq!(args.get("question").and_then(Value::as_str), Some("q-77"));
        down_tx
            .send(Down::Result {
                id: id2,
                output: "Answered q-77.".to_owned(),
            })
            .expect("send result 2");

        // Wait briefly for `no_note` (40ms) to finish and trace `script_done`.
        std::thread::sleep(Duration::from_millis(120));
        down_tx.send(Down::Stop).expect("stop");
        assert_eq!(handle.join().expect("join"), Ok(()));

        let records = read_trace(&trace_path);
        let done = records
            .iter()
            .find(|r| r.get("t").and_then(Value::as_str) == Some("script_done"))
            .expect("script_done");
        assert_eq!(done.get("ok").and_then(Value::as_bool), Some(true));
        assert_eq!(done.get("failed").and_then(Value::as_u64), Some(0));
        assert_eq!(done.get("passed").and_then(Value::as_u64), Some(9));
    }

    #[test]
    fn queued_notes_preserve_fifo_order_for_same_pattern() {
        let dir = TempDir::new("fifo");
        let script_path = dir.path().join("fifo.jsonl");
        let trace_path = dir.path().join("debug.jsonl");
        std::fs::write(
            &script_path,
            concat!(
                "{\"sleep_ms\": 40}\n",
                "{\"await_note\": \"finished\", \"timeout_ms\": 500, \"capture\": {\"first\": \"Agent (\\\\d+)\"}}\n",
                "{\"await_note\": \"finished\", \"timeout_ms\": 500, \"capture\": {\"second\": \"Agent (\\\\d+)\"}}\n",
                "{\"said\": \"{{first}}-{{second}}\"}\n",
            ),
        )
        .expect("write");

        let cfg = test_config(&trace_path, "");
        let (down_tx, down_rx) = channel::<Down>();
        let (up_tx, up_rx) = channel::<Up>();
        let cfg_clone = cfg.clone();
        let script_clone = script_path.clone();
        let handle = std::thread::spawn(move || {
            run(&script_clone, &cfg_clone, &down_rx, &|up| {
                let _ = up_tx.send(up);
            })
        });

        assert_eq!(
            up_rx.recv_timeout(Duration::from_secs(2)).ok(),
            Some(Up::Listening)
        );
        down_tx
            .send(Down::Note("Agent 2 finished".to_owned()))
            .expect("n1");
        down_tx
            .send(Down::Note("Agent 4 finished".to_owned()))
            .expect("n2");

        assert_eq!(
            up_rx.recv_timeout(Duration::from_secs(2)).ok(),
            Some(Up::Said("2-4".to_owned()))
        );
        down_tx.send(Down::Stop).expect("stop");
        assert_eq!(handle.join().expect("join"), Ok(()));
    }

    #[test]
    fn records_failed_expectations_unmistakably() {
        let dir = TempDir::new("fail");
        let script_path = dir.path().join("fail.jsonl");
        let trace_path = dir.path().join("debug.jsonl");
        std::fs::write(
            &script_path,
            concat!(
                "{\"call\": {\"name\": \"list_agents\"}, \"expect\": \"Agent 99\"}\n",
                "{\"no_note\": \"forbidden\", \"for_ms\": 200}\n",
            ),
        )
        .expect("write");

        let cfg = test_config(&trace_path, "");
        let (down_tx, down_rx) = channel::<Down>();
        let (up_tx, up_rx) = channel::<Up>();
        let cfg_clone = cfg.clone();
        let script_clone = script_path.clone();
        let handle = std::thread::spawn(move || {
            run(&script_clone, &cfg_clone, &down_rx, &|up| {
                let _ = up_tx.send(up);
            })
        });

        assert_eq!(
            up_rx.recv_timeout(Duration::from_secs(2)).ok(),
            Some(Up::Listening)
        );
        let Up::Call { id, .. } = up_rx.recv_timeout(Duration::from_secs(2)).expect("call") else {
            panic!("expected Call");
        };
        down_tx
            .send(Down::Note("a forbidden event".to_owned()))
            .expect("note");
        down_tx
            .send(Down::Result {
                id,
                output: "Agent 1 (main) [selected]".to_owned(),
            })
            .expect("result");

        std::thread::sleep(Duration::from_millis(80));
        down_tx.send(Down::Stop).expect("stop");
        assert_eq!(handle.join().expect("join"), Ok(()));

        let records = read_trace(&trace_path);
        let failed_steps: Vec<&Value> = records
            .iter()
            .filter(|r| {
                r.get("t").and_then(Value::as_str) == Some("script_step")
                    && r.get("pass").and_then(Value::as_bool) == Some(false)
            })
            .collect();
        assert_eq!(failed_steps.len(), 2, "records: {records:?}");
        let done = records
            .iter()
            .find(|r| r.get("t").and_then(Value::as_str) == Some("script_done"))
            .expect("script_done");
        assert_eq!(done.get("ok").and_then(Value::as_bool), Some(false));
        assert_eq!(done.get("failed").and_then(Value::as_u64), Some(2));
    }

    #[test]
    fn reacts_to_stop_promptly_during_sleep_and_wait() {
        let dir = TempDir::new("stop");
        let script_path = dir.path().join("stop.jsonl");
        let trace_path = dir.path().join("debug.jsonl");
        std::fs::write(&script_path, "{\"sleep_ms\": 10000}\n").expect("write");

        let cfg = test_config(&trace_path, "");
        let (down_tx, down_rx) = channel::<Down>();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);
        let cfg_clone = cfg.clone();
        let script_clone = script_path.clone();

        let began = Instant::now();
        let handle = std::thread::spawn(move || {
            run(&script_clone, &cfg_clone, &down_rx, &|up| {
                if let Ok(mut guard) = seen_clone.lock() {
                    guard.push(up);
                }
            })
        });

        std::thread::sleep(Duration::from_millis(50));
        down_tx.send(Down::Stop).expect("stop");
        assert_eq!(handle.join().expect("join"), Ok(()));
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "took too long to stop: {:?}",
            began.elapsed()
        );
    }
}
