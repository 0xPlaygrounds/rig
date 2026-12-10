//! Whether a value fits a JSON schema, and where it does not: the check a
//! tool call's arguments pass before the tool runs
//! ([`arguments_refusal`](crate::tool::feedback::arguments_refusal)).
//!
//! ```
//! use rig_core::tool::validate::{Problem, validate};
//! use serde_json::json;
//!
//! let schema = json!({
//!     "type": "object",
//!     "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
//!     "required": ["path"],
//! });
//! assert_eq!(validate(&schema, &json!({"path": "a.rs", "limit": 3})), Ok(()));
//! let problems = validate(&schema, &json!({"limit": "3"})).unwrap_err();
//! assert_eq!(
//!     problems.iter().map(Problem::to_string).collect::<Vec<_>>(),
//!     ["/limit: expected an integer, got a string", "/path: missing"],
//! );
//! ```
//!
//! It checks a subset of JSON Schema, in plain `serde_json`:
//! - `type` (a name or a list; `integer` is a whole number a 64-bit
//!   integer holds, `30.0` too, as [`decode_args`](crate::tool::decode_args)
//!   decodes it),
//!   `enum` and `const`;
//! - `properties`, `required` and `additionalProperties` (`false` or a
//!   schema);
//! - `items` (a schema, or a list by position as in draft-07),
//!   `prefixItems`, `minItems` and `maxItems`;
//! - `minLength` and `maxLength`, in characters;
//! - `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum`;
//! - `allOf`, `anyOf` and `oneOf` (exactly one);
//! - `$ref` to any local JSON pointer (`#`, `#/$defs/…`, draft-07's
//!   `#/definitions/…`), resolved against the root schema. A remote or
//!   unresolvable `$ref`, or one that loops back without reaching a value,
//!   **accepts** the value there.
//!
//! A `minItems`, `maxItems`, `minLength` or `maxLength` is a count, `2` or
//! `2.0`; one that is not (`2.5`, `-1`) is ignored, as an unknown keyword
//! is: the schema is the tool's to fix, and refusing every call over it
//! would ask the model for arguments it cannot give.
//!
//! A `null` for a declared property the object does not require counts as
//! absent, as serde reads an `Option` field:
//! [`args_schema`](crate::tool::args_schema) declares an `Option` optional,
//! not nullable, and a model may still send `null` for it.
//!
//! Every other keyword is ignored, so it accepts: `pattern`, `format`,
//! `patternProperties` (and so `additionalProperties` beside it, since
//! which keys a pattern allows is not checked), and any keyword not listed.

use std::{cmp::Ordering, fmt};

use serde_json::{Map, Number, Value};

use crate::{
    json_utils::compare_numbers,
    tool::decode::{Whole, whole},
};

/// Where a value does not fit a schema, and how.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    /// A JSON pointer to the value, such as `/edits/0/old_text`; empty for
    /// the whole value.
    pub at: String,
    /// What is wrong there, such as `expected a string, got a number`.
    pub what: String,
}

impl fmt::Display for Problem {
    /// `at: what`, or `what` alone for the whole value.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.at.is_empty() {
            f.write_str(&self.what)
        } else {
            write!(f, "{}: {}", self.at, self.what)
        }
    }
}

/// Checks `value` against `schema`: `Ok` when it fits; otherwise every
/// problem, in document order. The [module docs](self) list what is
/// checked.
pub fn validate(schema: &Value, value: &Value) -> Result<(), Vec<Problem>> {
    validate_target(schema, Target::Value(value))
}

/// Checks an object's `fields` against `schema` without cloning `fields` into
/// a [`serde_json::Value::Object`].
pub(crate) fn validate_object(
    schema: &Value,
    fields: &Map<String, Value>,
) -> Result<(), Vec<Problem>> {
    validate_target(schema, Target::Object(fields))
}

fn validate_target(schema: &Value, target: Target<'_>) -> Result<(), Vec<Problem>> {
    let mut problems = Vec::new();
    Validator { root: schema }.check_into(schema, target, &Path::Root, &Refs::Empty, &mut problems);
    if problems.is_empty() {
        Ok(())
    } else {
        Err(problems)
    }
}

/// Borrowed JSON value or borrowed top-level object map so callers holding a
/// `Map<String, Value>` avoid cloning it into `Value::Object`.
#[derive(Clone, Copy)]
enum Target<'a> {
    Value(&'a Value),
    Object(&'a Map<String, Value>),
}

/// Stack-linked JSON pointer segments, formatted into a `String` only when a
/// [`Problem`] is recorded.
enum Path<'a> {
    Root,
    Key(&'a Path<'a>, &'a str),
    Index(&'a Path<'a>, usize),
}

impl Path<'_> {
    fn write_into(&self, out: &mut String) {
        use fmt::Write as _;
        match self {
            Self::Root => {}
            Self::Key(parent, key) => {
                parent.write_into(out);
                out.push('/');
                if key.bytes().any(|b| b == b'~' || b == b'/') {
                    for ch in key.chars() {
                        match ch {
                            '~' => out.push_str("~0"),
                            '/' => out.push_str("~1"),
                            other => out.push(other),
                        }
                    }
                } else {
                    out.push_str(key);
                }
            }
            Self::Index(parent, index) => {
                parent.write_into(out);
                let _ = write!(out, "/{index}");
            }
        }
    }

    fn to_pointer(&self) -> String {
        if matches!(self, Self::Root) {
            return String::new();
        }
        let mut out = String::new();
        self.write_into(&mut out);
        out
    }
}

/// Stack-linked list of `$ref` pointers already followed at the current value.
enum Refs<'a, 's> {
    Empty,
    Cons(&'s str, &'a Refs<'a, 's>),
}

impl Refs<'_, '_> {
    fn contains(&self, target: &str) -> bool {
        let mut cur = self;
        while let Self::Cons(head, tail) = cur {
            if *head == target {
                return true;
            }
            cur = tail;
        }
        false
    }
}

/// Checks values against subschemas of `root`, which `$ref`s resolve in.
struct Validator<'s> {
    root: &'s Value,
}

impl<'s> Validator<'s> {
    /// Zero-allocation check whether `value` satisfies `schema`.
    fn fits(&self, schema: &'s Value, value: Target<'_>, refs: &Refs<'_, 's>) -> bool {
        let schema = match schema {
            Value::Object(schema) => schema,
            Value::Bool(false) => return false,
            _ => return true,
        };
        if let Some(Value::String(reference)) = schema.get("$ref")
            && !refs.contains(reference.as_str())
            && let Some(target) = self.resolve(reference)
        {
            let next_refs = Refs::Cons(reference.as_str(), refs);
            if !self.fits(target, value, &next_refs) {
                return false;
            }
        }
        if let Some(types) = schema.get("type") {
            if !fits_type(types, value) {
                return false;
            }
            if schema.len() == 1 {
                return true;
            }
        }
        if let Some(Value::Array(allowed)) = schema.get("enum")
            && !allowed.iter().any(|it| same(it, value))
        {
            return false;
        }
        if let Some(constant) = schema.get("const")
            && !same(constant, value)
        {
            return false;
        }
        match value {
            Target::Object(fields) | Target::Value(Value::Object(fields)) => {
                if !self.fits_object(schema, fields) {
                    return false;
                }
            }
            Target::Value(Value::Array(items)) => {
                if !self.fits_array(schema, items) {
                    return false;
                }
            }
            Target::Value(Value::String(text)) => {
                if !count_fits(schema, "minLength", "maxLength", || text.chars().count()) {
                    return false;
                }
            }
            Target::Value(Value::Number(number)) => {
                if !bounds_fit(schema, number) {
                    return false;
                }
            }
            Target::Value(Value::Null | Value::Bool(_)) => {}
        }
        if let Some(Value::Array(all)) = schema.get("allOf")
            && !all.iter().all(|alt| self.fits(alt, value, refs))
        {
            return false;
        }
        if let Some(Value::Array(alternatives)) = schema.get("anyOf")
            && !alternatives.iter().any(|alt| self.fits(alt, value, refs))
        {
            return false;
        }
        if let Some(Value::Array(alternatives)) = schema.get("oneOf") {
            let mut matched = 0usize;
            for alt in alternatives {
                if self.fits(alt, value, refs) {
                    matched += 1;
                    if matched > 1 {
                        return false;
                    }
                }
            }
            if matched != 1 {
                return false;
            }
        }
        true
    }

    fn fits_object(&self, schema: &'s Map<String, Value>, fields: &Map<String, Value>) -> bool {
        let properties = schema.get("properties").and_then(Value::as_object);
        let additional = schema
            .get("additionalProperties")
            .filter(|_| !schema.contains_key("patternProperties"));
        let required = schema.get("required").and_then(Value::as_array);
        for (key, field) in fields {
            match (
                properties.and_then(|declared| declared.get(key)),
                additional,
            ) {
                (Some(_), _) if field.is_null() && !is_required(required, key) => {}
                (Some(property), _) => {
                    if !self.fits(property, Target::Value(field), &Refs::Empty) {
                        return false;
                    }
                }
                (None, Some(Value::Bool(false))) => return false,
                (None, Some(additional)) => {
                    if !self.fits(additional, Target::Value(field), &Refs::Empty) {
                        return false;
                    }
                }
                (None, None) => {}
            }
        }
        if let Some(required) = required {
            for name in required.iter().filter_map(Value::as_str) {
                if !fields.contains_key(name) {
                    return false;
                }
            }
        }
        true
    }

    fn fits_array(&self, schema: &'s Map<String, Value>, items: &[Value]) -> bool {
        if !count_fits(schema, "minItems", "maxItems", || items.len()) {
            return false;
        }
        let (prefix, rest) = match (schema.get("prefixItems"), schema.get("items")) {
            (Some(Value::Array(prefix)), rest) => (prefix.as_slice(), rest),
            (_, Some(Value::Array(prefix))) => (prefix.as_slice(), None),
            (_, rest) => (&[][..], rest),
        };
        for (index, item) in items.iter().enumerate() {
            let subschema = prefix
                .get(index)
                .or_else(|| rest.filter(|_| index >= prefix.len()));
            if let Some(subschema) = subschema
                && !self.fits(subschema, Target::Value(item), &Refs::Empty)
            {
                return false;
            }
        }
        true
    }

    /// Appends every problem of `value`, at `path`, against `schema` into
    /// `problems`. `refs` are the references already followed at this value,
    /// so a loop of them ends.
    fn check_into(
        &self,
        schema: &'s Value,
        value: Target<'_>,
        path: &Path<'_>,
        refs: &Refs<'_, 's>,
        problems: &mut Vec<Problem>,
    ) {
        let schema = match schema {
            Value::Object(schema) => schema,
            Value::Bool(false) => {
                problems.push(problem_at(path, "no value is allowed here"));
                return;
            }
            _ => return,
        };
        if let Some(Value::String(reference)) = schema.get("$ref")
            && !refs.contains(reference.as_str())
            && let Some(target) = self.resolve(reference)
        {
            let next_refs = Refs::Cons(reference.as_str(), refs);
            self.check_into(target, value, path, &next_refs, problems);
        }
        if let Some(types) = schema.get("type") {
            if !fits_type(types, value) {
                problems.push(problem_at(
                    path,
                    format!(
                        "expected {}, got {}",
                        expected(types),
                        got(names_integer(types), value)
                    ),
                ));
                return;
            }
            if schema.len() == 1 {
                return;
            }
        }
        if let Some(Value::Array(allowed)) = schema.get("enum")
            && !allowed.iter().any(|it| same(it, value))
        {
            let allowed: Vec<String> = allowed.iter().map(Value::to_string).collect();
            let what = format!(
                "expected one of {}, got {}",
                allowed.join(", "),
                shown(value)
            );
            problems.push(problem_at(path, what));
        }
        if let Some(constant) = schema.get("const")
            && !same(constant, value)
        {
            problems.push(problem_at(
                path,
                format!("expected {constant}, got {}", shown(value)),
            ));
        }
        match value {
            Target::Object(fields) | Target::Value(Value::Object(fields)) => {
                self.object_into(schema, fields, path, problems);
            }
            Target::Value(Value::Array(items)) => {
                self.array_into(schema, items, path, problems);
            }
            Target::Value(Value::String(text)) => {
                if schema.contains_key("minLength") || schema.contains_key("maxLength") {
                    let length = text.chars().count();
                    count_into(
                        schema,
                        "minLength",
                        "maxLength",
                        "character",
                        length,
                        path,
                        problems,
                    );
                }
            }
            Target::Value(Value::Number(number)) => {
                bounds_into(schema, number, path, problems);
            }
            Target::Value(Value::Null | Value::Bool(_)) => {}
        }
        if let Some(Value::Array(all)) = schema.get("allOf") {
            for alternative in all {
                self.check_into(alternative, value, path, refs, problems);
            }
        }
        for (keyword, exactly_one) in [("anyOf", false), ("oneOf", true)] {
            let Some(Value::Array(alternatives)) = schema.get(keyword) else {
                continue;
            };
            if !exactly_one {
                if alternatives.iter().any(|alt| self.fits(alt, value, refs)) {
                    continue;
                }
            } else {
                let fitting = alternatives
                    .iter()
                    .filter(|alt| self.fits(alt, value, refs))
                    .count();
                if fitting == 1 {
                    continue;
                }
                if fitting > 1 {
                    problems.push(problem_at(
                        path,
                        format!("fits {fitting} of its `oneOf` alternatives, not exactly one"),
                    ));
                    continue;
                }
            }
            let results: Vec<Vec<Problem>> = alternatives
                .iter()
                .map(|alt| {
                    let mut sub = Vec::new();
                    self.check_into(alt, value, path, refs, &mut sub);
                    sub
                })
                .collect();
            let at = path.to_pointer();
            problems.extend(closest(alternatives, results, value, &at, keyword));
        }
    }

    /// Appends the problems of an object's fields: each against its property's
    /// schema or `additionalProperties`, then each required one missing. A
    /// `null` for a declared property it does not require counts as absent,
    /// as serde reads an `Option`.
    fn object_into(
        &self,
        schema: &'s Map<String, Value>,
        fields: &Map<String, Value>,
        path: &Path<'_>,
        problems: &mut Vec<Problem>,
    ) {
        let properties = schema.get("properties").and_then(Value::as_object);
        let additional = schema
            .get("additionalProperties")
            .filter(|_| !schema.contains_key("patternProperties"));
        let required = schema.get("required").and_then(Value::as_array);
        for (key, field) in fields {
            let child_path = Path::Key(path, key.as_str());
            match (
                properties.and_then(|declared| declared.get(key)),
                additional,
            ) {
                (Some(_), _) if field.is_null() && !is_required(required, key) => {}
                (Some(property), _) => {
                    self.check_into(
                        property,
                        Target::Value(field),
                        &child_path,
                        &Refs::Empty,
                        problems,
                    );
                }
                (None, Some(Value::Bool(false))) => {
                    let allowed: Vec<String> = properties
                        .into_iter()
                        .flat_map(Map::keys)
                        .map(|name| format!("`{name}`"))
                        .collect();
                    let what = if allowed.is_empty() {
                        "not allowed: no keys are".to_owned()
                    } else {
                        format!("not allowed; the keys are {}", allowed.join(", "))
                    };
                    problems.push(problem_at(&child_path, what));
                }
                (None, Some(additional)) => {
                    self.check_into(
                        additional,
                        Target::Value(field),
                        &child_path,
                        &Refs::Empty,
                        problems,
                    );
                }
                (None, None) => {}
            }
        }
        if let Some(required) = required {
            for name in required.iter().filter_map(Value::as_str) {
                if !fields.contains_key(name) {
                    let missing_path = Path::Key(path, name);
                    problems.push(problem_at(&missing_path, "missing"));
                }
            }
        }
    }

    /// Appends the problems of an array's items, by position (`prefixItems`, or a
    /// draft-07 `items` list) and then each against `items`, and of its
    /// length.
    fn array_into(
        &self,
        schema: &'s Map<String, Value>,
        items: &[Value],
        path: &Path<'_>,
        problems: &mut Vec<Problem>,
    ) {
        if schema.contains_key("minItems") || schema.contains_key("maxItems") {
            count_into(
                schema,
                "minItems",
                "maxItems",
                "item",
                items.len(),
                path,
                problems,
            );
        }
        let (prefix, rest) = match (schema.get("prefixItems"), schema.get("items")) {
            (Some(Value::Array(prefix)), rest) => (prefix.as_slice(), rest),
            (_, Some(Value::Array(prefix))) => (prefix.as_slice(), None),
            (_, rest) => (&[][..], rest),
        };
        for (index, item) in items.iter().enumerate() {
            let subschema = prefix
                .get(index)
                .or_else(|| rest.filter(|_| index >= prefix.len()));
            if let Some(subschema) = subschema {
                let child_path = Path::Index(path, index);
                self.check_into(
                    subschema,
                    Target::Value(item),
                    &child_path,
                    &Refs::Empty,
                    problems,
                );
            }
        }
    }

    /// The subschema a local `$ref` (`#` or `#/a/b`) points to.
    fn resolve(&self, reference: &str) -> Option<&'s Value> {
        let pointer = reference.strip_prefix('#')?;
        if pointer.is_empty() {
            return Some(self.root);
        }
        let rest = pointer.strip_prefix('/')?;
        let mut cur = self.root;
        for token in rest.split('/') {
            match cur {
                Value::Object(map) => {
                    cur = if token.bytes().any(|b| b == b'~') {
                        let unescaped = token.replace("~1", "/").replace("~0", "~");
                        map.get(&unescaped)?
                    } else {
                        map.get(token)?
                    };
                }
                Value::Array(list) => {
                    // RFC 6901 rejects leading zeroes on multi-digit array indices.
                    if token.len() > 1 && token.starts_with('0') {
                        return None;
                    }
                    let idx = token.parse::<usize>().ok()?;
                    cur = list.get(idx)?;
                }
                _ => return None,
            }
        }
        Some(cur)
    }
}

fn is_required(required: Option<&Vec<Value>>, key: &str) -> bool {
    required.is_some_and(|arr| arr.iter().any(|item| item.as_str() == Some(key)))
}

/// When no alternative of `anyOf`/`oneOf` fits: the types they expect, if
/// none is of `value`'s type; else the problems of the alternative that
/// failed only inside the value and had the fewest; else that none fits.
fn closest(
    alternatives: &[Value],
    results: Vec<Vec<Problem>>,
    value: Target<'_>,
    at: &str,
    keyword: &str,
) -> Vec<Problem> {
    let types: Option<Vec<&Value>> = alternatives
        .iter()
        .map(|alternative| {
            alternative
                .get("type")
                .filter(|types| !fits_type(types, value))
        })
        .collect();
    if let Some(types) = types.filter(|types| !types.is_empty()) {
        let integer = types.iter().any(|types| names_integer(types));
        let names: Vec<String> = types.into_iter().map(expected).collect();
        return vec![problem(
            at,
            format!(
                "expected {}, got {}",
                names.join(" or "),
                got(integer, value)
            ),
        )];
    }
    results
        .into_iter()
        .filter(|problems| problems.iter().all(|it| it.at.len() > at.len()))
        .min_by_key(Vec::len)
        .unwrap_or_else(|| {
            vec![problem(
                at,
                format!("fits none of its `{keyword}` alternatives"),
            )]
        })
}

fn count_limit(schema: &Map<String, Value>, key: &str) -> Option<u64> {
    match schema.get(key).and_then(Value::as_number).and_then(whole) {
        Some(Whole::Unsigned(limit)) => Some(limit),
        _ => None,
    }
}

fn count_fits(
    schema: &Map<String, Value>,
    min: &str,
    max: &str,
    length: impl FnOnce() -> usize,
) -> bool {
    let min_limit = count_limit(schema, min);
    let max_limit = count_limit(schema, max);
    if min_limit.is_none() && max_limit.is_none() {
        return true;
    }
    let length = u64::try_from(length()).unwrap_or(u64::MAX);
    min_limit.is_none_or(|min| length >= min) && max_limit.is_none_or(|max| length <= max)
}

/// Appends the problems of a length, in `unit`s, against `schema`'s `min` and
/// `max` keywords. A limit is a count: `2` or `2.0`; any other value
/// (`2.5`, `-1`, `"2"`) is no limit.
fn count_into(
    schema: &Map<String, Value>,
    min: &str,
    max: &str,
    unit: &str,
    length: usize,
    path: &Path<'_>,
    problems: &mut Vec<Problem>,
) {
    let plural = |n: u64| {
        if n == 1 {
            format!("{n} {unit}")
        } else {
            format!("{n} {unit}s")
        }
    };
    let length = u64::try_from(length).unwrap_or(u64::MAX);
    if let Some(min) = count_limit(schema, min).filter(|min| length < *min) {
        problems.push(problem_at(
            path,
            format!("expected at least {}, got {length}", plural(min)),
        ));
    }
    if let Some(max) = count_limit(schema, max).filter(|max| length > *max) {
        problems.push(problem_at(
            path,
            format!("expected at most {}, got {length}", plural(max)),
        ));
    }
}

const NUMBER_BOUNDS: [(&str, &str, fn(Ordering) -> bool); 4] = [
    ("minimum", "at least", Ordering::is_ge),
    ("maximum", "at most", Ordering::is_le),
    ("exclusiveMinimum", "more than", Ordering::is_gt),
    ("exclusiveMaximum", "less than", Ordering::is_lt),
];

fn bounds_fit(schema: &Map<String, Value>, number: &Number) -> bool {
    NUMBER_BOUNDS.iter().all(|&(key, _, fits)| {
        let Some(bound) = schema.get(key).and_then(Value::as_number) else {
            return true;
        };
        compare_numbers(number, bound).is_none_or(fits)
    })
}

/// Appends the problems of a number against `schema`'s bounds.
fn bounds_into(
    schema: &Map<String, Value>,
    number: &Number,
    path: &Path<'_>,
    problems: &mut Vec<Problem>,
) {
    for &(key, words, fits) in &NUMBER_BOUNDS {
        let Some(bound) = schema.get(key).and_then(Value::as_number) else {
            continue;
        };
        if !compare_numbers(number, bound).is_none_or(fits) {
            problems.push(problem_at(
                path,
                format!("expected {words} {bound}, got {number}"),
            ));
        }
    }
}

/// Whether `value` is of the type `types` names, or one of those it lists.
/// An unknown type name accepts.
fn fits_type(types: &Value, value: Target<'_>) -> bool {
    let is = |name: &str| match (name, value) {
        ("string", Target::Value(v)) => v.is_string(),
        ("integer", Target::Value(v)) => {
            v.as_number().is_some_and(|number| whole(number).is_some())
        }
        ("number", Target::Value(v)) => v.is_number(),
        ("boolean", Target::Value(v)) => v.is_boolean(),
        ("array", Target::Value(v)) => v.is_array(),
        ("object", Target::Object(_)) => true,
        ("object", Target::Value(v)) => v.is_object(),
        ("null", Target::Value(v)) => v.is_null(),
        ("string" | "integer" | "number" | "boolean" | "array" | "null", Target::Object(_)) => {
            false
        }
        _ => true,
    };
    match types {
        Value::String(name) => is(name),
        Value::Array(names) => names.iter().filter_map(Value::as_str).any(is),
        _ => true,
    }
}

/// The type `types` names, or those it lists, as words: `a string or null`.
fn expected(types: &Value) -> String {
    let word = |name: &str| match name {
        "string" | "number" | "boolean" => format!("a {name}"),
        "integer" | "array" | "object" => format!("an {name}"),
        _ => name.to_owned(),
    };
    match types {
        Value::String(name) => word(name),
        Value::Array(names) => {
            let words: Vec<String> = names.iter().filter_map(Value::as_str).map(word).collect();
            words.join(" or ")
        }
        other => other.to_string(),
    }
}

/// Whether `types` (a name or a list of them) names `integer`.
fn names_integer(types: &Value) -> bool {
    match types {
        Value::String(name) => name == "integer",
        Value::Array(names) => names.iter().any(|name| name == "integer"),
        _ => false,
    }
}

/// [`kind`] for a value where an `integer` was or was not expected: a
/// whole number out of its range says so only where one was.
fn got(integer: bool, value: Target<'_>) -> &'static str {
    match value {
        Target::Value(Value::Number(number))
            if integer
                && whole(number).is_none()
                && number.as_f64().is_some_and(|n| n.fract() == 0.0) =>
        {
            "a number out of an integer's range"
        }
        value => kind(value),
    }
}

/// `value`'s type as words, for a problem's "got".
fn kind(value: Target<'_>) -> &'static str {
    match value {
        Target::Object(_) => "an object",
        Target::Value(Value::Null) => "null",
        Target::Value(Value::Bool(_)) => "a boolean",
        Target::Value(Value::Number(number))
            if number.as_f64().is_some_and(|n| n.fract() == 0.0) =>
        {
            "a number"
        }
        Target::Value(Value::Number(_)) => "a number with a fraction",
        Target::Value(Value::String(_)) => "a string",
        Target::Value(Value::Array(_)) => "an array",
        Target::Value(Value::Object(_)) => "an object",
    }
}

/// `value` itself when it is short to quote, else its type.
fn shown(value: Target<'_>) -> String {
    match value {
        Target::Object(_) | Target::Value(Value::Array(_) | Value::Object(_)) => {
            kind(value).to_owned()
        }
        Target::Value(Value::String(text)) if text.chars().count() > 40 => kind(value).to_owned(),
        Target::Value(scalar) => scalar.to_string(),
    }
}

/// Equality as JSON Schema means it, where `1` and `1.0` are the same
/// number.
fn same(a: &Value, b: Target<'_>) -> bool {
    match (a, b) {
        (Value::Object(a), Target::Object(b))
        | (Value::Object(a), Target::Value(Value::Object(b))) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| same(a, Target::Value(b))))
        }
        (_, Target::Object(_)) => false,
        (Value::Number(a), Target::Value(Value::Number(b))) => {
            a == b || compare_numbers(a, b) == Some(Ordering::Equal)
        }
        (Value::Array(a), Target::Value(Value::Array(b))) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, Target::Value(b)))
        }
        (a, Target::Value(b)) => a == b,
    }
}

fn problem_at(path: &Path<'_>, what: impl Into<String>) -> Problem {
    Problem {
        at: path.to_pointer(),
        what: what.into(),
    }
}

fn problem(at: &str, what: impl Into<String>) -> Problem {
    Problem {
        at: at.to_owned(),
        what: what.into(),
    }
}

#[cfg(test)]
mod tests;
