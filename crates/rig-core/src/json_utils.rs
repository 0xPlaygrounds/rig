use serde::de::Deserializer;
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::sync::LazyLock;

use crate::tool::decode::{Whole, whole};

/// The numeric order of two JSON numbers, exact: integers compare as
/// integers and an integer against a float rounds neither, so `5` equals
/// `5.0` but `2^53 + 1` does not equal `2^53` as a float. With serde_json's
/// `arbitrary_precision`, numbers compare by their literal's decimal value.
pub(crate) fn compare_numbers(a: &serde_json::Number, b: &serde_json::Number) -> Option<Ordering> {
    if holds_literals() {
        return Some(compare_literals(&a.to_string(), &b.to_string()));
    }
    let integer = |n: &serde_json::Number| {
        n.as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from))
    };
    match (integer(a), integer(b)) {
        (Some(a), Some(b)) => Some(a.cmp(&b)),
        (Some(a), None) => compare_integer_float(a, b.as_f64()?),
        (None, Some(b)) => compare_integer_float(b, a.as_f64()?).map(Ordering::reverse),
        (None, None) => a.as_f64()?.partial_cmp(&b.as_f64()?),
    }
}

/// Whether a [`serde_json::Number`] keeps the literal it was read from, as
/// it does with `arbitrary_precision`, which a dependent crate can turn on.
fn holds_literals() -> bool {
    static HOLDS: LazyLock<bool> = LazyLock::new(|| {
        serde_json::from_str::<serde_json::Number>("1.50").is_ok_and(|n| n.to_string() == "1.50")
    });
    *HOLDS
}

/// A JSON number literal as `sign * 0.digits * 10^(exponent + shift)`.
/// `digits` has no leading or trailing zero, so one value has one form. The
/// exponent stays text, since a literal's can be any length.
struct Literal<'a> {
    sign: i8,
    exponent_sign: i128,
    exponent: &'a str,
    shift: i128,
    digits: String,
}

impl<'a> Literal<'a> {
    fn new(text: &'a str) -> Self {
        let (sign, text) = text.strip_prefix('-').map_or((1, text), |text| (-1, text));
        let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, ""));
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let digits = format!("{whole}{fraction}");
        let digits = digits.trim_start_matches('0');
        let (exponent_sign, exponent) = match exponent.strip_prefix('-') {
            Some(exponent) => (-1, exponent),
            None => (1, exponent.trim_start_matches('+')),
        };
        let zero = digits.is_empty();
        Self {
            sign: if zero { 0 } else { sign },
            exponent_sign,
            exponent: if zero { "" } else { exponent },
            shift: if zero {
                0
            } else {
                digits.len() as i128 - fraction.len() as i128
            },
            digits: digits.trim_end_matches('0').to_owned(),
        }
    }

    /// This exponent's signed decimal digits, left-padded to `width`.
    fn exponent_digits(&self, width: usize) -> impl Iterator<Item = i128> {
        let padding = std::iter::repeat_n(0, width.saturating_sub(self.exponent.len()));
        let digits = self.exponent.chars().filter_map(|digit| digit.to_digit(10));
        padding
            .chain(digits)
            .map(|digit| i128::from(digit) * self.exponent_sign)
    }

    /// This exponent minus `other`'s, held at a size no `shift` can reach
    /// once past it: each further digit only moves it further away.
    fn exponent_gap(&self, other: &Self) -> i128 {
        const FAR: i128 = 1_000_000_000_000_000_000_000_000_000_000_000_000;
        let width = self.exponent.len().max(other.exponent.len());
        let digits = self
            .exponent_digits(width)
            .zip(other.exponent_digits(width));
        digits.fold(0, |gap, (a, b)| (gap * 10 + a - b).clamp(-FAR, FAR))
    }
}

/// Two JSON number literals in the order of their exact decimal values.
pub(crate) fn compare_literals(a: &str, b: &str) -> Ordering {
    let (a, b) = (Literal::new(a), Literal::new(b));
    a.sign.cmp(&b.sign).then_with(|| {
        let power = a.exponent_gap(&b) + a.shift - b.shift;
        let magnitude = power.cmp(&0).then_with(|| a.digits.cmp(&b.digits));
        if a.sign < 0 {
            magnitude.reverse()
        } else {
            magnitude
        }
    })
}

/// `integer` against `float` without rounding. Inside `i128`'s range a
/// float's whole part converts exactly. The bound is a literal because
/// `i128::MAX as f64` rounds up to it.
fn compare_integer_float(integer: i128, float: f64) -> Option<Ordering> {
    const LIMIT: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
    if float < -LIMIT {
        return Some(Ordering::Greater);
    }
    if float >= LIMIT {
        return Some(Ordering::Less);
    }
    match integer.cmp(&(float.trunc() as i128)) {
        Ordering::Equal => 0.0_f64.partial_cmp(&float.fract()),
        unequal => Some(unequal),
    }
}

/// `value` with lexicographically sorted object keys at every depth,
/// independent of serde_json's `preserve_order` feature. Array order is retained.
pub fn canonical(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<_> = map.into_iter().collect();
            entries.sort_by(|(left, _), (right, _)| left.cmp(right));
            let entries = entries
                .into_iter()
                .map(|(key, value)| (key, canonical(value)));
            serde_json::Value::Object(entries.collect())
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(canonical).collect())
        }
        other => other,
    }
}

/// Borrows a [`serde_json::Value`] and serializes object keys in
/// lexicographic order without cloning or rebuilding the value tree.
struct CanonicalRef<'a>(&'a serde_json::Value);

impl Serialize for CanonicalRef<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            serde_json::Value::Object(map) => {
                const INLINE: usize = 16;
                let len = map.len();
                if len <= 1 {
                    let mut out = serializer.serialize_map(Some(len))?;
                    for (key, value) in map {
                        out.serialize_entry(key, &Self(value))?;
                    }
                    return out.end();
                }
                if len <= INLINE {
                    let mut entries = [("", &serde_json::Value::Null); INLINE];
                    for (slot, (key, value)) in entries.iter_mut().zip(map.iter()) {
                        *slot = (key.as_str(), value);
                    }
                    let used = entries.get_mut(..len).unwrap_or(&mut []);
                    used.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
                    let mut out = serializer.serialize_map(Some(len))?;
                    for (key, value) in used.iter() {
                        out.serialize_entry(key, &Self(value))?;
                    }
                    return out.end();
                }
                let mut entries: Vec<(&str, &serde_json::Value)> = map
                    .iter()
                    .map(|(key, value)| (key.as_str(), value))
                    .collect();
                entries.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
                let mut out = serializer.serialize_map(Some(len))?;
                for (key, value) in entries {
                    out.serialize_entry(key, &Self(value))?;
                }
                out.end()
            }
            serde_json::Value::Array(items) => serializer.collect_seq(items.iter().map(Self)),
            other => other.serialize(serializer),
        }
    }
}

/// Renders [`canonical`] JSON compactly.
pub fn to_canonical_string(value: &serde_json::Value) -> String {
    serde_json::to_string(&CanonicalRef(value)).unwrap_or_default()
}

/// Removes `key` from `map`, returning its value or `None` if absent.
/// Remaining entries keep their relative iteration order with or without
/// serde_json's `preserve_order` feature.
pub fn remove_preserving_order(
    map: &mut serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> Option<serde_json::Value> {
    let mut removed = None;
    map.retain(|candidate, value| {
        if candidate == key {
            removed = Some(value.take());
            false
        } else {
            true
        }
    });
    removed
}

/// `b`'s top-level keys over `a`'s when both are objects, each replacing the
/// whole value it covers; otherwise `a`. [`deep_merge`] merges nested objects.
pub fn merge(a: serde_json::Value, b: serde_json::Value) -> serde_json::Value {
    match (a, b) {
        (serde_json::Value::Object(mut a_map), serde_json::Value::Object(b_map)) => {
            b_map.into_iter().for_each(|(key, value)| {
                a_map.insert(key, value);
            });
            serde_json::Value::Object(a_map)
        }
        (a, _) => a,
    }
}

/// Merges `upper` into `body` in place: objects key by key, recursively; any
/// other value, `null` and arrays included, replaces.
pub fn deep_merge(
    body: &mut serde_json::Map<String, serde_json::Value>,
    upper: serde_json::Map<String, serde_json::Value>,
) {
    for (key, value) in upper {
        match (body.get_mut(&key), value) {
            (Some(serde_json::Value::Object(lower)), serde_json::Value::Object(upper)) => {
                deep_merge(lower, upper)
            }
            (_, value) => {
                body.insert(key, value);
            }
        }
    }
}

/// The byte length of `value`'s JSON text, counted as it is written without
/// building the string; 0 when `value` does not serialize.
pub fn json_len(value: &impl serde::Serialize) -> usize {
    struct Len(usize);
    impl std::io::Write for Len {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut len = Len(0);
    serde_json::to_writer(&mut len, value).map_or(0, |()| len.0)
}

/// The field names `T`'s derived `Deserialize` reads, as the input spells
/// them. Empty for a type that does not deserialize as a plain struct, such
/// as an enum or a struct with a flattened field.
pub fn struct_fields<T: serde::de::DeserializeOwned>() -> &'static [&'static str] {
    let mut fields: &'static [&'static str] = &[];
    // The deserializer only records the field list and then fails, so the
    // error is expected.
    let _ = T::deserialize(FieldNames(&mut fields));
    fields
}

/// A deserializer that records the field names a struct asks for.
struct FieldNames<'a>(&'a mut &'static [&'static str]);

impl<'de> Deserializer<'de> for FieldNames<'_> {
    type Error = serde::de::value::Error;

    fn deserialize_any<V: serde::de::Visitor<'de>>(self, _: V) -> Result<V::Value, Self::Error> {
        Err(serde::de::Error::custom(
            "only a struct's field names are read",
        ))
    }

    fn deserialize_struct<V: serde::de::Visitor<'de>>(
        self,
        _: &'static str,
        fields: &'static [&'static str],
        _: V,
    ) -> Result<V::Value, Self::Error> {
        *self.0 = fields;
        Err(serde::de::Error::custom(
            "only a struct's field names are read",
        ))
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map enum identifier ignored_any
    }
}

/// Applies a request builder's `additional_params` call: `None` clears, and a
/// value merges over the parameters earlier calls set. Merging combines JSON
/// objects key by key; earlier parameters that are not an object are kept.
pub(crate) fn merge_params(
    existing: Option<serde_json::Value>,
    params: Option<serde_json::Value>,
) -> Option<serde_json::Value> {
    Some(match (existing, params?) {
        (Some(existing), params) => merge(existing, params),
        (None, params) => params,
    })
}

/// Normalize a provider-wire field that may contain encoded JSON in a string.
///
/// This deliberately unwraps [`serde_json::Value::String`] and is only for
/// provider decoding, before a value enters Rig's canonical message model.
pub fn value_to_json_string(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Borrow a provider-wire field as JSON text when it is already a string, or
/// serialize non-string values on demand.
pub(crate) fn value_to_json_cow(value: &serde_json::Value) -> std::borrow::Cow<'_, str> {
    match value {
        serde_json::Value::String(s) => std::borrow::Cow::Borrowed(s.as_str()),
        other => std::borrow::Cow::Owned(other.to_string()),
    }
}

/// Incremental tracker for whether a streamed argument buffer can be a complete
/// JSON object ([`is_whole_object`]).
///
/// Scans each incoming fragment in O(fragment.len()) time so callers skip
/// full `serde_json` parses while an object is still open, including when code
/// inside a JSON string ends with `}`.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ObjectCompleteness {
    seen_non_ws: bool,
    started_object: bool,
    depth: usize,
    in_string: bool,
    escaped: bool,
    trailing_or_invalid: bool,
}

impl ObjectCompleteness {
    /// Feed the next streamed fragment into the tracker.
    pub(crate) fn push(&mut self, fragment: &str) {
        if self.trailing_or_invalid || fragment.is_empty() {
            return;
        }
        let mut bytes = fragment.as_bytes();
        if !self.seen_non_ws {
            let trimmed = fragment.trim_start();
            if trimmed.is_empty() {
                return;
            }
            bytes = trimmed.as_bytes();
            self.seen_non_ws = true;
            if bytes.first() == Some(&b'{') {
                self.started_object = true;
                self.depth = 1;
                bytes = bytes.get(1..).unwrap_or_default();
            } else {
                self.trailing_or_invalid = true;
                return;
            }
        }
        for &b in bytes {
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if b == b'\\' {
                    self.escaped = true;
                } else if b == b'"' {
                    self.in_string = false;
                }
                continue;
            }
            if self.depth == 0 {
                if !b.is_ascii_whitespace() {
                    self.trailing_or_invalid = true;
                    return;
                }
                continue;
            }
            match b {
                b'"' => self.in_string = true,
                b'{' => self.depth += 1,
                b'}' => self.depth -= 1,
                _ => {}
            }
        }
    }

    /// Recompute state from a replaced buffer.
    pub(crate) fn reset(&mut self, text: &str) {
        *self = Self::default();
        self.push(text);
    }

    /// Returns `false` when [`is_whole_object`] is guaranteed to be `false`.
    pub(crate) const fn is_candidate(&self) -> bool {
        !self.trailing_or_invalid
            && (!self.seen_non_ws || (self.started_object && !self.in_string && self.depth == 0))
    }
}

/// Parse tool arguments from a streamed string payload.
/// Some providers emit an empty string for parameterless tool calls; normalize that to `{}`.
pub fn parse_tool_arguments(arguments: &str) -> serde_json::Result<serde_json::Value> {
    if arguments.trim().is_empty() {
        return Ok(serde_json::Value::Object(serde_json::Map::new()));
    }

    serde_json::from_str(arguments)
}

/// Whether `arguments` are a whole JSON object ([`parse_tool_arguments`]).
/// Only a text that ends in `}` (or says nothing) can be one, so no other
/// is parsed.
pub fn is_whole_object(arguments: &str) -> bool {
    let end = arguments.trim_end();
    (end.is_empty() || end.ends_with('}'))
        && matches!(
            parse_tool_arguments(arguments),
            Ok(serde_json::Value::Object(_))
        )
}

/// Compact snapshot of open JSON containers (`{` = 0 bit, `[` = 1 bit) up to
/// 128 levels deep without heap allocation; deeper inputs spill to a `Vec`.
#[derive(Clone)]
enum StackSnap {
    Inline { bits: u128, len: u8 },
    Deep { bits: u128, overflow: Vec<u8> },
}

struct OpenContainers {
    bits: u128,
    len: u8,
    overflow: Vec<u8>,
}

impl OpenContainers {
    fn new() -> Self {
        Self {
            bits: 0,
            len: 0,
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, container: u8) {
        if self.overflow.is_empty() && self.len < 128 {
            if container == b'[' {
                self.bits |= 1_u128 << self.len;
            } else {
                self.bits &= !(1_u128 << self.len);
            }
            self.len += 1;
        } else {
            self.overflow.push(container);
        }
    }

    fn pop(&mut self) {
        if !self.overflow.is_empty() {
            self.overflow.pop();
        } else if self.len > 0 {
            self.len -= 1;
            self.bits &= !(1_u128 << self.len);
        }
    }

    fn snapshot(&self) -> StackSnap {
        if self.overflow.is_empty() {
            StackSnap::Inline {
                bits: self.bits,
                len: self.len,
            }
        } else {
            StackSnap::Deep {
                bits: self.bits,
                overflow: self.overflow.clone(),
            }
        }
    }
}

impl StackSnap {
    fn close_into(&self, candidate: &mut String) {
        let (bits, inline_len) = match self {
            Self::Inline { bits, len } => (*bits, *len),
            Self::Deep { bits, overflow } => {
                for &container in overflow.iter().rev() {
                    candidate.push(if container == b'{' { '}' } else { ']' });
                }
                (*bits, 128)
            }
        };
        for depth in (0..inline_len).rev() {
            let is_array = ((bits >> depth) & 1) != 0;
            candidate.push(if is_array { ']' } else { '}' });
        }
    }

    fn depth(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Deep { overflow, .. } => 128 + overflow.len(),
        }
    }
}

/// The longest object a cut-off JSON text `text` still states: open strings,
/// arrays and objects are closed and a dangling key or separator dropped, as
/// pi's streaming JSON parse does. `None` when no prefix states an object.
pub fn parse_partial_object(text: &str) -> Option<serde_json::Map<String, serde_json::Value>> {
    // Bounds the work on a large cut-off input: the last valid cut is
    // almost always near its end.
    const MAX_ATTEMPTS: usize = 256;
    let mut stack = OpenContainers::new();
    let mut in_string = false;
    let mut escaped = false;
    // Keep only the trailing `MAX_ATTEMPTS` cut points that `.rev().take(MAX_ATTEMPTS)` visits.
    let mut cuts: VecDeque<(usize, StackSnap, bool)> = VecDeque::with_capacity(MAX_ATTEMPTS);
    let mut record = |at: usize, stack: &OpenContainers, quote: bool| {
        if cuts.len() == MAX_ATTEMPTS {
            cuts.pop_front();
        }
        cuts.push_back((at, stack.snapshot(), quote));
    };
    let bytes = text.as_bytes();
    for (at, byte) in bytes.iter().enumerate() {
        if in_string {
            match (escaped, *byte) {
                (true, _) => escaped = false,
                (false, b'\\') => escaped = true,
                (false, b'"') => {
                    in_string = false;
                    record(at + 1, &stack, false);
                }
                (false, _) => {}
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => {
                stack.push(*byte);
                record(at + 1, &stack, false);
            }
            b'}' | b']' => {
                stack.pop();
                record(at + 1, &stack, false);
            }
            b if b.is_ascii_alphanumeric() || *b == b'.' || *b == b'-' || *b == b'+' => {
                let next = bytes.get(at + 1).copied();
                if !next.is_some_and(|n| {
                    n.is_ascii_alphanumeric() || n == b'.' || n == b'-' || n == b'+'
                }) {
                    record(at + 1, &stack, false);
                }
            }
            _ => {}
        }
    }
    if in_string {
        let at = text.len() - usize::from(escaped);
        record(at, &stack, true);
    }
    let mut candidate = String::with_capacity(text.len() + 16);
    cuts.iter().rev().find_map(|(at, open, quote)| {
        let prefix = text.get(..*at)?;
        candidate.clear();
        candidate.reserve(prefix.len() + usize::from(*quote) + open.depth());
        candidate.push_str(prefix);
        if *quote {
            candidate.push('"');
        }
        open.close_into(&mut candidate);
        match serde_json::from_str(&candidate) {
            Ok(serde_json::Value::Object(object)) => Some(object),
            _ => None,
        }
    })
}

/// Whether `text`'s last non-whitespace byte can end a valid RFC 8259 JSON value.
fn can_be_complete_json(text: &str) -> bool {
    matches!(
        text.trim_end().as_bytes().last(),
        Some(b'}' | b']' | b'"' | b'e' | b'l' | b'0'..=b'9')
    )
}

/// The best object a tool call's argument text states so far, for showing a
/// call while it streams. It never fails: complete JSON parses as is, text
/// with raw control characters or invalid escapes is repaired first, a
/// cut-off prefix keeps the longest object it states
/// ([`parse_partial_object`]), and anything else is an empty object, as is
/// a top level that is not an object.
///
/// It is for display only. A call's arguments are what its end states, and
/// only those are validated and executed.
///
/// ```
/// use rig_core::streaming::parse_partial_arguments;
///
/// let partial = parse_partial_arguments(r#"{"path": "notes.md", "content": "Hel"#);
/// assert_eq!(partial["path"], "notes.md");
/// assert_eq!(partial["content"], "Hel");
/// ```
pub fn parse_partial_arguments(text: &str) -> serde_json::Map<String, serde_json::Value> {
    if text.trim().is_empty() {
        return serde_json::Map::new();
    }
    if can_be_complete_json(text)
        && let Ok(value) = serde_json::from_str::<serde_json::Value>(text)
    {
        return match value {
            serde_json::Value::Object(object) => object,
            _ => serde_json::Map::new(),
        };
    }
    let repaired = repair_json(text);
    if matches!(repaired, Cow::Owned(_))
        && can_be_complete_json(&repaired)
        && let Ok(value) = serde_json::from_str::<serde_json::Value>(&repaired)
    {
        return match value {
            serde_json::Value::Object(object) => object,
            _ => serde_json::Map::new(),
        };
    }
    let cut = without_partial_escape(&repaired);
    parse_partial_object(cut)
        .or_else(|| (cut != text).then(|| parse_partial_object(text)).flatten())
        .unwrap_or_default()
}

/// `text` with raw control characters inside strings escaped and each
/// backslash that starts no valid escape doubled, as models sometimes write
/// them. Borrows `text` without allocating when no repair is needed.
fn repair_json(text: &str) -> Cow<'_, str> {
    let bytes = text.as_bytes();
    let mut in_string = false;
    let mut i = 0;
    let mut needs_repair_at = None;
    while let Some(&b) = bytes.get(i) {
        if !in_string {
            if b == b'"' {
                in_string = true;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                in_string = false;
                i += 1;
            }
            b'\\' => match bytes.get(i + 1) {
                Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u') => {
                    i += 2;
                }
                // A trailing backslash may begin an escape the next fragment ends.
                None => i += 1,
                Some(_) => {
                    needs_repair_at = Some(i);
                    break;
                }
            },
            0x00..=0x1f | 0x7f => {
                needs_repair_at = Some(i);
                break;
            }
            0xc2 if bytes
                .get(i + 1)
                .is_some_and(|next| (0x80..=0x9f).contains(next)) =>
            {
                needs_repair_at = Some(i);
                break;
            }
            _ => i += 1,
        }
    }
    let Some(start) = needs_repair_at else {
        return Cow::Borrowed(text);
    };
    let mut repaired = String::with_capacity(text.len() + 8);
    if let Some(prefix) = text.get(..start) {
        repaired.push_str(prefix);
    }
    let mut in_string = true;
    let mut chars = text.get(start..).unwrap_or_default().chars().peekable();
    while let Some(c) = chars.next() {
        if !in_string {
            in_string = c == '"';
            repaired.push(c);
            continue;
        }
        match c {
            '"' => {
                in_string = false;
                repaired.push(c);
            }
            '\\' => match chars.peek() {
                Some('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u') => {
                    repaired.push(c);
                    if let Some(next) = chars.next() {
                        repaired.push(next);
                    }
                }
                // A trailing backslash may begin an escape the next fragment ends.
                None => repaired.push(c),
                Some(_) => repaired.push_str("\\\\"),
            },
            '\n' => repaired.push_str("\\n"),
            '\r' => repaired.push_str("\\r"),
            '\t' => repaired.push_str("\\t"),
            c if c.is_control() => {
                use std::fmt::Write as _;
                // Writing to a `String` cannot fail.
                let _ = write!(repaired, "\\u{:04x}", u32::from(c));
            }
            c => repaired.push(c),
        }
    }
    Cow::Owned(repaired)
}

/// `text` without a `\u` escape its end cuts short, which would otherwise
/// cost the whole string it ends.
fn without_partial_escape(text: &str) -> &str {
    let bytes = text.as_bytes();
    let tail = bytes.len().saturating_sub(5);
    let Some(at) = (tail..bytes.len())
        .rev()
        .find(|at| bytes.get(*at..*at + 2) == Some(b"\\u"))
    else {
        return text;
    };
    let digits = bytes.get(at + 2..).unwrap_or_default();
    // A preceding backslash run of odd length escapes this backslash itself.
    let escaping = bytes
        .get(..at)
        .unwrap_or_default()
        .iter()
        .rev()
        .take_while(|byte| **byte == b'\\')
        .count();
    if digits.len() < 4 && digits.iter().all(u8::is_ascii_hexdigit) && escaping % 2 == 0 {
        text.get(..at).unwrap_or(text)
    } else {
        text
    }
}

/// Deserializes `T`, mapping an explicit `null` to `T::default()`.
///
/// Driven through `deserialize_option` rather than `deserialize_any`; the two
/// agree only for self-describing formats, which is all rig decodes (JSON).
pub fn null_or_default<'de, T, D>(deserializer: D) -> Result<T, D::Error>
where
    T: Deserialize<'de> + Default,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Deserializes `T` through a [`serde_json::Value`]: the reader for a field
/// holding floats that serde may buffer, under `#[serde(flatten)]` or in a
/// tagged or untagged enum. With serde_json's `arbitrary_precision` on
/// anywhere in a build, a buffered float is a map that only a `Value` reads;
/// the `Value` then gives `T` each number as written. A format that is not
/// human-readable, such as bincode, reads `T` directly. An `Option` field
/// using it also needs `#[serde(default)]` to read a missing field as `None`,
/// which also lets a shorter array read; where that would widen what a type
/// reads, give `floats` to the field holding the type instead.
pub fn floats<'de, T, D>(deserializer: D) -> Result<T, D::Error>
where
    T: serde::de::DeserializeOwned,
    D: Deserializer<'de>,
{
    if !deserializer.is_human_readable() || !holds_literals() {
        return T::deserialize(deserializer);
    }
    T::deserialize(serde_json::Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
}

/// Reads `T` from `value` as it would read from the value's JSON text. With
/// serde_json's `arbitrary_precision` on, a `Value` cannot hand an integer
/// beyond u64 or i64 to serde's buffer for a tagged, untagged or flattened
/// type, while the text can. Only a value holding such an integer is read
/// from its text, so a build without the feature reads `value` directly.
///
/// # Errors
///
/// When `value` does not read as a `T`.
pub fn from_value<T: serde::de::DeserializeOwned>(
    value: &serde_json::Value,
) -> serde_json::Result<T> {
    from_value_seed(std::marker::PhantomData, value)
}

/// [`from_value`] for a seed, such as a reflection deserializer: reads
/// `value` through `seed` as it would read the value's JSON text.
///
/// # Errors
///
/// When `value` does not read through `seed`.
pub fn from_value_seed<S, V>(seed: S, value: &serde_json::Value) -> serde_json::Result<V>
where
    S: for<'de> serde::de::DeserializeSeed<'de, Value = V>,
{
    if !holds_literals() || !holds_wide_integer(value) {
        return seed.deserialize(value);
    }
    let text = value.to_string();
    let mut deserializer = serde_json::Deserializer::from_str(&text);
    let read = seed.deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(read)
}

/// Whether `value` holds an integer beyond u64 and i64.
pub(crate) fn holds_wide_integer(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Number(number) => {
            !number.is_u64()
                && !number.is_i64()
                && (number.as_u128().is_some() || number.as_i128().is_some())
        }
        serde_json::Value::Array(items) => items.iter().any(holds_wide_integer),
        serde_json::Value::Object(fields) => fields.values().any(holds_wide_integer),
        _ => false,
    }
}

#[cfg(test)]
mod tests;

/// Lenient reads of a provider reply: each accessor gives `None`, or an
/// empty slice, for a field that is missing or of another type, and never
/// fails. Decoders read replies through it, so a field no block or finish
/// needs can never fail a reply.
///
/// ```
/// use rig_core::json_utils::Lenient;
/// use serde_json::json;
///
/// let reply = json!({"id": "r1", "usage": {"input_tokens": "7"}, "output": null});
/// assert_eq!(reply.str("id"), Some("r1"));
/// assert_eq!(reply.at("/usage/input_tokens").and_then(Lenient::as_u64_lenient), Some(7));
/// assert!(reply.arr("output").is_empty());
/// ```
pub trait Lenient {
    /// The string at `key`.
    fn str(&self, key: &str) -> Option<&str>;
    /// The unsigned integer at `key`, from a number or a numeric string.
    fn u64(&self, key: &str) -> Option<u64>;
    /// The number at `key`, from a number or a numeric string.
    fn f64(&self, key: &str) -> Option<f64>;
    /// The boolean at `key`.
    fn bool(&self, key: &str) -> Option<bool>;
    /// The object at `key`.
    fn obj(&self, key: &str) -> Option<&serde_json::Map<String, serde_json::Value>>;
    /// The array at `key`, empty when absent or of another type.
    fn arr(&self, key: &str) -> &[serde_json::Value];
    /// The value at a JSON pointer, `None` for `null`.
    fn at(&self, pointer: &str) -> Option<&serde_json::Value>;
    /// This value as an unsigned integer, from a number or a numeric string.
    fn as_u64_lenient(&self) -> Option<u64>;
}

impl Lenient for serde_json::Value {
    fn str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    fn u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64_lenient()
    }

    fn f64(&self, key: &str) -> Option<f64> {
        let float: Option<f64> = match self.get(key)? {
            serde_json::Value::Number(number) => number.as_f64(),
            serde_json::Value::String(text) => text.trim().parse().ok(),
            _ => None,
        };
        float.filter(|float| float.is_finite())
    }

    fn bool(&self, key: &str) -> Option<bool> {
        self.get(key)?.as_bool()
    }

    fn obj(&self, key: &str) -> Option<&serde_json::Map<String, serde_json::Value>> {
        self.get(key)?.as_object()
    }

    fn arr(&self, key: &str) -> &[serde_json::Value] {
        self.get(key)
            .and_then(serde_json::Value::as_array)
            .map_or(&[], Vec::as_slice)
    }

    fn at(&self, pointer: &str) -> Option<&serde_json::Value> {
        resolve_pointer(self, pointer).filter(|value| !value.is_null())
    }

    fn as_u64_lenient(&self) -> Option<u64> {
        match self {
            serde_json::Value::Number(number) => match whole(number)? {
                Whole::Unsigned(unsigned) => Some(unsigned),
                Whole::Signed(_) => None,
            },
            serde_json::Value::String(text) => text.trim().parse().ok(),
            _ => None,
        }
    }
}

/// Resolves an RFC 6901 JSON Pointer without per-segment `String` allocations
/// in the common unescaped case.
fn resolve_pointer<'a>(
    mut target: &'a serde_json::Value,
    pointer: &str,
) -> Option<&'a serde_json::Value> {
    if pointer.is_empty() {
        return Some(target);
    }
    let rest = pointer.strip_prefix('/')?;
    for token in rest.split('/') {
        target = match target {
            serde_json::Value::Object(map) => {
                if token.contains('~') {
                    let unescaped = unescape_pointer_token(token);
                    map.get(unescaped.as_str())?
                } else {
                    map.get(token)?
                }
            }
            serde_json::Value::Array(list) => {
                let index = parse_pointer_index(token)?;
                list.get(index)?
            }
            _ => return None,
        };
    }
    Some(target)
}

fn parse_pointer_index(token: &str) -> Option<usize> {
    if token.starts_with('+') || (token.len() > 1 && token.starts_with('0')) {
        return None;
    }
    token.parse::<usize>().ok()
}

fn unescape_pointer_token(token: &str) -> String {
    let mut out = String::with_capacity(token.len());
    let mut rest = token;
    while let Some(tilde) = rest.find('~') {
        if let Some(before) = rest.get(..tilde) {
            out.push_str(before);
        }
        let after = rest.get(tilde + 1..).unwrap_or_default();
        if let Some(tail) = after.strip_prefix('1') {
            out.push('/');
            rest = tail;
        } else if let Some(tail) = after.strip_prefix('0') {
            out.push('~');
            rest = tail;
        } else {
            out.push('~');
            rest = after;
        }
    }
    out.push_str(rest);
    out
}
