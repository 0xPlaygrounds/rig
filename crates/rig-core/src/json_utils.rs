use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::sync::LazyLock;

pub(crate) enum NotInteger {
    Fraction,
    OutOfRange,
}

/// The integer a signed or unsigned 64-bit field can hold, without rounding.
pub(crate) fn whole(number: &serde_json::Number) -> Result<i128, NotInteger> {
    let value = if let Some(value) = number.as_i128() {
        value
    } else if holds_literals() {
        Literal::new(&number.to_string()).integer()?
    } else {
        // A saturating cast to either i128 endpoint fails the narrower check.
        let float = number.as_f64().ok_or(NotInteger::OutOfRange)?;
        if float.fract() != 0.0 {
            return Err(NotInteger::Fraction);
        }
        float as i128
    };
    (i128::from(i64::MIN)..=i128::from(u64::MAX))
        .contains(&value)
        .then_some(value)
        .ok_or(NotInteger::OutOfRange)
}

/// The numeric order of two JSON numbers, exact: integers compare as
/// integers and an integer against a float rounds neither, so `5` equals
/// `5.0` but `2^53 + 1` does not equal `2^53` as a float. With serde_json's
/// `arbitrary_precision`, numbers compare by their literal's decimal value.
pub(crate) fn compare_numbers(a: &serde_json::Number, b: &serde_json::Number) -> Option<Ordering> {
    if holds_literals() {
        return Some(compare_literals(&a.to_string(), &b.to_string()));
    }
    match (a.as_i128(), b.as_i128()) {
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
#[derive(Default)]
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

    fn integer(&self) -> Result<i128, NotInteger> {
        if self.sign == 0 {
            return Ok(0);
        }
        // Measure the exponent against zero with the same bound as comparison.
        // The last digit is nonzero, so a negative scale always means a fraction.
        let width = self.exponent_gap(&Self::default()) + self.shift;
        let scale = width - self.digits.len() as i128;
        if scale < 0 {
            return Err(NotInteger::Fraction);
        }
        // Even u64::MAX has only 20 digits, so the product fits in i128.
        if width > 20 {
            return Err(NotInteger::OutOfRange);
        }
        let digits: i128 = self.digits.parse().map_err(|_| NotInteger::OutOfRange)?;
        Ok(i128::from(self.sign) * digits * 10_i128.pow(scale as u32))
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

/// Serializes borrowed fields in key order. The wrapper determines how
/// nested values (notably numbers) are serialized.
pub(crate) fn serialize_sorted_object<'a, S: serde::Serializer, T: Serialize>(
    fields: &'a serde_json::Map<String, serde_json::Value>,
    serializer: S,
    wrap: impl Fn(&'a serde_json::Value) -> T,
) -> Result<S::Ok, S::Error> {
    let entries = fields.iter().map(|(key, value)| (key, wrap(value)));
    if fields.keys().is_sorted() {
        return serializer.collect_map(entries);
    }
    let mut entries: Vec<_> = entries.collect();
    entries.sort_unstable_by_key(|(key, _)| *key);
    serializer.collect_map(entries)
}

/// Borrows a [`serde_json::Value`] and serializes object keys in
/// lexicographic order without cloning or rebuilding the value tree.
pub(crate) struct CanonicalRef<'a>(pub(crate) &'a serde_json::Value);

impl Serialize for CanonicalRef<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            serde_json::Value::Object(map) => serialize_sorted_object(map, serializer, Self),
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
pub fn merge(mut a: serde_json::Value, b: serde_json::Value) -> serde_json::Value {
    if let (serde_json::Value::Object(lower), serde_json::Value::Object(upper)) = (&mut a, b) {
        for (key, value) in upper {
            lower.insert(key, value);
        }
    }
    a
}

/// Merges `upper` into `body` in place: objects key by key, recursively; any
/// other value, `null` and arrays included, replaces.
pub fn deep_merge(
    body: &mut serde_json::Map<String, serde_json::Value>,
    upper: serde_json::Map<String, serde_json::Value>,
) {
    for (key, value) in upper {
        merge_value(body.entry(key).or_insert(serde_json::Value::Null), value);
    }
}

/// Apply one layer at a single body key.
pub(crate) fn merge_value(lower: &mut serde_json::Value, upper: serde_json::Value) {
    match (lower, upper) {
        (serde_json::Value::Object(lower), serde_json::Value::Object(upper)) => {
            deep_merge(lower, upper)
        }
        (lower, upper) => *lower = upper,
    }
}

/// The byte length of `value`'s JSON text, counted as it is written without
/// building the string; 0 when `value` does not serialize.
pub fn json_len(value: &impl serde::Serialize) -> usize {
    let (len, result) = visit_json(value, |_| {});
    result.map_or(0, |()| len)
}

/// Hand `visit` each piece of `value`'s JSON text as it is written. Returns
/// how many bytes were written, and the error that stopped it, if any.
pub(crate) fn visit_json(
    value: &impl serde::Serialize,
    visit: impl FnMut(&[u8]),
) -> (usize, serde_json::Result<()>) {
    struct Sink<F>(F, usize);
    impl<F: FnMut(&[u8])> std::io::Write for Sink<F> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            (self.0)(bytes);
            self.1 += bytes.len();
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut sink = Sink(visit, 0);
    let result = serde_json::to_writer(&mut sink, value);
    (sink.1, result)
}

/// What kind of failure `error` is, in a word, for a message that must not
/// quote the text it came from.
///
/// For rig's own crates; not covered by semver.
#[doc(hidden)]
pub fn json_error_category(error: &serde_json::Error) -> &'static str {
    match error.classify() {
        serde_json::error::Category::Io => "io",
        serde_json::error::Category::Syntax => "syntax",
        serde_json::error::Category::Data => "data",
        serde_json::error::Category::Eof => "eof",
    }
}

/// JSON Schema's name for the type of `value`, for a message.
///
/// For rig's own crates; not covered by semver.
#[doc(hidden)]
pub fn json_value_kind(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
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
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        *self.0 = fields;
        self.deserialize_any(visitor)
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
    value_to_json_cow(value).into_owned()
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
    started: bool,
    depth: usize,
    quote: Quote,
    trailing_or_invalid: bool,
}

/// String boundaries shared by the incremental and cut-off argument scans.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum Quote {
    #[default]
    Outside,
    Inside,
    Escape,
}

impl Quote {
    fn push(&mut self, byte: u8) {
        *self = match (*self, byte) {
            (Self::Outside, b'"') | (Self::Escape, _) => Self::Inside,
            (Self::Inside, b'"') => Self::Outside,
            (Self::Inside, b'\\') => Self::Escape,
            _ => *self,
        };
    }
}

impl ObjectCompleteness {
    /// Feed the next streamed fragment into the tracker.
    pub(crate) fn push(&mut self, fragment: &str) {
        if self.trailing_or_invalid {
            return;
        }
        let rest = if self.started {
            fragment
        } else {
            fragment.trim_start()
        };
        for byte in rest.bytes() {
            if !self.started {
                self.started = true;
                if byte != b'{' {
                    self.trailing_or_invalid = true;
                    return;
                }
            } else if self.depth == 0 {
                if byte.is_ascii_whitespace() {
                    continue;
                }
                self.trailing_or_invalid = true;
                return;
            }
            self.quote.push(byte);
            match (self.quote, byte) {
                (Quote::Outside, b'{') => self.depth += 1,
                (Quote::Outside, b'}') => self.depth -= 1,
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
        !self.trailing_or_invalid && self.depth == 0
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

/// The longest object a cut-off JSON text `text` still states: open strings,
/// arrays and objects are closed and a dangling key or separator dropped, as
/// pi's streaming JSON parse does. `None` when no prefix states an object.
pub fn parse_partial_object(text: &str) -> Option<serde_json::Map<String, serde_json::Value>> {
    // Bounds the work on a large cut-off input: the last valid cut is
    // almost always near its end.
    const MAX_ATTEMPTS: usize = 256;
    let mut stack: Vec<u8> = Vec::new();
    let mut quote = Quote::Outside;
    // Keep only the trailing `MAX_ATTEMPTS` cut points.
    let mut cuts: VecDeque<(usize, Vec<u8>, bool)> = VecDeque::with_capacity(MAX_ATTEMPTS);
    let mut record = |at: usize, stack: &[u8], quote: bool| {
        if cuts.len() == MAX_ATTEMPTS {
            cuts.pop_front();
        }
        cuts.push_back((at, stack.to_vec(), quote));
    };
    let literal = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+');
    for (at, byte) in text.bytes().enumerate() {
        quote.push(byte);
        if quote != Quote::Outside {
            continue;
        }
        match byte {
            b'{' | b'[' => stack.push(byte),
            b'}' | b']' => {
                stack.pop();
            }
            b'"' => {}
            b if literal(b) && !text.as_bytes().get(at + 1).copied().is_some_and(literal) => {}
            _ => continue,
        }
        record(at + 1, &stack, false);
    }
    if quote != Quote::Outside {
        record(
            text.len() - usize::from(quote == Quote::Escape),
            &stack,
            true,
        );
    }
    let mut candidate = String::with_capacity(text.len() + 16);
    cuts.iter().rev().find_map(|(at, open, quote)| {
        let prefix = text.get(..*at)?;
        candidate.clear();
        candidate.reserve(prefix.len() + usize::from(*quote) + open.len());
        candidate.push_str(prefix);
        if *quote {
            candidate.push('"');
        }
        for &container in open.iter().rev() {
            candidate.push(if container == b'{' { '}' } else { ']' });
        }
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
    let complete = |input: &str| {
        if !can_be_complete_json(input) {
            return None;
        }
        Some(match serde_json::from_str(input).ok()? {
            serde_json::Value::Object(object) => object,
            _ => serde_json::Map::new(),
        })
    };
    if let Some(object) = complete(text) {
        return object;
    }
    let repaired = repair_json(text);
    if let Cow::Owned(input) = &repaired
        && let Some(object) = complete(input)
    {
        return object;
    }
    let cut = repaired.as_ref();
    parse_partial_object(cut)
        .or_else(|| (cut != text).then(|| parse_partial_object(text)).flatten())
        .unwrap_or_default()
}

/// Escape raw controls and double invalid backslashes in strings. An
/// unfinished Unicode escape cuts the borrowed prefix short.
fn repair_json(mut text: &str) -> Cow<'_, str> {
    use std::fmt::Write as _;
    let mut repaired = None;
    let mut from = 0;
    let mut quote = Quote::Outside;
    for (at, c) in text.char_indices() {
        // Only ASCII bytes affect the quote state.
        let byte = text.as_bytes().get(at).copied().unwrap_or_default();
        let previous = quote;
        quote.push(byte);
        if previous != Quote::Inside {
            continue;
        }
        if c == '\\' {
            match text.as_bytes().get(at + 1..).unwrap_or_default() {
                [] | [b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't', ..] => continue,
                [b'u', tail @ ..] if tail.iter().take(4).all(u8::is_ascii_hexdigit) => {
                    if tail.len() < 4 {
                        text = text.get(..at).unwrap_or_default();
                        break;
                    }
                    continue;
                }
                _ => quote = Quote::Inside,
            }
        } else if !c.is_control() {
            continue;
        }
        let out = repaired.get_or_insert_with(|| String::with_capacity(text.len() + 8));
        out.push_str(text.get(from..at).unwrap_or_default());
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
        }
        from = at + c.len_utf8();
    }
    let Some(mut out) = repaired else {
        return Cow::Borrowed(text);
    };
    out.push_str(text.get(from..).unwrap_or_default());
    Cow::Owned(out)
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
    if !needs_text(std::iter::once(value)) {
        return seed.deserialize(value);
    }
    let text = value.to_string();
    let mut deserializer = serde_json::Deserializer::from_str(&text);
    let read = seed.deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(read)
}

/// Only arbitrary-precision builds can hold integers requiring text decoding.
pub(crate) fn needs_text<'a>(mut values: impl Iterator<Item = &'a serde_json::Value>) -> bool {
    holds_literals() && values.any(holds_wide_integer)
}

fn holds_wide_integer(value: &serde_json::Value) -> bool {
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

/// A JSON string or key, borrowing its unescaped spelling from the input.
#[derive(Deserialize)]
#[serde(transparent)]
pub(crate) struct JsonText<'a>(#[serde(borrow)] pub(crate) Cow<'a, str>);

/// Dispatch the JSON shapes a projection reads. Consume all others without
/// copying transient strings, and propagate failures in selected containers.
pub(crate) trait Field<'de>: Default {
    fn read<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(FieldVisitor::<Self>(PhantomData))
    }

    fn from_bool(_: bool) -> Self {
        Self::default()
    }
    fn from_u64(_: u64) -> Self {
        Self::default()
    }
    // Defer copying a transient string until the field accepts it.
    fn from_text(_: impl FnOnce() -> Cow<'de, str>) -> Self {
        Self::default()
    }
    fn from_seq<A: SeqAccess<'de>>(seq: A) -> Result<Self, A::Error> {
        IgnoredAny.visit_seq(seq)?;
        Ok(Self::default())
    }
    fn from_map<A: MapAccess<'de>>(map: A) -> Result<Self, A::Error> {
        IgnoredAny.visit_map(map)?;
        Ok(Self::default())
    }
}

struct FieldVisitor<T>(PhantomData<T>);

impl<'de, T: Field<'de>> Visitor<'de> for FieldVisitor<T> {
    type Value = T;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("any JSON value")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<T, E> {
        Ok(T::from_bool(v))
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<T, E> {
        Ok(u64::try_from(v).map(T::from_u64).unwrap_or_default())
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<T, E> {
        Ok(T::from_u64(v))
    }
    fn visit_f64<E: de::Error>(self, _: f64) -> Result<T, E> {
        Ok(T::default())
    }
    fn visit_borrowed_str<E: de::Error>(self, v: &'de str) -> Result<T, E> {
        Ok(T::from_text(|| Cow::Borrowed(v)))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<T, E> {
        Ok(T::from_text(|| Cow::Owned(v.to_owned())))
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<T, E> {
        Ok(T::from_text(|| Cow::Owned(v)))
    }
    fn visit_unit<E: de::Error>(self) -> Result<T, E> {
        Ok(T::default())
    }
    fn visit_none<E: de::Error>(self) -> Result<T, E> {
        Ok(T::default())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<T, A::Error> {
        T::from_seq(seq)
    }
    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
        T::from_map(map)
    }
}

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
        pointer_tokens(pointer)?
            .try_fold(self, |value, key| member(value, &key))
            .filter(|value| !value.is_null())
    }

    fn as_u64_lenient(&self) -> Option<u64> {
        match self {
            serde_json::Value::Number(number) => whole(number).ok()?.try_into().ok(),
            serde_json::Value::String(text) => text.trim().parse().ok(),
            _ => None,
        }
    }
}

/// Decode an RFC 6901 path once, borrowing unescaped keys. Empty keys are
/// significant, including a trailing one. Option writers validate escapes first.
pub(crate) fn pointer_tokens(pointer: &str) -> Option<impl Iterator<Item = Cow<'_, str>>> {
    if !pointer.is_empty() && !pointer.starts_with('/') {
        return None;
    }
    Some(pointer.split('/').skip(1).map(|key| {
        if key.contains('~') {
            Cow::Owned(key.replace("~1", "/").replace("~0", "~"))
        } else {
            Cow::Borrowed(key)
        }
    }))
}

/// Read a decoded key. Only arrays require a canonical unsigned index.
pub(crate) fn member<'a>(value: &'a serde_json::Value, key: &str) -> Option<&'a serde_json::Value> {
    if value.is_array() {
        if key.starts_with('+') || (key.len() > 1 && key.starts_with('0')) {
            return None;
        }
        value.get(key.parse::<usize>().ok()?)
    } else {
        value.get(key)
    }
}
