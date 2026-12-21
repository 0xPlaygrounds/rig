//! A tool call's arguments decoded into the tool's arguments type, the one
//! way every tool path decodes them. A model may send a whole number as a
//! float, such as `30.0`, which the schema check accepts as an integer
//! ([`validate`](crate::tool::validate)); where the type asks for an
//! integer, it gets that integer. A fraction, a number out of the type's
//! range and a negative number for an unsigned type are refused, never
//! rounded.
//!
//! ```
//! use serde::Deserialize;
//! use serde_json::json;
//!
//! #[derive(Deserialize)]
//! struct Args {
//!     limit: u32,
//!     scale: f64,
//! }
//!
//! let args: Args = rig_core::tool::decode_args(&json!({"limit": 30.0, "scale": 2.0}))?;
//! assert_eq!((args.limit, args.scale), (30, 2.0));
//! assert!(rig_core::tool::decode_args::<Args>(&json!({"limit": 1.5, "scale": 2.0})).is_err());
//! # Ok::<(), serde_json::Error>(())
//! ```

use crate::json_utils::whole;
use serde::de::DeserializeOwned;
use serde_json::{Number, Value};

/// `args` as the arguments type `A`. Arguments are decoded as sent first,
/// and those that decode so reach `A` exactly as sent. Others are decoded
/// once more with each integral float in them as its integer, one bound
/// for a `serde_json::Value` or `f64` field too. This uses the exact decimal
/// when `serde_json` preserves it, not digits already lost during parsing.
///
/// # Errors
///
/// When `args` does not fit `A` either way: the error of the second try
/// when there was one, else of the arguments as sent.
pub fn decode_args<A: DeserializeOwned>(args: &Value) -> Result<A, serde_json::Error> {
    crate::json_utils::from_value(args)
        .or_else(|error| as_integers(args.clone()).unwrap_or(Err(error)))
}

/// [`decode_args`] for arguments as JSON text, decoded straight from the
/// text first. A call that decodes today decodes the same, and one refused
/// with no whole float in it is refused with the same words, its line and
/// column named. Only the retry reads the text as a `Value`, which keeps
/// the last of a repeated key, as a call's arguments (a JSON object)
/// always have.
pub(crate) fn decode_text<A: DeserializeOwned>(args: &str) -> Result<A, serde_json::Error> {
    serde_json::from_str(args).or_else(|error| match serde_json::from_str::<Value>(args) {
        Ok(value) => as_integers(value).unwrap_or(Err(error)),
        Err(_) => Err(error),
    })
}

/// `args` decoded with each integral float as its integer; `None` when it
/// has none, so a second try would fail as the first did.
fn as_integers<A: DeserializeOwned>(mut args: Value) -> Option<Result<A, serde_json::Error>> {
    integers(&mut args).then(|| crate::json_utils::from_value(&args))
}

/// Replaces integral floats with integers and reports whether any changed.
fn integers(value: &mut Value) -> bool {
    match value {
        Value::Number(number) if number.as_i128().is_none() => {
            let Some(integer) = whole(number).ok().and_then(Number::from_i128) else {
                return false;
            };
            *number = integer;
            true
        }
        Value::Array(items) => items.iter_mut().fold(false, |any, it| integers(it) | any),
        Value::Object(fields) => (fields.values_mut()).fold(false, |any, it| integers(it) | any),
        _ => false,
    }
}

#[cfg(test)]
mod tests;
