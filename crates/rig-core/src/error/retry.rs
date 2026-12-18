//! What a failed call's report says about retrying it, for a retry policy:
//! the wait asked for, and whether the request outgrew the model's context
//! window.

use std::time::{Duration, SystemTime};

use super::{ErrorReport, ProviderResponseError};
use crate::provider_response::RetryAfter;

/// The code of a report that the request outgrew the context window.
pub(crate) const CONTEXT_OVERFLOW: &str = "context_length_exceeded";

impl super::ProviderError {
    /// The same hint as the report, without copying its reply and source chain.
    pub(crate) fn retry_after(&self, now: SystemTime) -> Option<Duration> {
        if let Self::Relayed(report) = self {
            return report.retry_after(now);
        }
        match self.provider_response() {
            Some(response) => response.retry_after(now),
            None => body_wait(&self.to_string()),
        }
    }
}

impl ProviderResponseError {
    fn retry_after(&self, now: SystemTime) -> Option<Duration> {
        Some(match self.retry_hint()? {
            RetryAfter::Delay(wait) => wait,
            RetryAfter::At(at) => at.duration_since(now).unwrap_or_default(),
        })
    }

    pub(crate) fn retry_hint(&self) -> Option<RetryAfter> {
        let headers = self.headers.as_ref();
        let header = |name: &str| headers?.get(name)?.to_str().ok().map(str::trim);
        if let Some(millis) = header("retry-after-ms").and_then(|value| value.parse::<f64>().ok()) {
            return seconds(millis / 1000.0).map(RetryAfter::Delay);
        }
        if let Some(value) = header("retry-after") {
            return match value.parse::<f64>() {
                Ok(secs) => seconds(secs).map(RetryAfter::Delay),
                Err(_) => httpdate::parse_http_date(value).ok().map(RetryAfter::At),
            };
        }
        self.retry_after_hint
            .as_deref()
            .copied()
            .or_else(|| body_wait(&self.body).map(RetryAfter::Delay))
    }
}

fn body_wait(body: &str) -> Option<Duration> {
    let body = body.to_ascii_lowercase();
    let wait = |marker: &str| {
        let (_, after) = body.split_once(marker)?;
        hinted_wait(after.trim_start_matches([' ', ':', '"']))
    };
    wait("\"retrydelay\"").or_else(|| wait("try again in "))
}

impl ErrorReport {
    /// The wait the provider asked for: `retry-after-ms`, else `retry-after`
    /// in seconds or as an HTTP date, else a body hint such as Gemini's
    /// `"retryDelay": "2s"` or OpenAI's "try again in 6m0s".
    /// Dates resolve against `now`, with zero wait after expiry. Scrubbing
    /// preserves dates and relative delays without rounding. Serialization
    /// omits headers and scrubbed hints. The retry policy caps the timer.
    pub fn retry_after(&self, now: SystemTime) -> Option<Duration> {
        match &self.provider_response {
            Some(response) => response.retry_after(now),
            None => body_wait(&self.message),
        }
    }

    /// Whether this report says the request does not fit the model's
    /// context window: agrees with [`Self::failure_class`] being
    /// [`crate::error::FailureClass::ContextOverflow`].
    pub fn is_context_overflow(&self) -> bool {
        self.failure_class() == crate::error::FailureClass::ContextOverflow
    }

    /// Whether a non-retryable report carries a 413 status or overflow wording
    /// in its message or preserved provider body.
    pub(crate) fn has_overflow_signal(&self) -> bool {
        if self.http_status == Some(413) {
            return true;
        }
        [Some(self.message.as_str()), self.provider_response_body()]
            .into_iter()
            .flatten()
            .any(says_context_overflow)
    }

    /// Whether this report says the requested model does not exist, is
    /// invalid, or is unavailable on this endpoint: agrees with
    /// [`Self::failure_class`] being
    /// [`crate::error::FailureClass::ModelUnavailable`].
    pub fn is_model_unavailable(&self) -> bool {
        self.failure_class() == crate::error::FailureClass::ModelUnavailable
    }

    /// Whether a non-retryable report carries model-unavailable wording in its
    /// message or preserved provider body.
    pub(crate) fn has_model_unavailable_signal(&self) -> bool {
        let not_found = is_not_found_signal(self.http_status, self.code.as_deref());
        [Some(self.message.as_str()), self.provider_response_body()]
            .into_iter()
            .flatten()
            .any(|text| says_model_unavailable(text, not_found))
    }
}

/// The ways providers say the context is full, lower case.
// The forms pi knows: https://github.com/badlogic/pi-mono, `packages/ai/src/utils/overflow.ts`.
const OVERFLOW: &[&str] = &[
    "prompt is too long",
    "prompt too long",
    "prompt exceeds max length",
    "request_too_large",
    "input is too long for requested model",
    "input exceeds the maximum length of",
    "exceeds the context window",
    "maximum context length",
    "maximum prompt length is",
    "reduce the length of the messages",
    "maximum allowed input length",
    "than the model's context length",
    "than the models context length",
    "greater than the context length",
    "exceeds the limit of ",
    "exceeds the available context size",
    "context window exceeds limit",
    "exceeded model token limit",
    "but the configured context size is",
    "model_context_window_exceeded",
    "exceeded context length",
    "exceeded max context length",
    "range of input length should be",
    CONTEXT_OVERFLOW,
    "context length exceeded",
    "too many tokens",
    "token limit exceeded",
];

/// The ways providers reject an invalid, retired, or unavailable model id,
/// lower case.
const MODEL_UNAVAILABLE: &[&str] = &[
    "is not found for api version",
    "is not supported for generatecontent",
    "is not supported for embedcontent",
    "is not supported for batchembedcontents",
    "is not supported for predict",
    "is not supported for bidigeneratecontent",
    "model identifier is invalid",
    "invalid vertex ai model identifier",
    "does not exist or you do not have access to it",
    "was not found or your project does not have access to it",
    "is not a valid model id",
    "no endpoints found for ",
    "on-demand throughput isn't supported",
    "don't have access to the model",
];

/// Whether `status` or `code` is a generic not-found/gone signal that implies
/// `ModelUnavailable` when paired with a body naming a model.
pub(crate) fn is_not_found_signal(status: Option<u16>, code: Option<&str>) -> bool {
    matches!(status, Some(404 | 410))
        || code.is_some_and(|c| {
            ["not_found", "not_found_error", "ResourceNotFoundException"]
                .iter()
                .any(|known| known.eq_ignore_ascii_case(c))
        })
}

/// Whether `text`, in any case, says the requested model is invalid, retired,
/// or unavailable.
pub(crate) fn says_model_unavailable(text: &str, not_found: bool) -> bool {
    let text = text.to_ascii_lowercase();
    MODEL_UNAVAILABLE.iter().any(|phrase| text.contains(phrase))
        || (not_found && text.contains("model"))
}

/// Whether `text`, in any case, says the context is full, less rate limits
/// that happen to mention tokens.
pub(crate) fn says_context_overflow(text: &str) -> bool {
    let text = text.to_ascii_lowercase();
    says_overflow(&text) && !says_rate_limit(&text)
}

/// Whether lower-case `text` says the context is full.
fn says_overflow(text: &str) -> bool {
    OVERFLOW.iter().any(|phrase| text.contains(phrase))
        || (text.contains("input token count") && text.contains("exceeds the maximum"))
}

/// Whether lower-case `text` is a rate limit or an outage whose words also
/// match [`OVERFLOW`].
fn says_rate_limit(text: &str) -> bool {
    text.starts_with("throttling error:")
        || text.starts_with("service unavailable:")
        || text.contains("rate limit")
        || text.contains("too many requests")
}

/// `secs` as a duration, when it is a sane one.
pub(super) fn seconds(secs: f64) -> Option<Duration> {
    Duration::try_from_secs_f64(secs.max(0.0)).ok()
}

/// The wait `text` starts with, as Go writes a duration: numbers each
/// followed by `h`, `m`, `s`, `ms`, `us`, `µs` or `ns` (`6m0s`, `1h2m3.5s`,
/// `20ms`, `.5s`). A space may part the first number from its unit
/// (`1.5 s`).
pub(super) fn hinted_wait(text: &str) -> Option<Duration> {
    let mut rest = text;
    let mut total = None;
    loop {
        let digits = rest.strip_prefix('.').unwrap_or(rest);
        if !digits.starts_with(|c: char| c.is_ascii_digit()) {
            return seconds(total?);
        }
        let end = rest.find(|c: char| !(c.is_ascii_digit() || c == '.'))?;
        let (number, unit) = rest.split_at_checked(end)?;
        let amount: f64 = number.parse().ok()?;
        let unit = if total.is_none() {
            unit.trim_start()
        } else {
            unit
        };
        // Go writes the micro sign; the Greek mu looks the same.
        rest = unit
            .strip_prefix(['\u{b5}', '\u{3bc}'])
            .unwrap_or(unit)
            .trim_start_matches(|c: char| c.is_ascii_alphabetic());
        let scale = match unit.get(..unit.len().checked_sub(rest.len())?)? {
            "h" => 3600.0,
            "m" => 60.0,
            "s" => 1.0,
            "ms" => 0.001,
            "us" | "\u{b5}s" | "\u{3bc}s" => 1e-6,
            "ns" => 1e-9,
            _ => return None,
        };
        total = Some(total.unwrap_or(0.0) + amount * scale);
    }
}

#[cfg(test)]
mod tests;
