//! Content-free per-attempt `provider_request` telemetry spans.
//!
//! Every physical request attempt (initial send, retry, hedge, or fallback)
//! opens one `provider_request` span carrying only structural metadata:
//! provider, operation, model, attempt ordinal, requested and served service
//! tier, question count (for Decisions), HTTP status, timing, token counts,
//! and outcome. No field accepts prompt, answer, header, or body text.

use std::time::Duration;

/// Structural request metadata supplied by an [`Operation`](crate::wire::Operation)
/// before a physical attempt is sent.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestTelemetry {
    /// Operation name (for example `"chat"`, `"decide"`, `"embeddings"`).
    pub operation: &'static str,
    /// Service tier requested by the caller, when any.
    pub requested_tier: Option<&'static str>,
    /// Number of questions in a Decisions request, when applicable.
    pub question_count: Option<u64>,
}

/// Structural response metadata extracted by an [`Operation`](crate::wire::Operation)
/// once a physical attempt settles.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResponseTelemetry {
    /// Service tier reported by the provider in the response, when present.
    pub served_tier: Option<String>,
    /// Input tokens reported by the provider.
    pub input_tokens: Option<u64>,
    /// Output tokens reported by the provider.
    pub output_tokens: Option<u64>,
    /// Cached input read tokens reported by the provider.
    pub cache_read_tokens: Option<u64>,
    /// Cache creation tokens reported by the provider.
    pub cache_write_tokens: Option<u64>,
}

/// Accept only short ASCII token identifiers (`<= 32` bytes of `[A-Za-z0-9_-]`)
/// for `served_tier` so untrusted provider strings cannot carry free-form text
/// into content-free telemetry spans.
pub(crate) fn sanitize_served_tier(raw: &str) -> Option<String> {
    if raw.is_empty()
        || raw.len() > 32
        || !raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return None;
    }
    Some(raw.to_owned())
}

/// Handle to one per-attempt content-free `provider_request` tracing span.
pub(crate) struct ProviderRequestSpan {
    span: tracing::Span,
    first_byte_recorded: bool,
    settled: bool,
}

impl ProviderRequestSpan {
    /// Open a new `provider_request` span for one physical attempt.
    pub(crate) fn open(
        provider: &str,
        model: &str,
        attempt: u32,
        request: &RequestTelemetry,
    ) -> Self {
        let operation = if request.operation.is_empty() {
            "request"
        } else {
            request.operation
        };
        let span = tracing::info_span!(
            target: "rig::provider_request",
            "provider_request",
            provider = provider,
            operation = operation,
            model = model,
            attempt = attempt,
            requested_tier = tracing::field::Empty,
            served_tier = tracing::field::Empty,
            question_count = tracing::field::Empty,
            status = tracing::field::Empty,
            first_byte_ms = tracing::field::Empty,
            duration_ms = tracing::field::Empty,
            input_tokens = tracing::field::Empty,
            output_tokens = tracing::field::Empty,
            cache_read_tokens = tracing::field::Empty,
            cache_write_tokens = tracing::field::Empty,
            outcome = tracing::field::Empty,
        );
        if let Some(tier) = request.requested_tier {
            span.record("requested_tier", tier);
        }
        if let Some(count) = request.question_count {
            span.record("question_count", count);
        }
        Self {
            span,
            first_byte_recorded: false,
            settled: false,
        }
    }

    /// Borrow the underlying tracing span for entering during polls.
    pub(crate) fn span(&self) -> &tracing::Span {
        &self.span
    }

    /// Record HTTP status and first-byte elapsed time on the first response.
    pub(crate) fn record_first_byte(&mut self, status: Option<u16>, elapsed: Duration) {
        if let Some(status) = status {
            self.span.record("status", u64::from(status));
        }
        if !self.first_byte_recorded {
            self.first_byte_recorded = true;
            let ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
            self.span.record("first_byte_ms", ms);
        }
    }

    /// Record terminal timing, response metadata, and outcome once.
    pub(crate) fn finish(
        &mut self,
        elapsed: Duration,
        status: Option<u16>,
        response: &ResponseTelemetry,
        outcome: &str,
    ) {
        if self.settled {
            return;
        }
        self.settled = true;
        if let Some(status) = status {
            self.span.record("status", u64::from(status));
        }
        let ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        self.span.record("duration_ms", ms);
        if let Some(tier) = response
            .served_tier
            .as_deref()
            .and_then(sanitize_served_tier)
        {
            self.span.record("served_tier", tier.as_str());
        }
        if let Some(v) = response.input_tokens {
            self.span.record("input_tokens", v);
        }
        if let Some(v) = response.output_tokens {
            self.span.record("output_tokens", v);
        }
        if let Some(v) = response.cache_read_tokens {
            self.span.record("cache_read_tokens", v);
        }
        if let Some(v) = response.cache_write_tokens {
            self.span.record("cache_write_tokens", v);
        }
        self.span.record("outcome", outcome);
    }
}
