use aws_sdk_bedrockruntime::config::http::HttpResponse;
use aws_sdk_bedrockruntime::error::{ProvideErrorMetadata, SdkError};
use aws_sdk_bedrockruntime::operation::RequestId;
use rig_core::error::ProviderError;
use rig_core::http_client::StatusCode;
use rig_core::json_utils::Lenient;

/// A call that failed with neither a provider message nor an HTTP status. The
/// SDK's own error stays out: its text may name the request.
#[derive(Debug)]
struct Unanswered {
    said: &'static str,
    /// The exception type, when the SDK read one.
    code: Option<String>,
}

impl std::fmt::Display for Unanswered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.said)?;
        match &self.code {
            Some(code) => write!(f, " ({code})"),
            None => Ok(()),
        }
    }
}

impl std::error::Error for Unanswered {}

/// Rig's diagnostic for a failed call that carried neither a provider
/// message nor an HTTP status.
const UNEXPECTED: &str = "An unexpected error occurred. Verify Internet connection or AWS keys";

/// Converts a failed Bedrock SDK call into a provider error. The exception's
/// message is the provider's reply, or the raw response body when this SDK
/// version does not model the exception. The reply carries the HTTP status,
/// the exception type as its code, and the AWS request id.
pub(crate) fn sdk_error<E: ProvideErrorMetadata>(
    error: SdkError<E, HttpResponse>,
) -> ProviderError {
    let raw = error.raw_response();
    let status = raw.and_then(|raw| StatusCode::from_u16(raw.status().as_u16()).ok());
    let message = error
        .message()
        .map(str::to_owned)
        .or_else(|| raw.and_then(raw_body));
    // Timeout and dispatch failures are retry hints, less a dispatch failure
    // the SDK blames on the request; delivery is not guaranteed.
    let transient = match &error {
        SdkError::TimeoutError(_) => true,
        SdkError::DispatchFailure(failure) => !failure.is_user(),
        _ => false,
    }
    .then_some(true);
    let code = error.code().map(str::to_owned);
    reply(message, code, status, transient, UNEXPECTED)
        .with_provider_request_id(error.request_id().map(str::to_owned))
}

/// Converts an exception Bedrock sent mid-stream, `{"<type>": <payload>}`
/// as its event-stream message states it. The type names the code.
pub(crate) fn exception(kind: &str, payload: &serde_json::Value) -> ProviderError {
    let (first, rest) = kind.split_at_checked(1).unwrap_or_default();
    let code = first.to_ascii_uppercase() + rest;
    let message = payload.str("message").or_else(|| payload.str("Message"));
    reply(
        message.map(str::to_owned),
        Some(code),
        None,
        None,
        STREAM_FAILED,
    )
}

const STREAM_FAILED: &str = "Bedrock event stream failed";

/// The trimmed, nonempty UTF-8 body the SDK retained. It carries the
/// service's diagnostic for exceptions absent from the parsed metadata.
fn raw_body(raw: &HttpResponse) -> Option<String> {
    let body = std::str::from_utf8(raw.body().bytes()?).ok()?.trim();
    (!body.is_empty()).then(|| body.to_owned())
}

/// The provider's reply when it sent a message or an HTTP status, with the
/// exception type deciding retryability when no status does. Otherwise a
/// transport error for a `transient` failure, or [`Unanswered`], which
/// never poses as a provider body.
fn reply(
    message: Option<String>,
    code: Option<String>,
    status: Option<StatusCode>,
    transient: Option<bool>,
    said: &'static str,
) -> ProviderError {
    if message.is_none() && status.is_none() {
        let error = Unanswered { said, code };
        return if transient == Some(true) {
            ProviderError::Http(rig_core::http_client::Error::transient(error).into())
        } else {
            ProviderError::provider(error)
        };
    }
    // The exception type decides through the one provider code table; the
    // SDK's hint stands in only when there is none.
    let transient = if code.is_some() { None } else { transient };
    ProviderError::from_provider_body(message.unwrap_or_default())
        .with_provider_status(status)
        .with_provider_code(code)
        .with_transient(transient)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod request_id_tests;
