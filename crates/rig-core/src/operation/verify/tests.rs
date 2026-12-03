use super::*;
use crate::http_client;
use http::StatusCode;

/// A rejected verification keeps the reply the driver stamped onto it, so a
/// caller can retry on the server's schedule. A 401 or 403 is read as a
/// verdict on the credential, and keeps its reply too.
#[test]
fn a_rejected_verification_keeps_its_reply() {
    let body = r#"{"error":{"message":"slow down"}}"#;
    let mut headers = http::HeaderMap::new();
    headers.insert(http::header::RETRY_AFTER, "20".parse().expect("value"));

    for status in [
        StatusCode::INTERNAL_SERVER_ERROR,
        StatusCode::from_u16(529).expect("overloaded"),
        StatusCode::TOO_MANY_REQUESTS,
    ] {
        let error = authentication(
            ProviderError::from_http_response(status, body)
                .with_response_headers(Some(headers.clone())),
        );

        assert!(matches!(error, ProviderError::ProviderResponse(_)));
        assert_eq!(error.provider_response_status(), Some(status));
        assert_eq!(error.provider_response_body(), Some(body));
        assert_eq!(
            error
                .provider_response_headers()
                .and_then(|headers| headers.get(http::header::RETRY_AFTER))
                .and_then(|value| value.to_str().ok()),
            Some("20"),
            "{status}: Retry-After not recoverable from a failed verify",
        );
    }

    for status in [StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN] {
        for error in [
            ProviderError::from_http_response(status, body),
            ProviderError::from_transport_error(http_client::Error::non_success_with_details(
                status,
                headers.clone(),
                body.to_string(),
            )),
        ] {
            let error = authentication(error.with_provider_request_id(Some("req_1".into())));
            let ProviderError::InvalidAuthentication(response) = &error else {
                panic!("{status} is a verdict on the credential: {error:?}");
            };
            assert_eq!(response.status, Some(status));
            assert_eq!(response.body, body);
            assert_eq!(error.provider_request_id(), Some("req_1"));
            assert!(!error.is_retryable());
        }
    }
}

/// Through the driver: any 2xx verifies, an empty body included, since the
/// status already said yes; a 401 or 403 is a verdict on the credential,
/// whether the transport returned the reply or failed with it; any other
/// rejection stays a provider reply.
#[tokio::test]
async fn a_verification_reads_the_status_through_the_driver() {
    use crate::test_utils::{MockHttpResponse, SequencedHttpClient};

    let body = r#"{"error":{"message":"bad key"}}"#;
    let http = SequencedHttpClient::new([
        // A returned reply, not a transport error: an empty 204.
        MockHttpResponse::ErrorResponse(StatusCode::NO_CONTENT, Default::default()),
        MockHttpResponse::success(r#"{"data":[]}"#),
        MockHttpResponse::ErrorResponse(StatusCode::UNAUTHORIZED, body.into()),
        MockHttpResponse::error(StatusCode::FORBIDDEN, body),
        MockHttpResponse::ErrorResponse(StatusCode::INTERNAL_SERVER_ERROR, body.into()),
    ]);
    let model = Model::new(
        crate::providers::openai::OpenAIConfig::new("sk-test").verify(),
        http.clone(),
    );

    model.verify().await.expect("an empty 204 verifies");
    model.verify().await.expect("a 2xx with a body verifies");
    for status in [StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN] {
        let error = model.verify().await.expect_err("refused");
        let ProviderError::InvalidAuthentication(response) = &error else {
            panic!("{status} is a verdict on the credential: {error:?}");
        };
        assert_eq!(response.status, Some(status));
        assert_eq!(response.body, body);
    }
    let error = model.verify().await.expect_err("a server error");
    assert!(
        matches!(&error, ProviderError::ProviderResponse(response) if response.status == Some(StatusCode::INTERNAL_SERVER_ERROR)),
        "{error:?}"
    );
    assert_eq!(http.requests().len(), 5);
}
