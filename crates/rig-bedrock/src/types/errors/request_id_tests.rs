use super::*;
use rig_core::ProviderResponseError;

/// rig#2314: the AWS request id attaches to preserved provider bodies and
/// leaves Rig-authored diagnostics untouched.
#[test]
fn a_request_id_attaches_to_provider_responses_only() {
    let attached =
        ProviderError::ProviderResponse(ProviderResponseError::without_status("aws said no"))
            .with_provider_request_id(Some("aws-req-1".to_string()));
    assert_eq!(attached.provider_request_id(), Some("aws-req-1"));
    assert!(
        !attached.to_string().contains("aws-req-1"),
        "the id should stay private: {attached}"
    );

    let untouched = ProviderError::provider(std::io::Error::other("rig diagnostic"))
        .with_provider_request_id(Some("aws-req-1".to_string()));
    assert_eq!(untouched.provider_request_id(), None);
}
