use super::*;

/// Whether the session's error for `error` is one that may pass.
fn passes(error: Error) -> bool {
    match ProviderError::from(error) {
        ProviderError::Http(error) => matches!(*error, http_client::Error::Transient(_)),
        other => panic!("not a transport error: {other}"),
    }
}

#[test]
fn a_lost_peer_and_a_dead_socket_may_pass_and_an_exchange_keeps_its_own_error() {
    assert!(passes(Error::Lost));
    assert!(passes(Error::Socket(Arc::new(io::ErrorKind::Other.into()))));
    assert!(!passes(Error::Closed) && !passes(Error::NotText) && !passes(Error::Unread(1)));
    let exchange = Error::Exchange(Box::new(ProviderError::Truncated));
    assert!(matches!(
        ProviderError::from(exchange),
        ProviderError::Truncated
    ));
}
