//! A real socket exercises the read failure a body cut by the client's
//! timeout reaches the shared error reader with.

use super::*;

#[tokio::test]
async fn configured_timeout_preserves_partial_stalled_response() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let outcome = async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await?;
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                if request.len() == 4096 {
                    return Err(std::io::Error::other("request headers exceed test limit"));
                }
                let mut byte = [0];
                if socket.read(&mut byte).await? == 0 {
                    return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
                }
                request.extend_from_slice(&byte);
            }
            socket
                .write_all(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 100\r\n\r\npartial detail")
                .await?;
            let mut buffer = [0; 1];
            let _ = socket.read(&mut buffer).await;
            Ok::<_, std::io::Error>(())
        });
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_millis(200))
            .build()?;
        let request =
            Request::get(format!("http://{address}")).body(RequestBody::Bytes(Bytes::new()))?;
        let response = ReqwestClient::from(client).send(request).await?;
        let error = rig_http::http_client::reject_non_success(response)
            .await
            .err();
        server.abort();
        Ok::<_, Box<dyn std::error::Error>>(error)
    }
    .await;
    let Ok(Some(error)) = outcome else {
        panic!("local timeout scenario failed: {outcome:?}");
    };
    assert_eq!(error.non_success_body(), Some("partial detail"));
    assert_eq!(error.non_success_status(), Some(StatusCode::BAD_GATEWAY));
}
