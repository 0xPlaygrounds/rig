use anyhow::{Context, Result, ensure};
use rig_core::decision::{DecisionRequest, Question};
use rig_core::providers::openai::OpenAIConfig;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::time::{Duration, timeout};

async fn stalled(code: u16) -> Result<()> {
    let origin = TcpListener::bind("127.0.0.1:0").await?;
    let target = TcpListener::bind("127.0.0.1:0").await?;
    let model = OpenAIConfig::new("synthetic")
        .with_base_url(format!("http://{}/v1", origin.local_addr()?))
        .connect(rig_reqwest::shared())
        .decisions("synthetic")
        .layer(
            rig_core::driver::StallPolicy::new(Duration::from_millis(500))
                .with_resend_before_output(0),
        );
    let req = DecisionRequest::new(
        "example",
        vec![Question::predicate(Some("p".into()), "which?")],
    );
    let call = model.stream(req)?.finish();
    tokio::pin!(call);
    let mut client = tokio::select! {
        peer=origin.accept()=>peer?.0,
        _=&mut call=>anyhow::bail!("call ended before POST"),
    };
    let read_post = async {
        let mut bytes = Vec::new();
        loop {
            ensure!(bytes.len() < 16384);
            ensure!(client.read_buf(&mut bytes).await? > 0);
            if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                let headers =
                    std::str::from_utf8(bytes.get(..end).context("headers")?)?.to_ascii_lowercase();
                ensure!(headers.starts_with("post /v1/decisions "));
                let len = headers
                    .lines()
                    .find_map(|s| s.strip_prefix("content-length: "))
                    .context("length")?
                    .parse::<usize>()?;
                if bytes.len() == end + 4 + len {
                    break;
                }
            }
        }
        let reply = format!(
            "HTTP/1.1 {code} Error\r\nLocation: http://{}/never\r\nContent-Length: 5000\r\n\r\nsynthetic-canary",
            target.local_addr()?
        );
        client.write_all(reply.as_bytes()).await?;
        Ok::<_, anyhow::Error>(())
    };
    tokio::select! { result=read_post=>result?, _=&mut call=>anyhow::bail!("ended before status") };
    tokio::select! {
        biased;
        _=target.accept()=>anyhow::bail!("redirect followed"),
        _=origin.accept()=>anyhow::bail!("duplicate connection"),
        result=timeout(Duration::from_secs(2),&mut call)=>{
            let error=result.context("blocked waiting for incomplete error body")?.err().context("accepted")?;
            ensure!(error.provider_response_status() == Some(http::StatusCode::from_u16(code)?));
            ensure!(error.provider_request_id().is_none() && error.provider_response_headers().is_none());
            ensure!(error.provider_response().is_some_and(|r| r.body_stalled));
            ensure!(!format!("{error} {error:?}").contains("synthetic-canary"));
        }
    }
    Ok(())
}
#[tokio::test]
async fn unauthorized() -> Result<()> {
    stalled(401).await
}
#[tokio::test]
async fn limited() -> Result<()> {
    stalled(429).await
}
#[tokio::test]
async fn redirect() -> Result<()> {
    stalled(307).await
}
