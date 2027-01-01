//! Loopback relay for the generated-agent terminal test in scripts/nodes-e2e.

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (_, url, _server) = iroh::test_utils::run_relay_server().await?;
    println!("{url}");
    std::future::pending().await
}
