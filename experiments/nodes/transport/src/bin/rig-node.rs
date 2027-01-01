#[cfg(unix)]
#[path = "rig-node/unix.rs"]
mod unix;

#[cfg(unix)]
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    unix::run().await
}

#[cfg(not(unix))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("rig-node requires Unix private storage and local sockets")
}
