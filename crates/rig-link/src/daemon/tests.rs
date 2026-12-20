use super::*;

#[tokio::test]
async fn revoke_and_rename_during_dial_invalidates_the_original_alias() -> Result<()> {
    let home = tempfile::tempdir()?;
    let endpoint = || Endpoint::builder(presets::Minimal).relay_mode(RelayMode::Disabled);
    let remote = endpoint().alpns(vec![LINK.to_vec()]).bind().await?;
    let bind = remote
        .bound_sockets()
        .into_iter()
        .find(SocketAddr::is_ipv4)
        .context("missing IPv4 socket")?;
    let addr =
        EndpointAddr::new(remote.id()).with_ip_addr((Ipv4Addr::LOCALHOST, bind.port()).into());
    let mut registry = Registry::default();
    registry.enroll(home.path(), "old", addr.clone())?;
    let local = Arc::new(Daemon {
        dir: home.path().to_owned(),
        name: "local".into(),
        endpoint: endpoint().bind().await?,
        relay: Relay::None,
        registry: Mutex::new(registry),
    });
    let dial = local.connection(Target::Pinned {
        alias: "old".into(),
        id: remote.id().to_string(),
    });
    let rename = async {
        // Pause the handshake after lookup, before admission. The key stays
        // authorized, but not for the alias that initiated this dial.
        let incoming = remote.accept().await.context("endpoint closed")?;
        {
            let mut registry = local.registry.lock().await;
            registry.revoke(home.path(), "old")?;
            registry.enroll(home.path(), "new", addr)?;
        }
        Ok::<_, anyhow::Error>(incoming.await?)
    };
    let (result, connection) = timeout(HANDSHAKE, async { tokio::join!(dial, rename) }).await?;
    let _connection = connection?;
    ensure!(result.is_err(), "admitted a revoked alias");
    Ok(())
}
