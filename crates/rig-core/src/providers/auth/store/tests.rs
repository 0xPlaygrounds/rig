use super::{MemoryTokenStore, StoreError, TokenStore, load_record, save_record};
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn store_failure_keeps_the_backend_box_through_auth() -> anyhow::Result<()> {
    use crate::providers::auth::AuthError;
    use std::error::Error;

    #[derive(Debug, thiserror::Error)]
    #[error("vault unavailable")]
    struct Failure(&'static str);

    let cause = Box::new(Failure("synthetic-secret"));
    let address = std::ptr::from_ref(cause.as_ref());
    #[cfg(not(target_family = "wasm"))]
    let erased: Box<dyn Error + Send + Sync> = cause;
    #[cfg(target_family = "wasm")]
    let erased: Box<dyn Error> = cause;
    let error = StoreError::new(erased);
    anyhow::ensure!(error.downcast_ref::<Failure>().is_some());
    anyhow::ensure!(!format!("{error:?}").contains("synthetic-secret"));
    let auth = AuthError::from(error);
    anyhow::ensure!(auth.to_string().contains("vault unavailable"));
    anyhow::ensure!(!format!("{auth:?}").contains("synthetic-secret"));
    anyhow::ensure!(auth.source().is_some_and(|s| s.is::<Failure>()));
    let AuthError::Store(error) = auth else {
        anyhow::bail!("expected a store failure");
    };
    let cause = error
        .into_inner()
        .downcast::<Failure>()
        .map_err(|_| anyhow::anyhow!("lost the stored failure type"))?;
    anyhow::ensure!(std::ptr::eq(address, cause.as_ref()));
    anyhow::ensure!(cause.0 == "synthetic-secret");
    Ok(())
}

async fn round_trips(store: &dyn TokenStore) -> anyhow::Result<()> {
    anyhow::ensure!(store.load("chatgpt").await?.is_none());
    store.save("chatgpt", "{\"a\":1}").await?;
    store.save("chatgpt", "{\"a\":2}").await?;
    let kept = store.load("chatgpt").await?;
    anyhow::ensure!(kept.as_deref() == Some("{\"a\":2}"), "kept {kept:?}");
    anyhow::ensure!(store.load("copilot").await?.is_none());
    store.delete("chatgpt").await?;
    store.delete("chatgpt").await?;
    anyhow::ensure!(store.load("chatgpt").await?.is_none());
    Ok(())
}

async fn refusal(store: &super::FileTokenStore) -> anyhow::Result<StoreError> {
    match store.load("chatgpt").await {
        Ok(record) => Err(anyhow::anyhow!(
            "loaded {:?} bytes",
            record.map(|r| r.len())
        )),
        Err(error) => Ok(error),
    }
}

#[tokio::test]
async fn memory_and_file_stores_round_trip_and_redact_debug() -> anyhow::Result<()> {
    let mem = MemoryTokenStore::default();
    round_trips(&mem).await?;
    mem.save("chatgpt", "synthetic-secret").await?;
    anyhow::ensure!(!format!("{mem:?}").contains("synthetic-secret"));

    let dir = assert_fs::TempDir::new()?;
    round_trips(&super::FileTokenStore::new(dir.path().join("auth"))).await?;

    let store = Arc::new(MemoryTokenStore::default());
    let shared: Arc<dyn TokenStore> = store.clone();
    let record = BTreeMap::from([("access_token", "synthetic")]);
    save_record(&shared, "chatgpt", &record).await?;
    let text = store.load("chatgpt").await?.unwrap_or_default();
    anyhow::ensure!(
        serde_json::from_str::<BTreeMap<String, String>>(&text)?
            == BTreeMap::from([("access_token".to_owned(), "synthetic".to_owned())])
    );
    let loaded: BTreeMap<String, String> = load_record(&shared, "chatgpt").await?;
    anyhow::ensure!(loaded.get("access_token").map(String::as_str) == Some("synthetic"));
    let missing: BTreeMap<String, String> = load_record(&shared, "copilot").await?;
    anyhow::ensure!(missing.is_empty());
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn file_store_unix_permissions_replacement_narrowing_and_symlinks() -> anyhow::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let mode = |p: &std::path::Path| -> anyhow::Result<u32> {
        Ok(std::fs::metadata(p)?.permissions().mode() & 0o777)
    };

    let dir = assert_fs::TempDir::new()?;
    let auth_dir = dir.path().join("auth");
    let store = super::FileTokenStore::new(&auth_dir);
    store.save("chatgpt", "{\"a\":1}").await?;
    let path = store.path("chatgpt");
    anyhow::ensure!(path == auth_dir.join("chatgpt.json"));
    anyhow::ensure!(mode(&path)? == 0o600);
    anyhow::ensure!(mode(&auth_dir)? == 0o700);

    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))?;
    store.save("chatgpt", "{\"a\":2}").await?;
    anyhow::ensure!(std::fs::read_to_string(&path)? == "{\"a\":2}");
    anyhow::ensure!(mode(&path)? == 0o600);
    let names: Vec<String> = std::fs::read_dir(&auth_dir)?
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    anyhow::ensure!(names == ["chatgpt.json"], "{names:?}");

    let dir = assert_fs::TempDir::new()?;
    let store = super::FileTokenStore::new(dir.path());
    let path = store.path("chatgpt");
    std::fs::write(&path, "{\"a\":1}")?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644))?;
    let loaded = store.load("chatgpt").await?;
    anyhow::ensure!(loaded.as_deref() == Some("{\"a\":1}"), "loaded {loaded:?}");
    anyhow::ensure!(mode(&path)? == 0o600);

    let dir = assert_fs::TempDir::new()?;
    let store = super::FileTokenStore::new(dir.path());
    let target = dir.path().join("elsewhere.json");
    std::fs::write(&target, "{\"a\":1}")?;
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o644))?;
    let path = store.path("chatgpt");
    std::os::unix::fs::symlink(&target, &path)?;
    let error = refusal(&store).await?;
    anyhow::ensure!(
        matches!(
            error.downcast_ref::<super::FileStoreError>(),
            Some(super::FileStoreError::NotAFile { path: named }) if *named == path
        ),
        "{error:?}"
    );
    anyhow::ensure!(error.to_string().contains(&path.display().to_string()));
    anyhow::ensure!(mode(&target)? == 0o644);
    Ok(())
}

#[tokio::test]
async fn file_store_refuses_files_over_64_kib() -> anyhow::Result<()> {
    for contents in ["x".repeat(70 * 1024), format!("{}é", "x".repeat(65_536))] {
        let dir = assert_fs::TempDir::new()?;
        let store = super::FileTokenStore::new(dir.path());
        let path = store.path("chatgpt");
        std::fs::write(&path, contents)?;
        let error = refusal(&store).await?;
        anyhow::ensure!(
            matches!(
                error.downcast_ref::<super::FileStoreError>(),
                Some(super::FileStoreError::TooLarge { path: named, limit: 65_536 }) if *named == path
            ),
            "{error:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn file_store_locks_wait_and_report_busy_when_timeout_expires() -> anyhow::Result<()> {
    let dir = assert_fs::TempDir::new()?;
    let store = super::FileTokenStore::new(dir.path().join("auth"));
    let other = super::FileTokenStore::new(dir.path().join("auth"));
    let held = store.lock("chatgpt").await?;
    let mut waiting = other.lock("chatgpt");
    let early = tokio::time::timeout(std::time::Duration::from_millis(200), &mut waiting).await;
    anyhow::ensure!(early.is_err(), "the second lock did not wait");
    drop(held);
    let taken = tokio::time::timeout(std::time::Duration::from_secs(5), waiting).await;
    anyhow::ensure!(matches!(taken, Ok(Ok(_))), "the second lock was not taken");

    let dir = assert_fs::TempDir::new()?;
    let store = super::FileTokenStore::new(dir.path());
    let _held = store.lock("chatgpt").await?;
    let wait = std::time::Duration::from_millis(100);
    let error = match store.clone().with_lock_wait(wait).lock("chatgpt").await {
        Ok(_) => anyhow::bail!("a held lock was taken twice"),
        Err(error) => error,
    };
    let path = dir.path().join("chatgpt.lock");
    anyhow::ensure!(
        matches!(
            error.downcast_ref::<super::FileStoreError>(),
            Some(super::FileStoreError::Busy { path: named, waited }) if *named == path && *waited == wait
        ),
        "{error:?}"
    );

    let refused = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        store
            .clone()
            .with_lock_wait(std::time::Duration::ZERO)
            .lock("chatgpt"),
    )
    .await;
    anyhow::ensure!(
        matches!(&refused, Ok(Err(e)) if matches!(e.downcast_ref::<super::FileStoreError>(), Some(super::FileStoreError::Busy { .. }))),
        "{refused:?}"
    );
    Ok(())
}
