use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::{DeviceCodeHandler, FileTokenStore, MemoryTokenStore, StoreError, TokenStore};
use crate::wasm_compat::WasmBoxedFuture;

/// A read-only store whose loads answer in turn from a queue.
pub(crate) struct SequenceStore(Mutex<VecDeque<Option<String>>>);

impl SequenceStore {
    pub(crate) fn new(items: impl IntoIterator<Item = Option<String>>) -> Self {
        Self(Mutex::new(items.into_iter().collect()))
    }

    pub(crate) fn read_only() -> Self {
        Self(Mutex::default())
    }
}

impl TokenStore for SequenceStore {
    fn load<'a>(&'a self, _: &'a str) -> WasmBoxedFuture<'a, Result<Option<String>, StoreError>> {
        let next = self
            .0
            .lock()
            .ok()
            .and_then(|mut turns| turns.pop_front())
            .flatten();
        Box::pin(async move { Ok(next) })
    }

    fn save<'a>(&'a self, _: &'a str, _: &'a str) -> WasmBoxedFuture<'a, Result<(), StoreError>> {
        Box::pin(async { Err(StoreError::new("the vault is read-only")) })
    }

    fn delete<'a>(&'a self, _: &'a str) -> WasmBoxedFuture<'a, Result<(), StoreError>> {
        Box::pin(async { Err(StoreError::new("the vault is read-only")) })
    }
}

/// A store whose operations all fail with one error message.
pub(crate) struct FailingStore(pub(crate) &'static str);

impl TokenStore for FailingStore {
    fn load<'a>(&'a self, _: &'a str) -> WasmBoxedFuture<'a, Result<Option<String>, StoreError>> {
        let msg = self.0;
        Box::pin(async move { Err(StoreError::new(msg)) })
    }

    fn save<'a>(&'a self, _: &'a str, _: &'a str) -> WasmBoxedFuture<'a, Result<(), StoreError>> {
        let msg = self.0;
        Box::pin(async move { Err(StoreError::new(msg)) })
    }

    fn delete<'a>(&'a self, _: &'a str) -> WasmBoxedFuture<'a, Result<(), StoreError>> {
        let msg = self.0;
        Box::pin(async move { Err(StoreError::new(msg)) })
    }
}

pub(crate) async fn seed_record(
    store: &MemoryTokenStore,
    key: &str,
    record: &serde_json::Value,
) -> anyhow::Result<()> {
    store.save(key, &record.to_string()).await?;
    Ok(())
}

pub(crate) async fn read_record(
    store: &MemoryTokenStore,
    key: &str,
) -> anyhow::Result<serde_json::Value> {
    let text = store.load(key).await?.unwrap_or_default();
    Ok(serde_json::from_str(&text)?)
}

pub(crate) fn counting_device_handler() -> (DeviceCodeHandler, Arc<AtomicUsize>) {
    let shown = Arc::new(AtomicUsize::new(0));
    let count = shown.clone();
    let handler = DeviceCodeHandler::new(move |_| {
        count.fetch_add(1, Ordering::SeqCst);
    });
    (handler, shown)
}

/// Assert that another process can acquire the lock on `key` while `flow` waits.
pub(crate) async fn assert_lock_free_while<F, T, E>(
    store: &FileTokenStore,
    key: &str,
    flow: F,
) -> anyhow::Result<()>
where
    F: Future<Output = Result<T, E>>,
    E: std::fmt::Debug,
{
    let other_process = store.clone().with_lock_wait(Duration::from_millis(200));
    tokio::select! {
        ended = flow => anyhow::bail!("the flow ended early: {:?}", ended.map(|_| ())),
        lock = async {
            tokio::time::sleep(Duration::from_millis(1500)).await;
            other_process.lock(key).await
        } => {
            if let Err(error) = lock {
                anyhow::bail!("lock refused while the device flow waits for the user: {error}");
            }
        }
    }
    Ok(())
}
