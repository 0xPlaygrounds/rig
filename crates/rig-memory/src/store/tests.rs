use std::sync::Arc;

use super::{AsyncStore, Files, MemoryStore, Store};

#[test]
fn unpolled_async_futures_execute_sync_store_eagerly() {
    let inner = MemoryStore::default();
    let shared: Arc<dyn Store> = Arc::new(inner.clone());
    let boxed: Box<dyn Store> = Box::new(inner.clone());

    drop(shared.append_log_async("main", 0, b"a\n"));
    drop(boxed.append_log_async("main", 2, b"b\n"));
    drop(shared.write_file_async("notes/a", b"ok"));

    assert_eq!(inner.read_log("main").unwrap(), b"a\nb\n");
    assert_eq!(inner.read_file("notes/a").unwrap(), b"ok");
}
