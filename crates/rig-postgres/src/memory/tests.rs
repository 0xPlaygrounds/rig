use std::io;

use sqlx::PgPool;

use super::PostgresSessionStore;

/// The refusal comes before any query, so the pool never connects and no
/// server is needed.
#[tokio::test]
async fn an_unscoped_store_refuses_to_destroy_the_database() {
    let pool = PgPool::connect_lazy("postgres://nobody@127.0.0.1:1/none");
    assert!(pool.is_ok(), "a lazy pool needs no server");
    let Ok(pool) = pool else { return };
    let store = PostgresSessionStore { prefix: None, pool };
    let refused = store.destroy_async().await;
    assert_eq!(
        refused.map_err(|error| error.kind()),
        Err(io::ErrorKind::InvalidInput)
    );
}
