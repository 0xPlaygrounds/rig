use std::path::PathBuf;

use rig_memory::conformance::{Violation, check_store};
use tokio_rusqlite::Connection;

use super::SqliteSessionStore;

fn failed(check: &'static str) -> impl Fn(std::io::Error) -> Violation {
    move |error| Violation {
        check,
        detail: error.to_string(),
    }
}

async fn open(path: &PathBuf) -> Result<SqliteSessionStore, Violation> {
    let conn = Connection::open(path)
        .await
        .map_err(|error| failed("the database opens")(std::io::Error::other(error)))?;
    SqliteSessionStore::open(conn)
        .await
        .map_err(failed("the store makes its tables"))
}

/// Two connections to one database file, as two processes hold.
#[tokio::test]
async fn sqlite_session_store_keeps_the_contract() -> Result<(), Violation> {
    let path = std::env::temp_dir().join(format!("rig-sqlite-memory-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let checked = check_store(&open(&path).await?, &open(&path).await?).await;
    let reopened = open(&path).await;
    let _ = std::fs::remove_file(&path);
    checked?;
    reopened.map(drop)
}

/// Scoped sessions keep the contract, isolate sibling prefixes (`s1` vs `s10`)
/// and LIKE metacharacters (`s_1` vs `s%1`), hide from unscoped listings, and
/// reject invalid or NUL session ids.
#[tokio::test]
async fn sqlite_scoped_sessions_keep_the_contract_and_isolation() -> Result<(), Violation> {
    use rig_memory::AsyncStore;

    let path = std::env::temp_dir().join(format!("rig-sqlite-scoped-{}.db", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let a = open(&path).await?;
    let b = open(&path).await?;

    let s1_a = a.session("s1").map_err(failed("scope s1"))?;
    let s1_b = b.session("s1").map_err(failed("scope s1"))?;
    check_store(&s1_a, &s1_b).await?;

    let s10 = a.session("s10").map_err(failed("scope s10"))?;
    let s_under = a.session("s_1").map_err(failed("scope s_1"))?;
    let s_pct = a.session("s%1").map_err(failed("scope s%1"))?;

    s10.append_log_async("only_s10", 0, b"10\n")
        .await
        .map_err(|e| failed("s10 log")(e.into()))?;
    s_under
        .write_file_async("f", b"under")
        .await
        .map_err(failed("s_1 file"))?;
    s_pct
        .write_file_async("f", b"pct")
        .await
        .map_err(failed("s%1 file"))?;

    let check = |ok: bool, check: &'static str| {
        if ok {
            Ok(())
        } else {
            Err(Violation {
                check,
                detail: check.to_owned(),
            })
        }
    };
    check(
        !s1_a
            .logs_async()
            .await
            .map_err(failed("s1 logs"))?
            .contains(&"only_s10".to_owned()),
        "s1 must not see s10 logs",
    )?;
    check(
        !a.logs_async()
            .await
            .map_err(failed("unscoped logs"))?
            .contains(&"only_s10".to_owned()),
        "unscoped must not see scoped logs",
    )?;
    check(
        a.files_async()
            .await
            .map_err(failed("unscoped files"))?
            .is_empty(),
        "unscoped must not see scoped files",
    )?;
    check(
        s_under
            .read_file_async("f")
            .await
            .map_err(failed("read s_1"))?
            == b"under",
        "s_1 must read its own file",
    )?;
    check(
        s_pct
            .read_file_async("f")
            .await
            .map_err(failed("read s%1"))?
            == b"pct",
        "s%1 must read its own file",
    )?;
    check(a.session("a\0b").is_err(), "NUL session id rejected")?;
    check(a.session("a/b").is_err(), "slash session id rejected")?;

    let _ = std::fs::remove_file(&path);
    Ok(())
}
