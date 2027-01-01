use super::*;
use crate::{Grant, Node, Op, Reply, Request, StatusState};
use anyhow::{Result, ensure};
use std::sync::{
    Mutex, PoisonError,
    atomic::{AtomicUsize, Ordering},
};

fn row(node: &str, agent: usize) -> StatusRow {
    StatusRow {
        target: Target {
            node: node.to_owned(),
            session: "s".into(),
            agent: format!("a{agent:03}"),
        },
        title: format!("agent {agent}"),
        state: StatusState::Working,
        through: 1,
        changed_at_ms: 1000,
        tool: Some("list-files".into()),
    }
}

fn query(node: &str) -> StatusRequest {
    StatusRequest {
        node: node.to_owned(),
        session: "s".into(),
        since: None,
        continuation: None,
    }
}

#[tokio::test]
async fn two_windows_take_two_owner_slots_and_never_read_hidden_agents() -> Result<()> {
    let server = Node::loopback().await?;
    let client = Node::loopback().await?;
    let address = server.address();
    let node = server.id();
    let grants = Grants::default();
    let contents: Vec<_> = (0..21).map(|i| row(&node, i)).collect();
    for item in contents.iter().take(20) {
        grants.set(Grant {
            peer: client.id(),
            target: item.target.clone(),
            write: false,
        });
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    let rows = Arc::new(Mutex::new(contents));
    let view = rows.clone();
    let access = grants.clone();
    let task = tokio::spawn(async move {
        server
            .serve_with_status(
                access,
                |_| async { Reply::Rejected(Reject::Busy) },
                move |pending| {
                    count.fetch_add(1, Ordering::Relaxed);
                    let view = view.clone();
                    async move {
                        pending.accept()?;
                        // Deliberately over-return to exercise the transport filter.
                        Ok(view.lock().unwrap_or_else(PoisonError::into_inner).clone())
                    }
                },
            )
            .await;
    });
    let legacy = client.connect(address.clone()).await?;
    let mut request = query(&node);
    ensure!(legacy.status(request.clone()).await.is_err());
    let link = client.connect_status(address).await?;
    let read = Request {
        target: row(&node, 0).target,
        op: Op::Read { after: None },
    };
    ensure!(link.request(read).await? == Reply::Rejected(Reject::Busy));
    let (first, second) = tokio::join!(link.status(request.clone()), link.status(request.clone()));
    ensure!(calls.load(Ordering::Relaxed) == 2);
    for response in [first?, second?] {
        let StatusReply::Page {
            rows,
            revision,
            reset: true,
            next: None,
        } = response
        else {
            anyhow::bail!("expected complete snapshot")
        };
        ensure!(rows == (0..20).map(|i| row(&node, i)).collect::<Vec<_>>());
        request.since = Some(revision);
    }
    {
        let mut view = rows.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hidden) = view.last_mut() {
            hidden.title = "not visible".into();
        }
    }
    let quiet = link.status(request.clone()).await?;
    ensure!(
        matches!(quiet, StatusReply::Page { rows, revision, reset: false, next: None }
        if rows.is_empty() && Some(&revision) == request.since.as_ref())
    );
    let mut done = row(&node, 0);
    done.through = 3;
    done.state = StatusState::Done;
    done.tool = None;
    if let Some(first) = rows
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .first_mut()
    {
        *first = done.clone();
    }
    let delta = link.status(request.clone()).await?;
    ensure!(matches!(delta, StatusReply::Page { rows, reset: false, .. } if rows == vec![done]));
    grants.remove(&client.id(), &row(&node, 0).target);
    let reset = link.status(request).await?;
    ensure!(matches!(reset, StatusReply::Page { rows, reset: true, .. }
        if rows.len() == 19 && rows.iter().all(|r| r.target.agent != "a000")));
    task.abort();
    Ok(())
}

#[test]
fn queued_status_is_scoped_and_cannot_survive_regrant() {
    let grants = Grants::default();
    let target = row("node", 1).target;
    let set = |peer: &str, target| {
        grants.set(Grant {
            peer: peer.into(),
            target,
            write: false,
        });
    };
    set("client", target.clone());
    set("other", row("node", 2).target);
    set(
        "client",
        Target {
            session: "elsewhere".into(),
            ..target.clone()
        },
    );
    let enqueue = || grants.status("client".into(), "node".into(), &query("node"));
    let Ok(queued) = enqueue() else {
        panic!("session not admitted")
    };
    grants.remove("client", &target);
    set("client", target.clone());
    assert!(matches!(queued.accept(), Err(Reject::Denied)));
    assert!(
        matches!(enqueue().and_then(PendingStatus::accept), Ok(scope)
        if scope.peer == "client" && scope.targets == vec![target])
    );
}

#[test]
fn pages_bound_rows_and_encoded_bytes_and_recheck_the_scope() {
    for escaped in [false, true] {
        let mut scans = Scans::default();
        let mut rows: Vec<_> = (0..90).map(|i| row("node", i)).collect();
        if escaped {
            for row in &mut rows {
                row.title = "\u{1}".repeat(256);
            }
        }
        let grant = Arc::new(());
        let mut rights: HashMap<_, _> = rows
            .iter()
            .map(|row| (row.target.clone(), Arc::downgrade(&grant)))
            .collect();
        let mut request = query("node");
        let mut received = Vec::new();
        let mut revision = None;
        let mut continuation = None;
        let frozen = rows.clone();
        for _ in 0..4 {
            let Ok((page, _)) = scans.page(request.clone(), rows.clone(), &rights) else {
                panic!("page refused")
            };
            assert!(serde_json::to_vec(&page).is_ok_and(|bytes| bytes.len() <= MAX_STATUS));
            let StatusReply::Page {
                rows: batch,
                revision: tip,
                reset: true,
                next,
            } = page
            else {
                panic!("missing page")
            };
            assert!(!batch.is_empty() && batch.len() <= MAX_ROWS);
            if let Some(first) = &revision {
                assert_eq!(first, &tip);
            } else {
                assert_eq!(batch.len() == MAX_ROWS, !escaped);
                let mut forged = request.clone();
                forged.continuation = Some(format!("{tip}:1"));
                assert!(matches!(
                    scans.page(forged, rows.clone(), &rights),
                    Err(Reject::Stale)
                ));
                revision = Some(tip);
                continuation = next.clone();
                for row in &mut rows {
                    row.state = StatusState::Stopped;
                }
            }
            received.extend(batch);
            request.continuation = next;
            if request.continuation.is_none() {
                break;
            }
        }
        assert_eq!(received, frozen);
        rights.remove(&row("node", 89).target);
        request.continuation = continuation;
        let response = scans.page(request, rows, &rights);
        assert!(
            matches!(response, Ok((StatusReply::Page { reset: true, revision: tip, .. }, _))
            if Some(&tip) != revision.as_ref())
        );
    }
}
