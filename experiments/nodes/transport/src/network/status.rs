use super::{Grants, MAX_STATUS};
use crate::{Reject, StatusReply, StatusRequest, StatusRow, StatusScope, Target};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Weak},
};
use uuid::Uuid;

#[cfg(test)]
mod tests;

const MAX_TARGETS: usize = 1024;
const MAX_SCANS: usize = 4;
const MAX_ROWS: usize = 64;
const JS_INTEGER: u64 = (1 << 53) - 1;

/// One session read. Forward intact and accept once at owner dequeue.
pub struct PendingStatus {
    scope: StatusScope,
    pub(super) rights: Arc<HashMap<Target, Weak<()>>>,
}

impl PendingStatus {
    pub fn session(&self) -> &str {
        &self.scope.session
    }

    /// Only return rows also authorized by the owner's current session grants.
    pub fn accept(self) -> Result<StatusScope, Reject> {
        if self.rights.values().any(|right| right.strong_count() == 0) {
            return Err(Reject::Denied);
        }
        Ok(self.scope)
    }
}

impl Grants {
    pub(super) fn status(
        &self,
        peer: String,
        owner: String,
        request: &StatusRequest,
    ) -> Result<PendingStatus, Reject> {
        if request.node != owner {
            return Err(Reject::Denied);
        }
        if request.session.len() > 128
            || request.since.as_ref().is_some_and(|s| s.len() > 64)
            || request.continuation.as_ref().is_some_and(|s| s.len() > 64)
        {
            return Err(Reject::Invalid);
        }
        let peers = self.peers();
        let agents = peers
            .get(&peer)
            .and_then(|sessions| sessions.get(&(owner.clone(), request.session.clone())))
            .ok_or(Reject::Denied)?;
        if agents.len() > MAX_TARGETS {
            return Err(Reject::Busy);
        }
        let mut rights = HashMap::with_capacity(agents.len());
        for (agent, access) in agents {
            if agent.len() > 128 {
                return Err(Reject::Invalid);
            }
            let target = Target {
                node: owner.clone(),
                session: request.session.clone(),
                agent: agent.clone(),
            };
            rights.insert(target, Arc::downgrade(&access.read));
        }
        drop(peers);
        Ok(PendingStatus {
            scope: StatusScope {
                peer,
                node: owner,
                session: request.session.clone(),
                targets: rights.keys().cloned().collect(),
            },
            rights: Arc::new(rights),
        })
    }
}

struct Scan {
    revision: String,
    since: Option<String>,
    reset: bool,
    rows: Vec<StatusRow>,
    changed: Vec<bool>,
    boundaries: HashMap<String, usize>,
    rights: Vec<Weak<()>>,
}

impl Scan {
    fn same_scope(&self, rows: &[StatusRow]) -> bool {
        self.rights.iter().all(|right| right.strong_count() != 0)
            && self
                .rows
                .iter()
                .map(|row| &row.target)
                .eq(rows.iter().map(|row| &row.target))
    }

    fn page(&mut self, offset: usize) -> Result<StatusReply, Reject> {
        let mut rows = Vec::new();
        let mut next = None;
        // Reserve the JSON envelope, UUIDs and continuation offset.
        let mut bytes = 256;
        for (i, (row, changed)) in self.rows.iter().zip(&self.changed).enumerate().skip(offset) {
            if !changed {
                continue;
            }
            bytes += serde_json::to_vec(row).map_err(|_| Reject::Invalid)?.len() + 1;
            if rows.len() == MAX_ROWS || bytes > MAX_STATUS {
                let token = format!("{}:{i}", self.revision);
                self.boundaries.insert(token.clone(), i);
                next = Some(token);
                break;
            }
            rows.push(row.clone());
        }
        Ok(StatusReply::Page {
            rows,
            revision: self.revision.clone(),
            reset: self.reset,
            next,
        })
    }
}

/// Revisions are local to one authenticated connection. A missing base causes
/// a reset. An evicted or unauthorized continuation cannot change snapshots.
#[derive(Default)]
pub(super) struct Scans(VecDeque<Scan>);

impl Scans {
    pub(super) fn page(
        &mut self,
        request: StatusRequest,
        mut rows: Vec<StatusRow>,
        allowed: &HashMap<Target, Weak<()>>,
    ) -> Result<(StatusReply, Vec<Weak<()>>), Reject> {
        rows.retain(|row| allowed.contains_key(&row.target));
        if rows.is_empty() {
            return Err(Reject::Denied);
        }
        if rows.len() > MAX_TARGETS || rows.iter().any(|row| !valid(row)) {
            return Err(Reject::Invalid);
        }
        rows.sort_unstable_by(|a, b| a.target.agent.cmp(&b.target.agent));
        if !rows.is_sorted_by(|a, b| a.target.agent < b.target.agent) {
            return Err(Reject::Invalid);
        }
        let rights: Vec<_> = rows
            .iter()
            .filter_map(|row| allowed.get(&row.target).cloned())
            .collect();
        if let Some(next) = &request.continuation {
            let scan = self
                .0
                .iter_mut()
                .find(|scan| scan.boundaries.contains_key(next) && scan.since == request.since)
                .ok_or(Reject::Stale)?;
            if scan.same_scope(&rows) {
                let offset = *scan.boundaries.get(next).ok_or(Reject::Stale)?;
                return Ok((scan.page(offset)?, rights));
            }
        }
        let base = self.0.iter().find(|scan| {
            request.continuation.is_none()
                && request.since.as_ref() == Some(&scan.revision)
                && scan.same_scope(&rows)
        });
        if let Some(scan) = base
            && scan.rows == rows
        {
            return Ok((
                StatusReply::Page {
                    rows: vec![],
                    revision: scan.revision.clone(),
                    reset: false,
                    next: None,
                },
                rights,
            ));
        }
        let changed = match base {
            None => vec![true; rows.len()],
            Some(scan) => rows.iter().zip(&scan.rows).map(|(a, b)| a != b).collect(),
        };
        let mut scan = Scan {
            revision: Uuid::new_v4().to_string(),
            since: request.since,
            reset: base.is_none(),
            rows,
            changed,
            boundaries: HashMap::new(),
            rights: rights.clone(),
        };
        let reply = scan.page(0)?;
        if self.0.len() == MAX_SCANS {
            self.0.pop_front();
        }
        self.0.push_back(scan);
        Ok((reply, rights))
    }
}

fn valid(row: &StatusRow) -> bool {
    row.target.node.len() <= 128
        && row.target.session.len() <= 128
        && row.target.agent.len() <= 128
        && row.title.len() <= 256
        && row.tool.as_ref().is_none_or(|tool| {
            !tool.is_empty()
                && tool.len() <= 128
                && tool
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_-.:/".contains(&b))
        })
        && row.through <= JS_INTEGER
        && row.changed_at_ms <= JS_INTEGER
}
