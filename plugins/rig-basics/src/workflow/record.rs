//! Reserve evidence in dispatch order, independent of how the policy handles join results.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, Weak};

use rig_core::tool::ToolOutput;
use rig_harness::prelude::{ToolExecutionError, ToolResult};
use serde_json::{Value, json};

use super::{AcceptedReport, JoinError, Limits, Request, lock};

#[derive(Clone, Default)]
pub(crate) struct Record(Arc<Mutex<Ledger>>);

#[derive(Debug)]
pub(super) struct Identity(Weak<Mutex<Ledger>>);

#[derive(Default)]
struct Ledger {
    dispatched: HashSet<String>,
    active: usize,
    entries: Vec<(String, Entry)>,
}

enum Entry {
    Pending,
    Accepted { request: String, text: String },
    Missing { kind: &'static str, detail: String },
}

impl Entry {
    fn missing(error: &JoinError) -> Self {
        Self::Missing {
            kind: error.kind(),
            detail: error.to_string(),
        }
    }
}

impl Record {
    pub(super) fn identity(&self) -> Identity {
        Identity(Arc::downgrade(&self.0))
    }

    pub(super) fn owns(&self, report: &AcceptedReport) -> bool {
        Weak::ptr_eq(&self.identity().0, &report.identity.0)
    }

    pub(super) fn reserve(
        &self,
        role: &str,
        limits: Limits,
        request: Result<Request, JoinError>,
    ) -> Result<(usize, Request), JoinError> {
        let mut ledger = lock(&self.0);
        let request = request.and_then(|request| {
            if ledger.dispatched.contains(role) {
                Err(JoinError::DuplicateRole(role.into()))
            } else if ledger.dispatched.len() >= limits.calls {
                Err(JoinError::CallLimit)
            } else if ledger.active >= limits.concurrent {
                Err(JoinError::ConcurrentLimit)
            } else {
                Ok(request)
            }
        });
        let slot = ledger.entries.len();
        let request = request.inspect_err(|error| {
            ledger.entries.push((role.into(), Entry::missing(error)));
        })?;
        ledger.entries.push((role.into(), Entry::Pending));
        ledger.dispatched.insert(role.into());
        ledger.active += 1;
        Ok((slot, request))
    }

    pub(super) fn settle(&self, slot: usize, result: &Result<AcceptedReport, JoinError>) {
        let mut ledger = lock(&self.0);
        ledger.active -= 1;
        if let Some((_, entry)) = ledger.entries.get_mut(slot) {
            *entry = match result {
                Ok(report) => Entry::Accepted {
                    request: report.request().into(),
                    text: report.text().into(),
                },
                Err(error) => Entry::missing(error),
            };
        }
    }

    pub(crate) fn finish(
        self,
        name: Option<&str>,
        result: Result<Value, ToolExecutionError>,
    ) -> ToolResult {
        let mut reports = Vec::new();
        let mut blockers = Vec::new();
        for (role, entry) in &lock(&self.0).entries {
            match entry {
                Entry::Accepted { request, text } => {
                    reports.push(json!({"role":role, "request":request, "text":text}));
                }
                Entry::Missing { kind, detail } => {
                    blockers.push(json!({"role":role, "kind":kind, "detail":detail}));
                }
                Entry::Pending => blockers.push(json!({
                    "role":role, "kind":"abandoned", "detail":"The policy did not await this join to completion"
                })),
            }
        }
        let mut value = json!({
            "output":result.as_ref().ok(), "error":result.as_ref().err().map(ToolExecutionError::message),
            "incomplete":result.is_err() || !blockers.is_empty(), "reports":reports, "blockers":blockers,
        });
        if let (Some(name), Some(fields)) = (name, value.as_object_mut()) {
            fields.insert("workflow".into(), name.into());
        }
        let output = ToolOutput::json(value);
        let error = match result {
            Ok(_) if blockers.is_empty() => return ToolResult::success(output),
            Ok(_) => ToolExecutionError::other("Not all workflow reports were accepted"),
            Err(error) => error,
        };
        ToolResult::failed(error).with_output(output)
    }
}
