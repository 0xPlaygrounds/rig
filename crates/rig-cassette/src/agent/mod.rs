//! Classic-agent recording identity and effect replay.
//!
//! Install a caller-owned [`EffectLogRecorder`](crate::effect_log::EffectLogRecorder)
//! with [`AgentBuilder::record_to`](rig_agent::AgentBuilder::record_to), then use
//! [`AgentReplayExt::stamp`] on its snapshot or drained log. The agent runtime
//! never owns a concrete log or depends on this crate.
//!
//! ```
//! use rig_cassette::{agent::AgentReplayExt, effect_log::EffectLog};
//!
//! fn stamp(agent: &rig_agent::Agent, log: EffectLog) -> EffectLog {
//!     agent.stamp(log)
//! }
//! ```

use crate::effect_log::EffectLog;
use rig_agent::Agent;
use rig_core::effect::{check_row, diff_rows};
use rig_core::error::{ErrorKind, ErrorReport};

pub mod replay;

/// Recording and replay identity derived from a classic agent's live configuration.
pub trait AgentReplayExt {
    /// The stable hash of the agent's protocol-facing run specification.
    fn run_spec_hash(&self) -> u64;

    /// Stamp this agent's program identity onto a log.
    fn stamp(&self, log: EffectLog) -> EffectLog;

    /// Refuse logs whose identity or required handlers differ from this agent.
    fn check_replayable(&self, log: &EffectLog) -> Result<(), ErrorReport>;
}

impl AgentReplayExt for Agent {
    /// Return the stable run-spec hash, or zero if serialization fails.
    fn run_spec_hash(&self) -> u64 {
        crate::effect_log::stable_hash(&self.run_spec()).unwrap_or_default()
    }

    /// `log` with this agent's program identity in its header: the run-spec
    /// hash, the hook stack and the required row. A host can stamp a log
    /// from any recorder attached to the agent's handlers.
    fn stamp(&self, mut log: EffectLog) -> EffectLog {
        log.header.run_spec = Some(self.run_spec_hash());
        log.header.hooks = self.program_names();
        log.header.required = self.required_row();
        log
    }
    /// Validate the log header, run-spec hash, hook stack and required
    /// handlers against this agent. Return an error for any mismatch.
    fn check_replayable(&self, log: &EffectLog) -> Result<(), ErrorReport> {
        crate::effect_log::EffectLogReplayer::check_header(log)?;
        if let Some(recorded) = log.header.run_spec {
            let mine = self.run_spec_hash();
            if recorded != mine {
                return Err(ErrorReport::new(
                    ErrorKind::Internal,
                    format!(
                        "replay refused: the log was recorded under run spec {recorded:#018x}, this agent runs under {mine:#018x}"
                    ),
                ));
            }
        }
        // Hooks execute again during replay, so their identities must match.
        let mine = self.program_names();
        if log.header.hooks != mine {
            return Err(ErrorReport::new(
                ErrorKind::Internal,
                format!(
                    "replay refused: the log was recorded under the hook stack {:?}, this agent runs under {mine:?}",
                    log.header.hooks
                ),
            ));
        }
        let unavailable = |why: String| {
            ErrorReport::new(
                ErrorKind::HandlerUnavailable,
                format!("replay refused: {why}"),
            )
        };
        for (key, family) in &log.header.signature {
            let served = self
                .handler_descriptor(key)
                .ok_or_else(|| unavailable(format!("nothing serves `{key}`, which the log needs")))?
                .family
                .family();
            if served != *family {
                return Err(unavailable(format!(
                    "`{key}` serves {served} on this bus, the log needs {family}"
                )));
            }
        }
        let mine = self.required_row();
        check_row(&mine, &log.header.handlers).map_err(|gap| {
            unavailable(format!(
                "this agent needs a handler the log never served: {gap}"
            ))
        })?;
        let diffs = diff_rows(&log.header.required, &mine);
        if !diffs.is_empty() {
            let diffs: Vec<String> = diffs.iter().map(ToString::to_string).collect();
            return Err(unavailable(format!(
                "the log was recorded by a program requiring EffectRow({:?}), this agent requires EffectRow({mine:?}): {}",
                log.header.required,
                diffs.join("; ")
            )));
        }
        Ok(())
    }
}
