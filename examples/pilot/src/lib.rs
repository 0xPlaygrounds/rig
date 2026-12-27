//! The pilot plugins, one per module, each tested from outside through the
//! kit alone (`KIT.md`). A builder writes only the files of its own module.

pub mod p01_auto_continue;
pub mod p02_steer_and_queue;
pub mod p03_issue_references;
pub mod p04_leftover_detector;
pub mod p05_format_on_write;
pub mod p06_plugin_profiler;
pub mod p07_context_inspector;
pub mod p08_approval_batching;
pub mod p09_crash_resume;
pub mod p10_session_replay;
pub mod p11_duplicate_calls;
pub mod p12_atomic_edits;
pub mod p13_check_in;
pub mod p14_bounded_scout;
pub mod p15_wait_for_file;
pub mod p16_escalate_on_doubt;
pub mod p17_search_party;
pub mod p18_send_to_background;
pub mod p19_try_both;
pub mod p20_scripted_answers;

#[cfg(test)]
mod kit;
