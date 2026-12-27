//! Small plugins for the rig agent, one per module, each showing one way to
//! extend it: a rule at Gate that asks the user, a result held and changed at
//! Review, a replaced default. They use only what a plugin in
//! another repository can. Copy a module to start from it; the plugin guide,
//! `crates/rig-harness/PLUGINS.md`, says what each part is for.

pub mod check_writes;
pub mod confirm_shell;
pub mod keep_last_compaction;

#[cfg(test)]
mod test_run;
