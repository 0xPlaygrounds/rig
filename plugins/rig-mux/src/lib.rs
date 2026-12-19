//! The session front for a detached agent. The launcher keeps the session
//! alive while clients come and go. Each attachment reads public conversation
//! facts and submits intents to the ordinary Rig inbox.
//!
//! ```no_run
//! # #[cfg(all(unix,feature="owner"))] {
//! use rig_harness::prelude::*;
//! App::new().add_plugins(rig_mux::OwnerPlugin);
//! # }
//! ```
#![cfg(unix)]

#[cfg(feature = "owner")]
mod owner;
pub mod wire;

#[cfg(feature = "owner")]
use rig_harness::prelude::*;

/// Offers the launcher-managed session front. No listener runs in other fronts.
#[cfg(feature = "owner")]
#[derive(Default)]
pub struct OwnerPlugin;

#[cfg(feature = "owner")]
impl Plugin for OwnerPlugin {
    fn build(&self, app: &mut App) {
        app.add_front(
            Front::new("mux-owner")
                .on_flag("mux-owner", "Serve the session to a Rig client")
                .shows_pickers(),
        );
    }
    fn finish(&self, app: &mut App) {
        if app.runs_front("mux-owner") {
            if wire::compatible() {
                owner::install(app);
            } else {
                app.refuse_run("the new session build is incompatible with its launcher".into());
            }
        }
    }
}
