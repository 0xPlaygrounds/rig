//! `/update`: reinstalls rig through the launcher's `rig update`, which
//! says the command it runs and builds the agent with the new launcher,
//! then restarts as `/reload` does; the launcher, whose own file was
//! replaced, starts the new one on the same session. `/update cancel`
//! drops a queued update or stops a running one, and `/update now` waits
//! for no work. `/update main` and `/update rc` say which rig to get.

use rig_harness::prelude::*;

use crate::reload::{Channel, Rebuild};

/// `/update`, on the rebuild it shares with `/reload`.
#[derive(Default)]
pub struct UpdatePlugin;

impl Plugin for UpdatePlugin {
    fn build(&self, app: &mut App) {
        app.add_command(
            "update",
            "Reinstall rig with cargo (from crates.io, or the checkout it was installed from), \
             build the agent with it and restart when work finishes; `/update main` gets the \
             repository's main first, `/update rc` the newest release or candidate; `/update now` waits for none, `/update cancel` cancels",
            named.pipe(super::queue),
        );
        app.ensure_plugin(super::RebuildPlugin);
    }
}

/// `/update [main|rc] [now|cancel]`: takes the channel off the words.
fn named(In(mut args): In<CommandArgs>) -> (CommandArgs, Rebuild) {
    let (word, rest) = args
        .args
        .split_once(' ')
        .unwrap_or((args.args.as_str(), ""));
    let channel = match word {
        "main" => Channel::Main,
        "rc" => Channel::Rc,
        _ => return (args, Rebuild::Update(Channel::Installed)),
    };
    args.args = rest.trim().to_owned();
    (args, Rebuild::Update(channel))
}

#[cfg(test)]
mod tests;
