//! The fox as a program of its own, for the node whose home is `RIG_HOME`.

#[cfg(target_os = "linux")]
fn main() -> rig_harness::prelude::AppExit {
    // A trial, and for no desktop of a person.
    if std::env::var_os("GITHUB_ACTIONS").is_none() {
        eprintln!("CI only");
        return rig_harness::prelude::AppExit::error();
    }
    if std::env::args().nth(1).as_deref() == Some("hand") {
        if let Err(why) = rig_computer_use::companion::hand() {
            eprintln!("{why}");
            return rig_harness::prelude::AppExit::error();
        }
        return rig_harness::prelude::AppExit::Success;
    }
    let home = std::env::var_os("RIG_HOME").unwrap_or_default();
    let ended = rig_computer_use::companion::run(std::path::Path::new(&home));
    ended.unwrap_or_else(|| {
        eprintln!("no desktop, or no graphics card, to draw her");
        rig_harness::prelude::AppExit::error()
    })
}

#[cfg(not(target_os = "linux"))]
fn main() {}
