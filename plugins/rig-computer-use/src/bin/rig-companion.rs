//! The fox as a program of its own, for the agents of this person's node. `RIG_HOME` is
//! the home of that node.

#[cfg(target_os = "linux")]
fn main() -> rig_harness::prelude::AppExit {
    use rig_harness::prelude::AppExit;
    #[cfg(feature = "companion-trial")]
    if std::env::args().nth(1).as_deref() == Some("hand") {
        return match rig_computer_use::companion::hand() {
            Ok(()) => AppExit::Success,
            Err(why) => {
                eprintln!("{why}");
                AppExit::error()
            }
        };
    }
    let home = rig_harness::harness_protocol::Home::from_env();
    rig_computer_use::companion::run(&home).unwrap_or_else(|| {
        eprintln!("rig-companion: there is no desktop here that can show the fox");
        AppExit::error()
    })
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("rig-companion: only Linux has it yet");
}
