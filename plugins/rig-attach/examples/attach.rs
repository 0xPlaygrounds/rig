//! `rig attach` without the harness, for driving the client in a PTY:
//! `cargo run -p rig-attach --example attach -- [ID | --new DIR | --list]`.
//! Spawning a session needs `RIG_LAUNCHER` naming the `rig` launcher.

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match rig_attach::run(&args) {
        Ok(out) => {
            println!("{out}");
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("rig attach: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
