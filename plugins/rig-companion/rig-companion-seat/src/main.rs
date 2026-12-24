//! `rig-companion-seat`: see the library's documentation.

use rig_companion_seat::seat::{Config, Doors, run};

fn main() -> std::process::ExitCode {
    match Config::parse(std::env::args().skip(1)) {
        Ok(config) => run(config, Doors::default()).into(),
        Err(why) => {
            eprintln!("rig-companion-seat: {why}\nusage: rig-companion-seat [--live] [--wayland-socket PATH] [--metadata-fixture PATH]");
            2.into()
        }
    }
}
