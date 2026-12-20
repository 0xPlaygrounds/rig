//! Entry point for the `rig-hold` binary.

use std::process::ExitCode;

fn main() -> ExitCode {
    rig_hold::cli::main()
}
