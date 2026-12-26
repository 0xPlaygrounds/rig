//! Entry point for the `rig-hold` binary.

use std::process::ExitCode;

fn main() -> ExitCode {
    rig_workspaces::hold::cli::main()
}
