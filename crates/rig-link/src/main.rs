#[cfg(unix)]
fn main() -> anyhow::Result<()> {
    rig_link::run()
}

#[cfg(not(unix))]
fn main() -> std::process::ExitCode {
    eprintln!("rig-link requires Unix domain sockets and Unix file permissions");
    std::process::ExitCode::FAILURE
}
