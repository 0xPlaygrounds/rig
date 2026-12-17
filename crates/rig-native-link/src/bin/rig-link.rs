//! Host-side gateway control. See `rig-link --help`.

#[tokio::main]
async fn main() -> std::process::ExitCode {
    match rig_native_link::cli(std::env::args().skip(1).collect()).await {
        Ok(output) => {
            if !output.is_empty() {
                println!("{output}");
            }
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("rig-link: {e}");
            std::process::ExitCode::from(2)
        }
    }
}
