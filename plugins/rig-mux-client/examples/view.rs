#[cfg(target_os = "linux")]
fn main() -> rig_harness::AppExit {
    rig_mux_client::run(|_| {})
}
#[cfg(not(target_os = "linux"))]
fn main() {}
