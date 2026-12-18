#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::panic_in_result_fn
)]

use super::*;
use std::time::Instant;

fn dirs(name: &str) -> Vec<String> {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(format!("native-host-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    vec![
        "--sessions".into(),
        root.join("sessions").display().to_string(),
        "--link".into(),
        root.join("link").display().to_string(),
    ]
}

fn wait(run: &HostRun) -> Result<String, String> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(result) = run.try_finish() {
            return result;
        }
        assert!(Instant::now() < deadline, "rig host did not finish");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn commands_finish_with_their_output() {
    let mut args = dirs("cmd");
    args.push("init".into());
    let key = wait(&HostRun::spawn(args.clone()).unwrap()).unwrap();
    args.pop();
    args.push("id".into());
    assert_eq!(wait(&HostRun::spawn(args.clone()).unwrap()).unwrap(), key);
    args.pop();
    args.push("status".into());
    let st = wait(&HostRun::spawn(args.clone()).unwrap()).unwrap();
    assert!(st.contains("status: stopped"));
    assert!(st.contains(&key));
    args.pop();
    args.push("bogus".into());
    assert!(wait(&HostRun::spawn(args).unwrap()).is_err());
}

#[test]
fn serve_and_start_refuse_without_owner_plugin() {
    let mut args = dirs("no-owner");
    args.push("serve".into());
    let err = wait(&HostRun::spawn_checked(args.clone(), false).unwrap()).unwrap_err();
    assert!(err.contains("rig_owner::OwnerPlugin"), "{err}");

    args.pop();
    args.push("start".into());
    let err = wait(&HostRun::spawn_checked(args, false).unwrap()).unwrap_err();
    assert!(err.contains("rig_owner::OwnerPlugin"), "{err}");
}

#[test]
fn dropping_a_serving_run_stops_it() {
    let mut args = dirs("serve");
    args.extend(["serve".into(), "--bind".into(), "127.0.0.1:0".into()]);
    let run = HostRun::spawn(args).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    assert!(run.try_finish().is_none(), "serve runs until stopped");
    let started = Instant::now();
    drop(run);
    assert!(started.elapsed() < Duration::from_secs(5));
}
