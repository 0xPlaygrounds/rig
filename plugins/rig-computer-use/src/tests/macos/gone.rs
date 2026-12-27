//! How long Rig stays once its terminal is gone.

use std::fs;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

use rig_harness_test_support::scratch_dir;

use super::super::agent::{camera, fox, keep};
use super::super::until;
use super::{SCREEN, in_a_terminal, line};
use crate::screen::lock;
use crate::system::Host;

fn sh(line: &str) -> String {
    let ran = Command::new("/bin/sh").args(["-c", line]).output();
    ran.map(|ran| {
        String::from_utf8_lossy(&[ran.stdout, ran.stderr].concat())
            .trim()
            .to_owned()
    })
    .unwrap_or_default()
}

/// Until the process `pid` is gone. Samples it when it is slow, and ends it after a minute.
pub fn goes(pid: &str, name: &str) -> Duration {
    let begun = Instant::now();
    let mut sampled = 0;
    let seen = std::env::var("RIG_DESKTOP_SEEN").unwrap_or_default();
    loop {
        let state = sh(&format!("ps -o stat= -p {pid}"));
        let took = begun.elapsed();
        if state.is_empty() {
            return took;
        }
        if took.as_secs() >= [3, 10, 30, 100][sampled] {
            sampled += 1;
            println!(
                "SLOW {name}: {took:.1?}, state {state}, {}",
                sh(&format!(
                    "ps -M -p {pid} | head -40; lsof -p {pid} | grep -i tty"
                ))
            );
            sh(&format!(
                "sample {pid} 2 -file '{seen}/{name}-{sampled}.sample.txt'"
            ));
            keep(&format!("{name}-{sampled}.png"), &camera(&Host));
        }
        if took > Duration::from_secs(60) {
            sh(&format!("kill -9 {pid}"));
        }
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn a_terminal_goes() {
    if std::env::var_os("RIG_GONE").is_none() {
        return;
    }
    let _screen = lock(&SCREEN);
    for round in 0..80_u64 {
        let how =
            ["script killed", "script killed", "hangup", "window closed"][(round / 2 % 4) as usize];
        let hers = round % 2 == 0;
        let name = format!(
            "{round:02}-{}-{}",
            how.replace(' ', "-"),
            if hers { "fox" } else { "alone" }
        );
        let scratch = scratch_dir("gone");
        let told = scratch.join("told");
        let mut keeps = vec![format!("RIG_FOX_TOLD={}", told.display())];
        keeps.extend((!hers).then(|| "RIG_NO_FOX=1".to_owned()));
        let mut rig = None;
        if how == "window closed" {
            let file = scratch.join("start.command");
            assert!(
                fs::write(
                    &file,
                    format!("#!/bin/sh\n{}\n", line(&scratch, &keeps, ""))
                )
                .is_ok()
            );
            println!(
                "{}",
                sh(&format!(
                    "chmod +x '{0}'; open -a Terminal '{0}'",
                    file.display()
                ))
            );
        } else {
            rig = in_a_terminal(&scratch, &keeps, "");
        }
        for _ in 0..300 {
            if told.exists() && (!hers || fox(&camera(&Host)).is_some()) {
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        let pid = sh("pgrep -x fox");
        if !told.exists() || pid.is_empty() || pid.contains('\n') {
            println!("NOT STARTED {name}: {pid:?}");
            keep(&format!("{name}-not-started.png"), &camera(&Host));
            sh("killall -9 fox");
            continue;
        }
        // At another moment between two frames each time.
        thread::sleep(Duration::from_millis(1000 + round * 137 % 1000));
        let mut said = String::new();
        match how {
            "script killed" => drop(rig.take()),
            "hangup" => said = sh(&format!("kill -HUP {pid}")),
            _ => {
                said = sh(
                    "osascript -e 'tell application \"Terminal\" to close every window saving no'",
                )
            }
        }
        let took = goes(&pid, &name);
        if hers {
            until("her to go", || fox(&camera(&Host)).is_none().then_some(()));
        }
        println!("GONE {name}: {} ms {said}", took.as_millis());
        drop(rig);
        fs::remove_dir_all(&scratch).ok();
    }
}
