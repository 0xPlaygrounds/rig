//! The runners of scenarios from a file, on the public ones.

use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use rig_nodes_conformance::files::{Chosen, asks, public, read};
use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{Evidence, Pace, Scenario, World, play, stories};

/// Files in a folder of their own: the public stories as the command writes them,
/// and the same with one more that asks.
fn files(name: &str) -> (PathBuf, PathBuf) {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let (file, asking) = (folder.join("public.json"), folder.join("asking.json"));
    let write = || -> io::Result<bool> {
        std::fs::create_dir_all(&folder)?;
        let mut all = public();
        all.push(stories::acceptance());
        std::fs::write(&asking, serde_json::to_vec(&all)?)?;
        let mut command = Command::new(env!("CARGO_BIN_EXE_story"));
        Ok(command.arg("public").arg(&file).output()?.status.success())
    };
    let wrote = write();
    assert!(matches!(wrote, Ok(true)), "{wrote:?}");
    (file, asking)
}

fn chosen(file: &Path, numbers: &str) -> Chosen {
    let chosen = Chosen::of(file, numbers);
    assert!(chosen.is_ok(), "{chosen:?}");
    chosen.unwrap_or_default()
}

fn sample(story: &Scenario, world: &World, fault: Option<Fault>) -> Evidence {
    play(story, world, &mut Sample::new(world, fault), Pace::QUICK)
}

#[test]
fn every_public_story_of_a_file_passes_as_it_does_without() {
    let (file, _) = files("plays");
    let all = read(&file).unwrap_or_default();
    assert_eq!(all, public());
    assert!(!all.is_empty() && !all.iter().any(asks));
    let short = all.iter().enumerate();
    let short = short.filter(|(_, story)| story.name != "long chat");
    let numbers: Vec<String> = short.map(|(at, _)| at.to_string()).collect();
    let mut played = Vec::new();
    let good = chosen(&file, &numbers.join(",")).play(|story, world| {
        played.push(story.name.clone());
        sample(story, world, None)
    });
    assert!(good && played.len() == numbers.len(), "{played:?}");
}

/// One that is wrong, or falls over, is no pass and keeps no other from being
/// played. One that asks is not started.
#[test]
fn what_is_wrong_in_a_file_is_no_pass() {
    let (file, asking) = files("wrong");
    let mut played = 0;
    let good = chosen(&file, "1, 0").play(|story, world| {
        played += 1;
        assert!(played > 1, "the first falls over");
        sample(story, world, None)
    });
    assert!(!good && played == 2, "{played}");
    let bad = Some(Fault::DeliversTwice);
    assert!(!chosen(&file, "0").play(|story, world| sample(story, world, bad)));
    let mut started = false;
    let good = chosen(&asking, &public().len().to_string()).play(|story, world| {
        started = true;
        sample(story, world, None)
    });
    assert!(!good && !started);
    for wrong in ["", "x", "0,999"] {
        assert!(Chosen::of(&file, wrong).is_err(), "{wrong:?}");
    }
}

/// How the command for real programs ends where nothing can be judged.
#[test]
fn the_command_tells_a_failed_driver_from_a_story_that_asks() {
    let (file, asking) = files("command");
    let ends = |file: &Path, number: usize, driver: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_story"));
        command.arg(file).arg(number.to_string());
        command.args(["sh", "-c", driver]);
        command.env("LAB", env!("CARGO_TARGET_TMPDIR"));
        command.output().ok()?.status.code()
    };
    assert_eq!(ends(&asking, public().len(), "exit 0"), Some(3));
    let refuses = r#"read _; echo '{"failed":"no"}'"#;
    assert_eq!(ends(&file, 0, refuses), Some(2));
    assert_eq!(ends(&file, 0, "exit 0"), Some(2));
    assert_eq!(ends(&file, 999, "exit 0"), Some(2));
}
