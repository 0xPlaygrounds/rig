#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures run programs and touch files of their own"
)]

use std::os::unix::fs::PermissionsExt;

use super::*;

/// A home whose last build is the shell script `body`, and whose good
/// build is an older one.
fn built(name: &str, body: &str) -> Home {
    let root = std::env::temp_dir().join(format!("rig-describe-{name}-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let home = Home::at(&root);
    let artifact = home
        .target()
        .join("debug")
        .join(format!("{PACKAGE}{}", std::env::consts::EXE_SUFFIX));
    for (path, script) in [(&artifact, body), (&home.good(), "exit 0")] {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).ok();
        }
        fs::write(path, format!("#!/bin/sh\n{script}\n")).ok();
        fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).ok();
    }
    home
}

/// Stages `home`'s last build to `staged` as `rig build` does ([`stage`]).
fn stage_on(home: &Home, staged: &Path, staging: Staging) -> Result<()> {
    stage(
        &crate::test_launch(home, Path::new("/opt/rig/bin/rig"))?,
        &artifact(home),
        staged,
        staging,
    )
}

/// The build at `binary`, as a describing build is run but by itself.
fn bare(binary: &Path) -> Command {
    Command::new(binary)
}

#[test]
fn a_build_is_staged_with_its_report_and_one_that_cannot_describe_itself_is_rejected() {
    let report = "printf 'rig-describe 1\\ncommand\\tstats\\t-\\theadless\\tsession\\tCount\\n' \
                  > \"$RIG_DESCRIBE\"";
    let home = built("staged", report);
    let staged = stage_on(&home, &home.staged(), Staging::Always);
    let kept = good_report(&home, &home.staged()).ok().flatten();
    fs::remove_dir_all(home.root()).ok();
    assert!(staged.is_ok(), "{staged:?}");
    assert!(kept.is_some_and(|report| report.command("stats").is_some()));
    // Two plugins with one command: the describe exits 2, saying why.
    let clash = "echo 'rig: plugins `a` and `b` both add the command `stats`' >&2; exit 2";
    let home = built("clash", clash);
    let refused = stage_on(&home, &home.staged(), Staging::Always).map_err(|why| why.to_string());
    let rejected = fs::read_to_string(home.rejected()).ok();
    let (good, staged) = (home.good().exists(), home.staged().exists());
    let artifact = home.target().join("debug").join(PACKAGE);
    let stamp = stamp(&artifact).ok();
    fs::remove_dir_all(home.root()).ok();
    let refused = refused.err().unwrap_or_default();
    assert!(
        refused.contains("both add the command `stats`"),
        "{refused}"
    );
    assert!(good && !staged);
    assert_eq!(rejected, stamp);
}

/// A build whose plugin panics: the error's first line, which `/reload`
/// shows, names where it panicked and why, without Rust's backtrace hint.
#[test]
fn a_build_that_panics_while_describing_itself_says_where_and_why_in_one_line() {
    let panic = "printf \"thread 'main' (7) panicked at plugins/probe/src/lib.rs:10:9:\\n\
                 deliberate plugin failure\\nnote: run with \\`RUST_BACKTRACE=1\\` environment \
                 variable to display a backtrace\\n\" >&2; exit 101";
    let home = built("panic", panic);
    let refused = stage_on(&home, &home.staged(), Staging::Always).map_err(|why| why.to_string());
    fs::remove_dir_all(home.root()).ok();
    let refused = refused.err().unwrap_or_default();
    let first = refused.lines().next().unwrap_or_default();
    assert!(
        first.contains("panicked at plugins/probe/src/lib.rs:10:9: deliberate plugin failure"),
        "{refused}"
    );
    assert!(!refused.contains("RUST_BACKTRACE"), "{refused}");
}

/// A build that cannot be staged says which step failed on which file,
/// not only the system's words: here the copy into the bin directory, where
/// a directory is in the way.
#[test]
fn a_build_that_cannot_be_staged_names_the_step_and_the_file() {
    let report = "printf 'rig-describe 1\\n' > \"$RIG_DESCRIBE\"";
    let home = built("unstaged", report);
    let in_the_way = home.bin().join("staged.tmp");
    fs::create_dir_all(&in_the_way).ok();
    let staged = stage_on(&home, &home.staged(), Staging::Always).map_err(|why| why.to_string());
    fs::remove_dir_all(home.root()).ok();
    let refused = staged.err().unwrap_or_default();
    let to = format!(" to {}: ", in_the_way.display());
    assert!(
        refused.starts_with("copy ") && refused.contains(&to),
        "{refused}"
    );
}

/// A new build is checked against the stamps of the builds already known.
/// A staged build whose stamp cannot be read, here a symlink loop, fails
/// the build naming the file and the step. A rejected stamp that cannot be
/// read, here a directory, is named when telling which build runs, and
/// staging goes on: it only keeps a crashed build from being retried.
#[test]
fn a_known_build_whose_stamp_cannot_be_read_is_named() {
    let report = "printf 'rig-describe 1\\n' > \"$RIG_DESCRIBE\"";
    let home = built("unreadable-stamp", report);
    let staged = home.bin().join("staged-for-session");
    let rejected = home.rejected();
    let made = fs::create_dir_all(&rejected);
    let passed = passed_over(&home, &artifact(&home), &staged).map_err(|why| why.to_string());
    let restaged = stage_on(&home, &staged, Staging::OnlyNew).map_err(|why| why.to_string());
    let restaged = restaged.map(|()| staged.exists());
    let looped = std::os::unix::fs::symlink(home.staged(), home.staged());
    let looping = stage_on(&home, &staged, Staging::OnlyNew).map_err(|why| why.to_string());
    fs::remove_dir_all(home.root()).ok();
    assert!(made.is_ok() && looped.is_ok());
    let read = format!("read {}: ", rejected.display());
    assert!(
        passed.as_ref().is_err_and(|why| why.starts_with(&read)),
        "{passed:?}"
    );
    assert_eq!(restaged, Ok(true));
    let look = format!("look at {}: ", home.staged().display());
    assert!(
        looping.as_ref().is_err_and(|why| why.starts_with(&look)),
        "{looping:?}"
    );
}

/// A start that builds the build a trial was rejected for stages nothing,
/// and is said to run the previous build, until a build replaces it.
#[test]
fn a_rebuilt_rejected_build_is_passed_over_out_loud() {
    let report = "printf 'rig-describe 1\\ncommand\\tstats\\t-\\theadless\\tsession\\tCount\\n' \
                  > \"$RIG_DESCRIBE\"";
    let home = built("passed-over", report);
    let staged = home.bin().join("staged-for-session");
    let before = passed_over(&home, &artifact(&home), &staged).ok();
    let recorded = stamp(&artifact(&home)).map(|stamp| fs::write(home.rejected(), stamp));
    let restaged = stage_on(&home, &staged, Staging::OnlyNew).map_err(|why| why.to_string());
    let after = passed_over(&home, &artifact(&home), &staged).ok();
    let retried = stage_on(&home, &staged, Staging::Always).is_ok()
        && passed_over(&home, &artifact(&home), &staged).is_ok_and(|passed| !passed);
    // The retried build started, so it is the good build that runs.
    let promoted = fs::rename(&staged, home.good()).is_ok()
        && passed_over(&home, &artifact(&home), &staged).is_ok_and(|passed| !passed);
    fs::remove_dir_all(home.root()).ok();
    assert!(matches!(recorded, Ok(Ok(()))), "{recorded:?}");
    assert_eq!(
        (before, restaged, after, retried, promoted),
        (Some(false), Ok(()), Some(true), true, true)
    );
}

#[test]
fn a_build_that_does_not_describe_itself_in_time_is_stopped() {
    let home = built(
        "slow",
        "echo 'waiting on a license server' >&2; exec sleep 5",
    );
    let artifact = home.target().join("debug").join(PACKAGE);
    let started = Instant::now();
    let waited = wait_described(
        bare(&artifact),
        &home.root().join("report"),
        Duration::from_millis(200),
    );
    fs::remove_dir_all(home.root()).ok();
    let why = waited
        .map_err(|why| why.to_string())
        .err()
        .unwrap_or_default();
    assert!(why.contains("did not describe itself"), "{why}");
    assert!(why.contains("waiting on a license server"), "{why}");
    assert!(started.elapsed() < Duration::from_secs(4));
}

/// A build that leaves a process holding its stderr still ends the wait
/// within the timeout, and one that fails still says why.
#[test]
fn a_build_whose_child_holds_its_stderr_is_waited_for_within_the_timeout() {
    let run = |name: &str, body: &str, timeout: Duration| {
        let home = built(name, body);
        let artifact = home.target().join("debug").join(PACKAGE);
        let report = home.root().join("report");
        let started = Instant::now();
        let mut command = bare(&artifact);
        command.env(rig_harness_protocol::env::DESCRIBE, &report);
        let waited = wait_described(command, &report, timeout).map_err(|why| why.to_string());
        fs::remove_dir_all(home.root()).ok();
        (waited, started.elapsed())
    };
    let (described, took) = run(
        "held",
        "sleep 20 & printf 'rig-describe 1\\n' > \"$RIG_DESCRIBE\"; exit 0",
        Duration::from_secs(1),
    );
    assert_eq!(described.as_deref(), Ok("rig-describe 1\n"));
    assert!(took < Duration::from_secs(3), "{took:?}");
    let (failed, took) = run(
        "held-failing",
        "sleep 20 & echo 'rig: a plugin failed' >&2; exit 3",
        Duration::from_secs(10),
    );
    assert_eq!(failed, Err("rig: a plugin failed".to_owned()));
    assert!(took < Duration::from_secs(3), "{took:?}");
}

/// A launcher told to end while a build describes itself, as Ctrl-C ends
/// it, ends the build too.
#[cfg(target_os = "linux")]
#[test]
fn a_launcher_ended_during_a_describe_ends_the_build() {
    use std::os::unix::process::ExitStatusExt;

    const PROBE: &str = "RIG_DESCRIBE_INTERRUPT_PROBE";
    let seen = std::env::temp_dir().join(format!("rig-describe-interrupt-{}", std::process::id()));
    if let Some(seen) = std::env::var_os(PROBE) {
        let seen = std::path::PathBuf::from(seen);
        let home = built(
            "interrupted",
            &format!("echo $$ > '{}'; exec sleep 30", seen.display()),
        );
        let artifact = home.target().join("debug").join(PACKAGE);
        let watched = seen.clone();
        std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !watched.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            std::thread::sleep(Duration::from_millis(50));
            // SAFETY: plain integers; this run of the test binary is its own.
            unsafe {
                libc::kill(libc::getpid(), libc::SIGINT);
            }
        });
        wait_described(
            bare(&artifact),
            &home.root().join("report"),
            Duration::from_secs(10),
        )
        .ok();
        return;
    }
    let name = "build::tests::a_launcher_ended_during_a_describe_ends_the_build";
    let launcher = std::env::current_exe().and_then(|test| {
        Command::new(test)
            .args(["--exact", name, "--test-threads", "1"])
            .env(PROBE, &seen)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
    });
    let Ok(mut launcher) = launcher else {
        return assert!(launcher.is_ok());
    };
    let status = launcher.wait();
    let build = fs::read_to_string(&seen).unwrap_or_default();
    fs::remove_file(&seen).ok();
    let root = format!("rig-describe-interrupted-{}", launcher.id());
    fs::remove_dir_all(std::env::temp_dir().join(root)).ok();
    let alive = || {
        fs::read_to_string(format!("/proc/{}/stat", build.trim())).is_ok_and(|stat| {
            !stat
                .rsplit(')')
                .next()
                .unwrap_or_default()
                .trim_start()
                .starts_with('Z')
        })
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while alive() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    let outlived = alive();
    if outlived && let Ok(pid) = build.trim().parse() {
        // SAFETY: plain integers; the build this test started.
        unsafe {
            libc::kill(pid, libc::SIGKILL);
        }
    }
    assert_eq!(
        status.ok().and_then(|status| status.signal()),
        Some(libc::SIGINT)
    );
    assert!(
        !build.trim().is_empty() && !outlived,
        "the build outlived it"
    );
}

/// What a [`BuildLog`] shows, kept for the test to read.
#[derive(Clone, Default)]
struct Shown(std::rc::Rc<std::cell::RefCell<Vec<u8>>>);

impl Write for Shown {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.borrow_mut().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Shown {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.borrow()).into_owned()
    }
}

/// A build as `output` shows it, on a terminal when `erase`, of a fake
/// cargo that writes `stderr`: what it showed, what it logged, and its
/// failure.
fn fake_build(
    name: &str,
    (output, erase): (BuildOutput, bool),
    stderr: &str,
) -> (String, String, BuildFailure) {
    let root = std::env::temp_dir().join(format!("rig-build-log-{name}-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let home = Home::at(&root);
    let shown = Shown::default();
    let mut log = BuildLog::create(home.build_log(), output, Box::new(shown.clone()));
    log.erase = erase;
    log.headers
        .push("Building the rig agent (first run)…".to_owned());
    log.say("Compiling the agent…");
    let mut cargo = Command::new("sh");
    cargo
        .args(["-c", "printf \"$0\" >&2", stderr])
        .stderr(Stdio::piped());
    let ran = log.run(cargo).map(|status| status.success());
    let reason: Box<dyn std::error::Error> = "cargo could not build the agent".into();
    let failure = log.fail(FailedAt::Build, &*reason);
    let logged = fs::read_to_string(home.build_log()).unwrap_or_default();
    fs::remove_dir_all(&root).ok();
    assert!(matches!(ran, Ok(true)), "{ran:?}");
    (shown.text(), logged, failure)
}

#[test]
fn builds_stay_quiet_when_idle_and_log_only_shows_one_line_during_work() {
    let cargo = "   Compiling a v1.0.0\n   Compiling b v1.0.0\nerror: boom\n";
    let (shown, logged, failure) = fake_build("quiet", (BuildOutput::LogOnly, false), cargo);
    let told = failure.told(BuildOutput::LogOnly);
    let lines: Vec<&str> = shown.lines().collect();
    let [line] = lines.as_slice() else {
        return assert_eq!(lines.len(), 1, "{shown:?}");
    };
    assert!(
        line.starts_with("rig: building the agent (output in "),
        "{line}"
    );
    for line in cargo.lines() {
        assert!(logged.contains(line), "{logged:?}");
    }
    // Nothing showed the errors, so the failure tells them, and the log.
    assert!(
        told.contains("error: boom") && told.contains("build.log"),
        "{told}"
    );
    // A build with nothing to do says nothing at all.
    let finished = "    Finished x\r\n";
    // Nor does one that waited a moment for another cargo's lock.
    let blocked = format!("    Blocking waiting for file lock on package cache\n{finished}");
    for output in [BuildOutput::LogOnly, BuildOutput::Live] {
        let (shown, logged, _) = fake_build("noop", (output, false), finished);
        assert_eq!(shown, "");
        assert!(logged.contains("Finished"), "{logged:?}");
        assert!(logged.contains("Compiling the agent…"), "{logged:?}");
        let (shown, logged, _) = fake_build("blocked", (output, false), &blocked);
        assert_eq!(shown, "");
        assert!(logged.contains("Blocking"), "{logged:?}");
    }
}

/// A failure rig explains, such as a Bevy pin, points to the log but does
/// not repeat cargo's error after rig's words.
#[test]
fn a_failure_rig_explains_does_not_repeat_cargos_error() {
    let root = std::env::temp_dir().join(format!("rig-build-explained-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let home = Home::at(&root);
    let mut log = BuildLog::create(
        home.build_log(),
        BuildOutput::Live,
        Box::new(Shown::default()),
    );
    let mut cargo = Command::new("sh");
    cargo
        .args([
            "-c",
            "echo 'error: failed to select a version for `bevy_ecs`.' >&2",
        ])
        .stderr(Stdio::piped());
    assert!(log.run(cargo).is_ok());
    let why = Explained("a plugin asks for a Bevy that is not this agent's.".to_owned());
    let failure = log.fail(FailedAt::Build, &why);
    fs::remove_dir_all(&root).ok();
    for told in [failure.to_string(), failure.told(BuildOutput::LogOnly)] {
        assert!(told.starts_with("a plugin asks for a Bevy"), "{told}");
        assert!(!told.contains("failed to select"), "{told}");
        assert!(told.contains("(whole output: "), "{told}");
    }
}

/// Only a failure rig explained has a `rig build: ` line, which holds the
/// whole reason on one line, while the reason itself keeps its lines.
#[test]
fn an_explained_failure_is_one_line_for_reload() {
    let root = std::env::temp_dir().join(format!("rig-build-explains-{}", std::process::id()));
    let log = || {
        BuildLog::create(
            Home::at(&root).build_log(),
            BuildOutput::Live,
            Box::new(Shown::default()),
        )
    };
    let pins = [
        "a/Cargo.toml:7: x".to_owned(),
        "b/Cargo.toml:7: y".to_owned(),
    ];
    let reason = pinned_bevy(&"cargo failed", &pins);
    let explained = log()
        .fail(FailedAt::Build, &Explained(reason.clone()))
        .explanation();
    let plain = log().fail(
        FailedAt::Build,
        &*Box::<dyn std::error::Error>::from("cargo failed"),
    );
    fs::remove_dir_all(&root).ok();
    let [a, b] = &pins;
    let kept = format!("{BEVY_VERSION}:\n  {a}\n  {b}\ncargo failed.");
    assert!(reason.ends_with(&kept), "{reason}");
    let line = explained.unwrap_or_default();
    let joined = format!("{BEVY_VERSION}: {a}; {b}; cargo failed");
    assert!(!line.contains('\n'), "{line}");
    assert!(line.starts_with("rig build: a plugin must write"), "{line}");
    assert!(line.ends_with(&joined), "{line}");
    assert_eq!(plain.explanation(), None);
}

/// Real cargo 1.97 output, with its paths shortened and the agent's Bevy
/// written `AGENT`: a plugin's `bevy_app = "=0.20.0"`, where cargo names the
/// agent's requirement.
const PIN_CONFLICT: &str = r#"error: failed to select a version for `bevy_app`.
    ... required by package `rig-basics v0.46.0 (/h/core)`
    ... which satisfies path dependency `rig-basics` of package `agent v0.0.0 (/h/agent)`
versions that meet the requirements `=AGENT` are: AGENT

all possible versions conflict with previously selected packages

  previously selected package `bevy_app v0.20.0`
    ... which satisfies dependency `bevy_app = "=0.20.0"` of package `pin_plugin v0.1.0 (/h/plug)`
    ... which satisfies path dependency `pin_plugin` of package `agent v0.0.0 (/h/agent)`

failed to select a version for `bevy_app` which could resolve this conflict
"#;

/// The same for `bevy_app = ">=0.20.0, <0.20.1"`.
const RANGE_CONFLICT: &str = r#"error: failed to select a version for `bevy_app`.
    ... required by package `rig-basics v0.46.0 (/h/core)`
    ... which satisfies path dependency `rig-basics` of package `agent v0.0.0 (/h/agent)`
versions that meet the requirements `=AGENT` are: AGENT

all possible versions conflict with previously selected packages

  previously selected package `bevy_app v0.20.0`
    ... which satisfies dependency `bevy_app = ">=0.20.0, <0.20.1"` of package `pin_plugin v0.1.0 (/h/plug)`
    ... which satisfies path dependency `pin_plugin` of package `agent v0.0.0 (/h/agent)`

failed to select a version for `bevy_app` which could resolve this conflict
"#;

/// A range with several versions, none the agent's: cargo names the
/// plugin's requirement and the agent's Bevy as selected.
const PLUGIN_SIDE_CONFLICT: &str = r#"error: failed to select a version for `bevy_app`.
    ... required by package `pin_plugin v0.1.0 (/h/plug)`
    ... which satisfies path dependency `pin_plugin` of package `agent v0.0.0 (/h/agent)`
versions that meet the requirements `>=0.20.0-rc.1, <0.20.1` are: 0.20.0, 0.20.0-rc.2, 0.20.0-rc.1

all possible versions conflict with previously selected packages

  previously selected package `bevy_app vAGENT`
    ... which satisfies dependency `bevy_app = "=AGENT"` of package `rig-basics v0.46.0 (/h/core)`
    ... which satisfies path dependency `rig-basics` of package `agent v0.0.0 (/h/agent)`

failed to select a version for `bevy_app` which could resolve this conflict
"#;

/// `bevy_reflect = { version = "0.19", features = ["nope"] }`, a private
/// copy that needs no other Bevy.
const PRIVATE_COPY_FEATURE: &str = r#"error: failed to select a version for `bevy_reflect`.
    ... required by package `pin_plugin v0.1.0 (/h/plug)`
    ... which satisfies path dependency `pin_plugin` of package `agent v0.0.0 (/h/agent)`
versions that meet the requirements `^0.19` are: 0.19.1, 0.19.0

package `pin_plugin` depends on `bevy_reflect` with feature `nope` but `bevy_reflect` does not have that feature.
help: available features: auto_register, debug, default, std


failed to select a version for `bevy_reflect` which could resolve this conflict
"#;

/// A missing feature on the agent's own minor, with `[patch]` giving the
/// agent's version from a path: cargo adds the conflict of the older version.
const PATCHED_FEATURE: &str = r#"error: failed to select a version for `bevy_app`.
    ... required by package `pin_plugin v0.1.0 (/h/plug)`
    ... which satisfies path dependency `pin_plugin` of package `agent v0.0.0 (/h/agent)`
versions that meet the requirements `^0.20` are: AGENT, 0.20.0

package `pin_plugin` depends on `bevy_app` with feature `nope` but `bevy_app` does not have that feature.
help: available features: bevy_reflect, default, std


all possible versions conflict with previously selected packages

  previously selected package `bevy_app vAGENT (/h/patched/bevy_app)`
    ... which satisfies dependency `bevy_app = "^0.20"` of package `pin_plugin v0.1.0 (/h/plug)`
    ... which satisfies path dependency `pin_plugin` of package `agent v0.0.0 (/h/agent)`

failed to select a version for `bevy_app` which could resolve this conflict
"#;

/// `bevy_ecs = "=9.9"`, which no Bevy meets: cargo's words say so.
const NO_SUCH_VERSION: &str = r#"error: failed to select a version for the requirement `bevy_ecs = "=9.9"`
candidate versions found which didn't match: AGENT, 0.20.0, 0.20.0-rc.2, ...
location searched: crates.io index
required by package `pin_plugin v0.1.0 (/h/plug)`
"#;

/// `cargo`, one of the above, for the agent's Bevy.
fn real(cargo: &str) -> String {
    cargo.replace("AGENT", BEVY_VERSION)
}

/// A resolve failure is put down to Bevy only when cargo's error is a
/// version conflict over a Bevy crate, whichever side cargo names and
/// however the requirement is written; any other keeps cargo's words, also
/// beside a plugin's unrelated Bevy pin.
#[test]
fn only_a_bevy_version_conflict_is_explained_by_a_bevy_requirement() {
    let root = std::env::temp_dir().join(format!("rig-unresolved-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    manifest_at(
        &root,
        "[package]\nname = \"plugin\"\n\n[dependencies]\nbevy_reflect = \"0.18\"\n",
    );
    let reason = |cargo: &str, local: &[&Path]| {
        let lines: Vec<String> = cargo.lines().map(str::to_owned).collect();
        let failure = unresolved("cargo failed".into(), &lines, local.iter().copied(), "");
        failure.is::<Explained>().then(|| failure.to_string())
    };
    // Nothing in the agent reads a git plugin's manifest: cargo's words name it.
    for cargo in [PIN_CONFLICT, RANGE_CONFLICT, PLUGIN_SIDE_CONFLICT].map(real) {
        let told = reason(&cargo, &[]).unwrap_or_default();
        assert!(told.starts_with("a plugin must write"), "{cargo}\n{told}");
        assert!(told.contains("bevy_app"), "{cargo}\n{told}");
        assert!(told.contains("pin_plugin v0.1.0"), "{cargo}\n{told}");
    }
    let other = [
        real(PRIVATE_COPY_FEATURE),
        real(PATCHED_FEATURE),
        real(NO_SUCH_VERSION),
        "error: failed to select a version for the requirement `serde = \"^99\"`".to_owned(),
        "error: no matching package named `bevy_reflect` found".to_owned(),
        "error: failed to get `bevy_reflect` as a dependency of package `plugin v0.1.0`".to_owned(),
        "error: failed to get `serde` as a dependency of package `bevy_reflect v0.18.0`".to_owned(),
        "error: failed to parse manifest at `/home/me/bevy/Cargo.toml`".to_owned(),
        "    Updating crates.io index".to_owned(),
    ];
    let other = other.map(|cargo| reason(&cargo, &[root.as_path()]));
    fs::remove_dir_all(&root).ok();
    assert_eq!(other, [const { None }; 9]);
}

/// The pins that block a path plugin may be in the crates it depends on by
/// path, here two packages of one name, the second a build dependency of
/// the first, which is a plugin too: each manifest is named, once.
#[test]
fn a_bevy_conflict_names_the_pins_of_the_crates_a_path_plugin_depends_on_by_path() {
    let root = std::env::temp_dir().join(format!("rig-unresolved-paths-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let pinned = |more: &str| {
        format!(
            "[package]\nname = \"dep\"\n\n[dependencies]\n\
             bevy_ecs = {{ version = \"=0.20.0\", default-features = false }}\n{more}"
        )
    };
    let (plugin, one, two) = (root.join("plugin"), root.join("one"), root.join("two"));
    manifest_at(
        &plugin,
        "[package]\nname = \"plugin\"\n\n[dependencies]\nbevy_ecs = \"0.20.0\"\n\
         one = { path = \"../one\", package = \"dep\" }\n",
    );
    let two_built = "\n[build-dependencies]\ntwo = { path = \"../two\", package = \"dep\" }\n";
    manifest_at(&one, &pinned(two_built));
    manifest_at(&two, &pinned(""));
    let lines: Vec<String> = real(PIN_CONFLICT).lines().map(str::to_owned).collect();
    let local = [plugin.as_path(), one.as_path()];
    let told = unresolved("cargo failed".into(), &lines, local, "").to_string();
    fs::remove_dir_all(&root).ok();
    assert!(told.starts_with("a plugin must write"), "{told}");
    for dependency in [one, two] {
        let line = format!(
            "{}:5: [dependencies] ",
            dependency.join("Cargo.toml").display()
        );
        assert_eq!(told.matches(&line).count(), 1, "{told}");
    }
}

/// A short wait for cargo's lock in one command says nothing when a later
/// command of the same build is silent for long.
#[test]
fn a_wait_for_cargos_lock_ends_with_its_command() {
    let root = std::env::temp_dir().join(format!("rig-build-log-two-{}", std::process::id()));
    let home = Home::at(&root);
    let shown = Shown::default();
    let mut log = BuildLog::create(
        home.build_log(),
        BuildOutput::LogOnly,
        Box::new(shown.clone()),
    );
    let commands = [
        "printf '    Blocking waiting for file lock on build directory\\n' >&2",
        "sleep 4",
    ];
    for script in commands {
        let mut cargo = Command::new("sh");
        cargo.args(["-c", script]).stderr(Stdio::piped());
        assert!(log.run(cargo).is_ok_and(|status| status.success()));
    }
    fs::remove_dir_all(&root).ok();
    assert_eq!(shown.text(), "");
}

/// A wait for another cargo's lock that lasts is said once it passes its
/// time, while cargo still prints nothing.
#[test]
fn a_long_wait_for_cargos_lock_is_said_while_it_lasts() {
    let root = std::env::temp_dir().join(format!("rig-build-log-wait-{}", std::process::id()));
    let home = Home::at(&root);
    let shown = Shown::default();
    let mut log = BuildLog::create(
        home.build_log(),
        BuildOutput::LogOnly,
        Box::new(shown.clone()),
    );
    let mut cargo = Command::new("sh");
    let script = "printf '    Blocking waiting for file lock on build directory\\n' >&2; \
                  sleep 4; printf '    Finished in 4s\\n' >&2";
    cargo.args(["-c", script]).stderr(Stdio::piped());
    let started = Instant::now();
    let ran = log.run(cargo);
    fs::remove_dir_all(&root).ok();
    assert!(ran.is_ok_and(|status| status.success()));
    assert!(started.elapsed() >= Duration::from_secs(4));
    let text = shown.text();
    assert!(
        text.starts_with("rig: building the agent (output in "),
        "{text:?}"
    );
    assert_eq!(text.lines().count(), 1, "{text:?}");
}

/// cargo starts with no signal blocked, though the launcher blocks the
/// ending ones while it starts it.
#[cfg(target_os = "linux")]
#[test]
fn cargo_starts_with_no_signal_blocked() {
    let root = std::env::temp_dir().join(format!("rig-build-mask-{}", std::process::id()));
    let home = Home::at(&root);
    let mut log = BuildLog::create(
        home.build_log(),
        BuildOutput::LogOnly,
        Box::new(Shown::default()),
    );
    let mut cargo = Command::new("sh");
    cargo
        .args(["-c", "grep SigBlk /proc/self/status >&2"])
        .stderr(Stdio::piped());
    let ran = log.run(cargo);
    let logged = fs::read_to_string(home.build_log()).unwrap_or_default();
    fs::remove_dir_all(&root).ok();
    assert!(ran.is_ok_and(|status| status.success()));
    let blocked = logged
        .lines()
        .find_map(|line| line.trim().strip_prefix("SigBlk:"));
    assert_eq!(blocked.map(str::trim), Some("0000000000000000"), "{logged}");
}

/// A signal the launcher was started ignoring, as `nohup` starts it with
/// SIGHUP, stays ignored by cargo during a build and by the launcher after
/// it. Checked in a run of its own, so no other test shares the change.
#[cfg(target_os = "linux")]
#[test]
fn an_ignored_hangup_stays_ignored_through_a_build() {
    const PROBE: &str = "RIG_IGNORED_HANGUP_PROBE";
    if std::env::var_os(PROBE).is_none() {
        let name = "build::tests::an_ignored_hangup_stays_ignored_through_a_build";
        let output = std::env::current_exe().and_then(|test| {
            Command::new(test)
                .args(["--exact", name, "--test-threads", "1"])
                .env(PROBE, "1")
                .output()
        });
        let ran = output.is_ok_and(|output| {
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed")
        });
        assert!(ran, "the run with SIGHUP ignored failed");
        return;
    }
    // SAFETY: plain calls; this run of the test binary is this test's own.
    unsafe {
        libc::signal(libc::SIGHUP, libc::SIG_IGN);
    }
    let root = std::env::temp_dir().join(format!("rig-build-hangup-{}", std::process::id()));
    let home = Home::at(&root);
    let mut log = BuildLog::create(
        home.build_log(),
        BuildOutput::LogOnly,
        Box::new(Shown::default()),
    );
    let mut cargo = Command::new("sh");
    cargo
        .args(["-c", "grep SigIgn /proc/self/status >&2"])
        .stderr(Stdio::piped());
    let ran = log.run(cargo);
    let logged = fs::read_to_string(home.build_log()).unwrap_or_default();
    fs::remove_dir_all(&root).ok();
    assert!(ran.is_ok_and(|status| status.success()));
    let ignored = logged
        .lines()
        .find_map(|line| line.trim().strip_prefix("SigIgn:"))
        .and_then(|mask| u64::from_str_radix(mask.trim(), 16).ok());
    assert!(
        ignored.is_some_and(|mask| mask & 1 << (libc::SIGHUP - 1) != 0),
        "{logged}"
    );
    // SAFETY: reads the action into a zeroed struct this test owns.
    let after = unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        libc::sigaction(libc::SIGHUP, std::ptr::null(), &raw mut action);
        action.sa_sigaction
    };
    assert_eq!(after, libc::SIG_IGN);
}

/// A launcher that leads a session of its own, as an agent's `/reload`
/// starts it, keeps cargo in its own group, which the agent kills as a
/// whole; told to end mid-build, it and cargo's children end by that
/// signal (143 for SIGTERM).
#[cfg(target_os = "linux")]
#[test]
fn a_launcher_leading_its_session_keeps_cargo_in_its_group() {
    use std::os::unix::process::ExitStatusExt;

    const PROBE: &str = "RIG_SESSION_LEADER_PROBE";
    let seen = std::env::temp_dir().join(format!("rig-build-leader-{}", std::process::id()));
    if let Some(seen) = std::env::var_os(PROBE) {
        let seen = std::path::PathBuf::from(seen);
        let root = seen.with_extension("home");
        let home = Home::at(&root);
        let mut log = BuildLog::create(
            home.build_log(),
            BuildOutput::LogOnly,
            Box::new(Shown::default()),
        );
        let mut cargo = Command::new("sh");
        // "cargo" ignores SIGTERM, from before it says it is ready; what it
        // started does not.
        let script = "trap '' TERM; (trap - TERM; exec sleep 30) & \
                      echo $(ps -o pgid= -p $$) $! $$ > \"$0\"; wait";
        cargo.args(["-c", script]).arg(&seen).stderr(Stdio::piped());
        let watched = seen.clone();
        std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !watched.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            std::thread::sleep(Duration::from_millis(50));
            // SAFETY: plain integers; this run of the test binary is its own.
            unsafe {
                libc::kill(libc::getpid(), libc::SIGTERM);
            }
        });
        log.run(cargo).ok();
        return;
    }
    let name = "build::tests::a_launcher_leading_its_session_keeps_cargo_in_its_group";
    let launcher = std::env::current_exe().and_then(|test| {
        Command::new("setsid")
            .arg(test)
            .args(["--exact", name, "--test-threads", "1"])
            .env(PROBE, &seen)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
    });
    let Ok(mut launcher) = launcher else {
        return assert!(launcher.is_ok());
    };
    let status = launcher.wait();
    let ids = fs::read_to_string(&seen).unwrap_or_default();
    fs::remove_file(&seen).ok();
    fs::remove_dir_all(seen.with_extension("home")).ok();
    let mut ids = ids.split_whitespace();
    let (group, sleep, cargo) = (
        ids.next().unwrap_or_default(),
        ids.next().unwrap_or_default(),
        ids.next().unwrap_or_default(),
    );
    let alive = |pid: &str| {
        fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
            !stat
                .rsplit(')')
                .next()
                .unwrap_or_default()
                .trim_start()
                .starts_with('Z')
        })
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while (alive(sleep) || alive(cargo)) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(
        status.ok().and_then(|status| status.signal()),
        Some(libc::SIGTERM)
    );
    assert_eq!(group, launcher.id().to_string());
    assert!(
        !sleep.is_empty() && !alive(sleep),
        "cargo's child outlived it"
    );
    assert!(!cargo.is_empty() && !alive(cargo), "cargo outlived it");
}

/// Stopping the build, as a signal that ends the launcher does, kills
/// cargo's whole group: what cargo started too, as rustc.
#[cfg(target_os = "linux")]
#[test]
fn a_stopped_build_leaves_nothing_running() {
    let root = std::env::temp_dir().join(format!("rig-build-stop-{}", std::process::id()));
    fs::create_dir_all(&root).ok();
    let home = Home::at(&root);
    let pid = root.join("compiler.pid");
    let mut log = BuildLog::create(
        home.build_log(),
        BuildOutput::LogOnly,
        Box::new(Shown::default()),
    );
    let mut cargo = Command::new("sh");
    let script = format!("sleep 60 & echo $! > '{}'; wait", pid.display());
    cargo.args(["-c", &script]).stderr(Stdio::piped());
    let watched = pid.clone();
    let stopper = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !watched.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        std::thread::sleep(Duration::from_millis(50));
        stop::kill();
    });
    let ran = log.run(cargo);
    assert!(stopper.join().is_ok());
    let compiler = fs::read_to_string(&pid).unwrap_or_default();
    let alive = || {
        fs::read_to_string(format!("/proc/{}/stat", compiler.trim())).is_ok_and(|stat| {
            !stat
                .rsplit(')')
                .next()
                .unwrap_or_default()
                .trim_start()
                .starts_with('Z')
        })
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while alive() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    fs::remove_dir_all(&root).ok();
    assert!(ran.is_ok_and(|status| !status.success()));
    assert!(!compiler.trim().is_empty() && !alive());
}

#[test]
fn a_live_build_shows_cargo_as_it_writes_erasing_each_redrawn_line_on_a_terminal() {
    // The bar's tail outlived a shorter line after it: `… in 4.57s)`. A
    // line ended by `\r\n` stays.
    let cargo = "   Compiling a v1.0.0\nerror: boom\r\n    Building [=> ] 1/2: a(bin)\r    Finished in 1s\n";
    let erased = cargo.replace("\r    Finished", "\r\x1b[K    Finished");
    let headers = "Building the rig agent (first run)…\nCompiling the agent…\n";
    let (shown, _, failure) = fake_build("live", (BuildOutput::Live, true), cargo);
    let told = failure.told(BuildOutput::Live);
    assert_eq!(shown, format!("{headers}{erased}"));
    // The terminal showed the errors; the failure is one line.
    assert_eq!(told.lines().count(), 1, "{told}");
    // Redirected, it is passed on as it came.
    let (shown, _, _) = fake_build("redirected", (BuildOutput::Live, false), cargo);
    assert_eq!(shown, format!("{headers}{cargo}"));
    let held = concat!(
        "    Blocking waiting for file lock on package cache\n",
        "warning: patch `x v1.0.0` was not used in the crate graph\n",
        "     Locking 1 package to latest compatible version\n",
        "      Adding foo v1.0.0\n",
    );
    let cargo = "   Compiling a v1.0.0\r\n    Building [=> ] 1/2: a(bin)\r    Finished in 1s\n";
    let (shown, logged, _) =
        fake_build("held", (BuildOutput::Live, true), &format!("{held}{cargo}"));
    for line in held.lines() {
        assert!(!shown.contains(line), "{shown:?}");
        assert!(logged.contains(line), "{logged:?}");
    }
    for header in headers.lines() {
        assert_eq!(shown.matches(header).count(), 1, "{shown:?}");
    }
    assert_eq!(
        shown.matches("   Compiling a v1.0.0\r\n").count(),
        1,
        "{shown:?}"
    );
    assert_eq!(shown.matches("Finished").count(), 1, "{shown:?}");
    // A redrawn frame is shown, and only a line a `\n` ends is logged.
    let cargo = " Downloading 2 crates\r   Compiling a v1.0.0\r\n";
    let (shown, logged, _) = fake_build("frames", (BuildOutput::Live, false), cargo);
    assert_eq!(shown, format!("{headers}{cargo}"));
    assert!(!logged.contains("Downloading"), "{logged:?}");
    assert!(logged.contains("   Compiling a v1.0.0\n"), "{logged:?}");
    // Any other line a `\r` ends is logged, and a failure tells it.
    let cargo = "error: SDK missing\rset SDK_ROOT\nerror: linker helper was not found\r";
    for output in [BuildOutput::Live, BuildOutput::LogOnly] {
        let (shown, logged, failure) = fake_build("cr", (output, false), cargo);
        let told = failure.told(output);
        assert_eq!(shown, "");
        let display = failure.to_string();
        assert_eq!(display.lines().count(), 1, "{display}");
        for line in cargo.split(['\r', '\n']).filter(|line| !line.is_empty()) {
            assert!(logged.contains(line), "{logged:?}");
            assert!(told.contains(line), "{told}");
        }
    }
}

#[test]
fn a_crlf_split_between_two_reads_is_not_erased() {
    let name = format!("rig-build-log-split-{}", std::process::id());
    let home = Home::at(std::env::temp_dir().join(name));
    let shown = Shown::default();
    let mut log = BuildLog::create(home.build_log(), BuildOutput::Live, Box::new(shown.clone()));
    log.erase = true;
    for chunk in [&b"one\r"[..], b"\ntwo\r", b"three\n"] {
        log.show(chunk);
    }
    fs::remove_dir_all(home.root()).ok();
    assert_eq!(shown.text(), "one\r\ntwo\r\x1b[Kthree\n");
}

/// Bevy's own crates, as the agent project's lock lists them.
fn bevy() -> BTreeSet<String> {
    ["bevy", "bevy_app", "bevy_ecs", "bevy_reflect"]
        .map(str::to_owned)
        .into()
}

/// Writes `manifest` as the `Cargo.toml` of `dir`.
fn manifest_at(dir: &Path, manifest: &str) {
    fs::create_dir_all(dir).ok();
    fs::write(dir.join("Cargo.toml"), manifest).ok();
}

#[test]
fn a_plugins_bevy_requirement_the_agents_bevy_does_not_meet_is_named_with_its_table_and_line() {
    let root = std::env::temp_dir().join(format!("rig-bevy-pins-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let dirs = [
        "old",
        "ranged",
        "table",
        "target",
        "renamed",
        "workspace/member",
    ]
    .map(|name| root.join(name));
    let [old, ranged, table, target, renamed, member] = &dirs;
    manifest_at(
        old,
        "[package]\nname = \"old\"\n\n[dependencies]\nrig-harness = \"0.46.0\"\n\
         bevy_ecs = { version = \"=0.20.0\", default-features = false }\n\
         bevy_reflect = { version = \"=0.20.0\", default-features = false }\n",
    );
    // Met, or not Bevy's own: a crate of Bevy's ecosystem at its own version.
    manifest_at(
        ranged,
        "[package]\nname = \"ranged\"\n\n[dependencies]\n\
         bevy_ecs = { version = \"0.20\", default-features = false }\n\
         bevy_reflect = \"=0.20.1\"\nbevy_app = \"~0.20.0\"\nbevy_egui = \"0.33\"\n\n\
         [dev-dependencies]\nbevy = \"=0.19.0\"\n",
    );
    manifest_at(
        table,
        "[package]\nname = \"table\"\n\n[dependencies.bevy_app]\nversion = \"0.19\"\n",
    );
    // A met requirement first, the pin in a target's table after it.
    manifest_at(
        target,
        "[package]\nname = \"target\"\n\n[dependencies]\nbevy_ecs = \"0.20\"\n\n\
         [target.'cfg(unix)'.dependencies]\nbevy_ecs = \"=0.20.0\"\n",
    );
    manifest_at(
        renamed,
        "[package]\nname = \"renamed\"\n\n[dependencies]\n\
         ecs = { package = \"bevy_ecs\", version = \"=0.20.0\" }\n",
    );
    manifest_at(
        &root.join("workspace"),
        "[workspace]\nmembers = [\"member\"]\n\n[workspace.dependencies]\n\
         bevy_reflect = \"=0.20.0\"\n",
    );
    manifest_at(
        member,
        "[package]\nname = \"member\"\n\n[dependencies]\nbevy_reflect = { workspace = true }\n",
    );
    let pins = bevy_pins(dirs.iter().map(PathBuf::as_path), &bevy());
    let file = |dir: &Path| dir.join("Cargo.toml").display().to_string();
    assert_eq!(
        pins,
        [
            format!(
                "{}:6: [dependencies] bevy_ecs = {{ version = \"=0.20.0\", default-features = false }}",
                file(old)
            ),
            format!(
                "{}:7: [dependencies] bevy_reflect = {{ version = \"=0.20.0\", default-features = false }}",
                file(old)
            ),
            format!(
                "{}:5: [dependencies.bevy_app] version = \"0.19\"",
                file(table)
            ),
            format!(
                "{}:8: [target.'cfg(unix)'.dependencies] bevy_ecs = \"=0.20.0\"",
                file(target)
            ),
            format!(
                "{}:5: [dependencies] ecs = {{ package = \"bevy_ecs\", version = \"=0.20.0\" }}",
                file(renamed)
            ),
            format!(
                "{}:5: [workspace.dependencies] bevy_reflect = \"=0.20.0\"",
                file(&root.join("workspace"))
            ),
        ]
    );
    fs::remove_dir_all(&root).ok();
}

/// Bevy's own crates are the ones a plugin names, and each `bevy_*` crate
/// the lock has at its `bevy_ecs`'s version, whatever that is: a home
/// upgraded from 0.46 still has 0.20.0 there, and a first build none.
#[test]
fn bevys_own_crates_are_named_and_read_from_the_lock_at_any_bevy_version() {
    let lock = "version = 4\n\n[[package]]\nname = \"bevy_ecs\"\nversion = \"0.20.0\"\n\n\
                [[package]]\nname = \"bevy_render\"\nversion = \"0.20.0\"\n\n\
                [[package]]\nname = \"bevy_egui\"\nversion = \"0.33.0\"\n\n\
                [[package]]\nname = \"serde\"\nversion = \"0.20.0\"\n";
    let named = ["bevy", "bevy_app", "bevy_ecs", "bevy_reflect"].map(str::to_owned);
    let mut upgraded = BTreeSet::from(named.clone());
    upgraded.insert("bevy_render".to_owned());
    assert_eq!(bevy_crates(lock), upgraded);
    assert_eq!(bevy_crates(""), BTreeSet::from(named));
}

/// A member names its workspace with `[package] workspace`, a sibling
/// directory here, before any directory above it.
#[test]
fn an_inherited_bevy_pin_is_found_in_the_workspace_the_package_names() {
    let root = std::env::temp_dir().join(format!("rig-bevy-ws-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let (ws, member) = (root.join("ws"), root.join("member"));
    manifest_at(
        &root,
        "[workspace]\n\n[workspace.dependencies]\nbevy_ecs = \"0.20\"\n",
    );
    manifest_at(
        &ws,
        "[workspace]\nmembers = [\"../member\"]\n\n[workspace.dependencies]\nbevy_ecs = \"=0.20.0\"\n",
    );
    manifest_at(
        &member,
        "[package]\nname = \"member\"\nworkspace = \"../ws\"\n\n[dependencies]\n\
         bevy_ecs.workspace = true\n",
    );
    let pins = bevy_pins([member.as_path()], &bevy());
    fs::remove_dir_all(&root).ok();
    assert_eq!(
        pins,
        [format!(
            "{}:5: [workspace.dependencies] bevy_ecs = \"=0.20.0\"",
            ws.join("Cargo.toml").display()
        )]
    );
}

/// A cached safe build runs with no cargo only from crates.io, with this
/// launcher's stamp, and while it still writes a description report: a
/// damaged copy (not executable, truncated, or empty, which runs as a
/// shell script that exits 0), or one built from a checkout, which may
/// have changed since, is built again.
#[test]
fn a_safe_build_is_reused_only_from_crates_io_while_it_describes_itself() {
    let root = std::env::temp_dir().join(format!("rig-safe-cache-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let home = Home::at(&root);
    let describing = "#!/bin/sh\n[ -n \"$RIG_DESCRIBE\" ] || exit 0\nprintf 'rig-describe 1\\n' > \"$RIG_DESCRIBE\"\n";
    let current = (|| -> Result<Vec<bool>> {
        let launch = crate::test_launch(&home, Path::new("/opt/rig/bin/rig"))?;
        let checkout = RigSource::Local(root.clone());
        fs::create_dir_all(home.bin())?;
        fs::write(safe(&home), describing)?;
        fs::set_permissions(safe(&home), std::fs::Permissions::from_mode(0o755))?;
        fs::write(safe_version(&home), safe_stamp(&RigSource::Registry))?;
        let mut current = vec![safe_is_current(&launch, &RigSource::Registry)];
        fs::write(safe_version(&home), safe_stamp(&checkout))?;
        current.push(safe_is_current(&launch, &checkout));
        fs::write(safe_version(&home), safe_stamp(&RigSource::Registry))?;
        fs::set_permissions(safe(&home), std::fs::Permissions::from_mode(0o644))?;
        current.push(safe_is_current(&launch, &RigSource::Registry));
        fs::write(safe(&home), "\x7fELF")?;
        fs::set_permissions(safe(&home), std::fs::Permissions::from_mode(0o755))?;
        current.push(safe_is_current(&launch, &RigSource::Registry));
        fs::write(safe(&home), "")?;
        current.push(safe_is_current(&launch, &RigSource::Registry));
        Ok(current)
    })();
    fs::remove_dir_all(&root).ok();
    let current = current.map_err(|why| why.to_string());
    assert_eq!(current, Ok(vec![true, false, false, false, false]));
}

/// A safe build of an older launcher that a signal stopped kept the
/// user's lock files in `kept-locks`. The next build of the user's plugins
/// puts them back before it builds (here it then fails on its settings),
/// and removes what that build left.
#[test]
fn an_older_stopped_safe_build_leaves_the_projects_lock_files_for_the_next_build() {
    let root = std::env::temp_dir().join(format!("rig-safe-locks-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let home = Home::at(&root);
    let after = (|| -> Result<_> {
        let kept = home.root().join("kept-locks");
        fs::create_dir_all(&kept)?;
        fs::create_dir_all(home.root().join("kept-locks.old"))?;
        fs::write(kept.join("Cargo.lock"), "user's lock")?;
        fs::create_dir_all(home.project())?;
        fs::write(home.project().join("Cargo.lock"), "the safe build's")?;
        fs::write(
            home.settings(),
            "[plugins]\nenable = [\"rig_basics::gone::GonePlugin\"]\n",
        )?;
        let launch = crate::test_launch(&home, Path::new("/opt/rig/bin/rig"))?;
        let built = compile(
            &launch,
            &home.staged(),
            Staging::Always,
            BuildOutput::LogOnly,
            None,
        );
        let lock = fs::read_to_string(home.project().join("Cargo.lock"))?;
        let left = ["kept-locks", "kept-locks.old"].map(|name| home.root().join(name).exists());
        Ok((built.is_err(), lock, left))
    })();
    fs::remove_dir_all(&root).ok();
    let after = after.map_err(|why| why.to_string());
    assert_eq!(after, Ok((true, "user's lock".to_owned(), [false, false])));
}

/// Edge cases of legacy `kept-locks` recovery: missing `project/` with a
/// populated backup, empty active backup clearing stale safe-build locks
/// (or leaving a new home without `project/`), `.old`/`.tmp` without an
/// active backup leaving `project/` untouched, and a failed active backup
/// failing closed without discarding `kept-locks/`.
#[test]
fn recover_kept_locks_handles_missing_project_empty_backup_and_failure() {
    let root = std::env::temp_dir().join(format!("rig-recover-edges-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let result = (|| -> Result<()> {
        // 1. Populated kept-locks with project/ absent creates project/ and restores both files.
        let h1 = Home::at(root.join("missing-project"));
        fs::create_dir_all(h1.root().join("kept-locks"))?;
        fs::create_dir_all(h1.root().join("kept-locks.tmp"))?;
        fs::write(h1.root().join("kept-locks/Cargo.lock"), "restored lock")?;
        fs::write(
            h1.root().join("kept-locks/Cargo.lock.seed"),
            "restored seed",
        )?;
        recover_kept_locks(&h1)?;
        assert_eq!(
            fs::read_to_string(h1.project().join("Cargo.lock"))?,
            "restored lock"
        );
        assert_eq!(
            fs::read_to_string(h1.project().join("Cargo.lock.seed"))?,
            "restored seed"
        );
        assert!(!h1.root().join("kept-locks").exists());
        assert!(h1.root().join("kept-locks.old").exists());

        // 2. Empty active kept-locks removes stale project locks (safe-build pins on a new home).
        let h2 = Home::at(root.join("empty-clears-stale"));
        fs::create_dir_all(h2.root().join("kept-locks"))?;
        fs::create_dir_all(h2.project())?;
        fs::write(h2.project().join("Cargo.lock"), "stale safe lock")?;
        fs::write(h2.project().join("Cargo.lock.seed"), "stale safe seed")?;
        recover_kept_locks(&h2)?;
        assert!(!h2.project().join("Cargo.lock").exists());
        assert!(!h2.project().join("Cargo.lock.seed").exists());
        assert!(!h2.root().join("kept-locks").exists());

        // 3. Empty active kept-locks on a home without project/ does not create project/.
        let h3 = Home::at(root.join("empty-new-home"));
        fs::create_dir_all(h3.root().join("kept-locks"))?;
        recover_kept_locks(&h3)?;
        assert!(!h3.project().exists());
        assert!(!h3.root().join("kept-locks").exists());

        // 4. Only .old/.tmp without active kept-locks leaves project/ locks untouched.
        let h4 = Home::at(root.join("only-retired"));
        fs::create_dir_all(h4.root().join("kept-locks.old"))?;
        fs::create_dir_all(h4.root().join("kept-locks.tmp"))?;
        fs::create_dir_all(h4.project())?;
        fs::write(h4.project().join("Cargo.lock"), "current lock")?;
        recover_kept_locks(&h4)?;
        assert_eq!(
            fs::read_to_string(h4.project().join("Cargo.lock"))?,
            "current lock"
        );

        // 5. Failed active recovery (non-directory kept-locks) fails compile closed at Build.
        let h5 = Home::at(root.join("fail-closed"));
        fs::create_dir_all(h5.root())?;
        fs::write(h5.root().join("kept-locks"), "not a dir")?;
        let launch = crate::test_launch(&h5, Path::new("/opt/rig/bin/rig"))?;
        let Err(failure) = compile(
            &launch,
            &h5.staged(),
            Staging::Always,
            BuildOutput::LogOnly,
            None,
        ) else {
            return Err("failed active recovery must fail closed".into());
        };
        assert_eq!(failure.at, FailedAt::Build);
        assert!(
            failure.reason.contains("could not be put back"),
            "{}",
            failure.reason
        );
        assert!(h5.root().join("kept-locks").exists());
        assert!(!h5.project().exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            // 6. Dangling backup symlink fails recovery instead of looking absent,
            // and leaves project/ uncreated so first-home skill setup still runs.
            let h6 = Home::at(root.join("dangling-backup"));
            fs::create_dir_all(h6.root().join("kept-locks"))?;
            symlink(
                root.join("does-not-exist"),
                h6.root().join("kept-locks/Cargo.lock"),
            )?;
            assert!(recover_kept_locks(&h6).is_err());
            assert!(h6.root().join("kept-locks").exists());
            assert!(!h6.project().exists());

            // 7. Destination symlink is replaced whole rather than overwritten through.
            let h7 = Home::at(root.join("dest-symlink"));
            fs::create_dir_all(h7.root().join("kept-locks"))?;
            fs::create_dir_all(h7.project())?;
            let outside = root.join("outside-file");
            fs::write(&outside, "untouched")?;
            fs::write(h7.root().join("kept-locks/Cargo.lock"), "restored")?;
            symlink(&outside, h7.project().join("Cargo.lock"))?;
            recover_kept_locks(&h7)?;
            assert_eq!(fs::read_to_string(&outside)?, "untouched");
            assert_eq!(
                fs::read_to_string(h7.project().join("Cargo.lock"))?,
                "restored"
            );

            // 8. Aliased safe-project -> project with active empty kept-locks is
            // rejected by compile() before recovery touches locks or the backup.
            let h8 = Home::at(root.join("aliased-projects"));
            fs::create_dir_all(h8.project())?;
            fs::write(h8.project().join("Cargo.lock"), "keep me")?;
            fs::create_dir_all(h8.root().join("kept-locks"))?;
            symlink(h8.project(), project::safe_project(&h8))?;
            let launch8 = crate::test_launch(&h8, Path::new("/opt/rig/bin/rig"))?;
            let Err(err8) = compile(
                &launch8,
                &h8.staged(),
                Staging::Always,
                BuildOutput::LogOnly,
                None,
            ) else {
                return Err("aliased projects must fail compile".into());
            };
            assert!(
                err8.reason
                    .contains(&project::safe_project(&h8).display().to_string())
                    && err8.reason.contains(&h8.project().display().to_string()),
                "{}",
                err8.reason
            );
            assert_eq!(
                fs::read_to_string(h8.project().join("Cargo.lock"))?,
                "keep me"
            );
            assert!(h8.root().join("kept-locks").exists());

            // 9. Dangling project -> safe-project symlink is rejected by compile_safe()
            // before safe-project/ is created.
            let h9 = Home::at(root.join("dangling-alias"));
            fs::create_dir_all(h9.root())?;
            symlink(project::safe_project(&h9), h9.project())?;
            let mut launch9 = crate::test_launch(&h9, Path::new("/opt/rig/bin/rig"))?;
            launch9.source = Some(rig_harness_protocol::launch::AbsPath::new(
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../..")
                    .canonicalize()?,
            )?);
            let Err(err9) = compile_safe(&launch9, BuildOutput::LogOnly) else {
                return Err("dangling project alias must fail compile_safe".into());
            };
            assert!(
                err9.reason
                    .contains(&project::safe_project(&h9).display().to_string())
                    && err9.reason.contains(&h9.project().display().to_string()),
                "{}",
                err9.reason
            );
            assert!(!project::safe_project(&h9).exists());
        }
        Ok(())
    })();
    fs::remove_dir_all(&root).ok();
    assert!(result.is_ok(), "{result:?}");
}

/// A safe build that fails logs to its own log, and the failed build's
/// `build.log` stays as it was.
#[test]
fn a_safe_build_logs_apart_from_build_log() {
    let root = std::env::temp_dir().join(format!("rig-safe-log-{}", std::process::id()));
    fs::remove_dir_all(&root).ok();
    let home = Home::at(&root);
    let logs = (|| -> Result<_> {
        fs::create_dir_all(home.root())?;
        fs::write(home.build_log(), "the broken build's output\n")?;
        let mut launch = crate::test_launch(&home, Path::new("/opt/rig/bin/rig"))?;
        launch.source = Some(rig_harness_protocol::launch::AbsPath::new(
            root.join("not-a-checkout"),
        )?);
        let built = compile_safe(&launch, BuildOutput::LogOnly).map_err(|failure| failure.log);
        Ok((
            built,
            fs::read_to_string(home.build_log())?,
            fs::read_to_string(safe_log(&home))?,
        ))
    })();
    fs::remove_dir_all(&root).ok();
    let logs = logs.map_err(|why| why.to_string());
    let Ok((built, build_log, safe_build_log)) = logs else {
        return assert!(logs.is_ok(), "{logs:?}");
    };
    assert_eq!(built, Err(safe_log(&home)));
    assert_eq!(build_log, "the broken build's output\n");
    assert!(
        safe_build_log.contains("is not a rig checkout"),
        "{safe_build_log}"
    );
}

#[test]
fn a_plugin_on_another_bevy_is_told_first_which_version_to_write() {
    let message = foreign_bevy("my_plugin", "MyPlugin", "0.19.0");
    let first = message.split(". ").next().unwrap_or_default();
    let range = crate::bevy_range();
    assert!(
        first.contains(&format!("\"{range}\"")) && first.contains("my_plugin"),
        "{message}"
    );
    assert!(message.contains("0.19.0") && message.contains("rig plugin remove MyPlugin"));
}

#[test]
fn a_plugin_pinning_another_bevy_is_told_first_which_version_to_write() {
    let pin = "plugin/Cargo.toml:7: [dependencies] bevy_app = \"=0.20.0\"".to_owned();
    let message = pinned_bevy(&"cargo could not resolve", std::slice::from_ref(&pin));
    let first = message.lines().next().unwrap_or_default();
    let range = crate::bevy_range();
    assert!(first.contains(&format!("\"{range}\"")), "{message}");
    assert!(
        message.contains(&pin)
            && message.contains("cargo could not resolve")
            && message.contains(BEVY_VERSION)
            && message.contains("rig plugin remove <type>"),
        "{message}"
    );
}

/// The plugins of an agent with one extra crate, `pinned`, that asks for
/// another Bevy.
fn pinned_plugin(root: &Path) -> config::Plugins {
    let directory = root.join("pinned");
    manifest_at(
        &directory,
        "[package]\nname = \"pinned\"\n\n[dependencies]\nbevy_ecs = \"=0.18.0\"\n",
    );
    let plugin = "pinned::Pinned".to_owned();
    config::Plugins {
        on: vec![plugin.clone()],
        extra: vec![config::Extra {
            plugin,
            krate: "pinned".to_owned(),
            source: config::Source::Path(directory),
        }],
        ..config::Plugins::default()
    }
}

/// With a cargo that records its commands: the Bevy check reads the graph
/// before anything compiles, on every build, also one whose lock did not
/// change, and shows only cargo's progress, whose redrawn frames are not
/// logged. A foreign `bevy_app` or `bevy_ecs` stops the build with rig's
/// advice ahead of cargo's error, even when cargo cannot say who pulled it
/// in. Another foreign Bevy crate may be private to its plugin and is left
/// to cargo and the compiler. A resolve failure that is not about Bevy still
/// shows cargo's error whole, on a line of its own. Run with that cargo first
/// on `PATH` and the caller's progress setting known, in a run of its own.
#[test]
fn a_foreign_bevy_is_refused_before_cargo_compiles_and_the_advice_leads() {
    const PROBE: &str = "RIG_BEVY_FIRST_PROBE";
    let Some(root) = std::env::var_os(PROBE).map(PathBuf::from) else {
        let root = std::env::temp_dir().join(format!("rig-bevy-first-{}", std::process::id()));
        fs::remove_dir_all(&root).ok();
        let bin = root.join("bin");
        let cargo = bin.join("cargo");
        fs::create_dir_all(&bin).ok();
        fs::write(
            &cargo,
            "#!/bin/sh\necho \"$1\" >> \"$0.calls\"\n\
             echo \"$1 [$CARGO_TERM_PROGRESS_WHEN]\" >> \"$0.progress\"\n. \"$0.$1\"\n",
        )
        .ok();
        fs::write(bin.join("cargo.build"), ":\n").ok();
        fs::set_permissions(&cargo, std::fs::Permissions::from_mode(0o755)).ok();
        let path = format!(
            "{}:{}",
            bin.display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let name =
            "build::tests::a_foreign_bevy_is_refused_before_cargo_compiles_and_the_advice_leads";
        let output = std::env::current_exe().and_then(|test| {
            Command::new(test)
                .args(["--exact", name, "--test-threads", "1"])
                .env(PROBE, &root)
                .env("CARGO_TERM_PROGRESS_WHEN", "auto")
                .env("PATH", path)
                .output()
        });
        fs::remove_dir_all(&root).ok();
        let output = output.map(|output| {
            let said = String::from_utf8_lossy(&output.stdout).into_owned();
            (output.status.success() && said.contains("1 passed"), said)
        });
        return assert!(matches!(output, Ok((true, _))), "{output:?}");
    };
    let bin = root.join("bin");
    let home = Home::at(root.join("home"));
    let plugins = pinned_plugin(&root);
    let checkout = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = RigSource::Local(fs::canonicalize(checkout).unwrap_or_default());
    let launch = crate::test_launch(&home, Path::new("/opt/rig/bin/rig"));
    let Ok(launch) = launch else {
        return assert!(launch.is_ok());
    };
    // One build whose `cargo tree` runs `tree`: cargo's commands, what was
    // shown, and the failure.
    let build = |tree: &str| {
        fs::write(bin.join("cargo.tree"), tree).ok();
        fs::remove_file(bin.join("cargo.calls")).ok();
        let shown = Shown::default();
        let mut log =
            BuildLog::create(home.build_log(), BuildOutput::Live, Box::new(shown.clone()));
        let built = compile_logged(
            &launch,
            &home.project(),
            &plugins,
            &source,
            &mut log,
            &crate::prebuilt::script(&home),
            COMMIT,
        );
        let failure = built.err().map(|why| log.fail(FailedAt::Build, &*why));
        let calls = fs::read_to_string(bin.join("cargo.calls")).unwrap_or_default();
        let calls: Vec<String> = calls.lines().map(str::to_owned).collect();
        (calls, shown.text(), failure)
    };

    let warning = "warning: patch `x v1.0.0` was not used in the crate graph";
    let frame = "       Fetch [==>    ] 3 complete; 1 pending";
    let agents_bevy = format!(
        "echo '{warning}' >&2; printf '    Updating crates.io index\\r\\n' >&2; \
         printf '  Downloaded a v1.0.0\\r\\n{frame}\\r' >&2; echo 'bevy_ecs v{BEVY_VERSION}'\n"
    );
    for _ in 0..2 {
        let (calls, shown, failure) = build(&agents_bevy);
        assert_eq!(calls, ["tree", "build"]);
        assert!(failure.is_none(), "{failure:?}");
        // `\r\n` ends one line.
        for line in ["    Updating crates.io index", "  Downloaded a v1.0.0"] {
            assert!(shown.lines().any(|shown| shown == line), "{shown:?}");
        }
        assert!(shown.contains(frame), "{shown}");
        // `cargo build` says it again, in its own turn.
        assert!(!shown.contains(warning), "{shown}");
        let logged = fs::read_to_string(home.build_log()).unwrap_or_default();
        assert!(!logged.contains(warning), "{logged}");
        assert!(logged.contains("Updating crates.io index"), "{logged}");
        assert!(!logged.contains("Fetch"), "{logged}");
    }
    // Both commands take the caller's progress setting, off a terminal.
    let progress = fs::read_to_string(bin.join("cargo.progress")).unwrap_or_default();
    let progress: Vec<&str> = progress.lines().collect();
    assert_eq!(progress, ["tree [auto]", "build [auto]"].repeat(2));

    // Resolved, after good builds that left the same lock.
    let resolved = "case \"$*\" in *--invert*) echo 'pinned v0.1.0' ;; \
                    *) echo 'bevy_ecs v0.18.0' ;; esac\n";
    let (calls, _, failure) = build(resolved);
    assert_eq!(calls, ["tree", "tree"]);
    let told = failure
        .map(|failure| failure.to_string())
        .unwrap_or_default();
    assert!(told.starts_with("plugin `pinned` must write"), "{told}");

    // cargo cannot say who depends on it, as with one version from two sources.
    let ambiguous = "case \"$*\" in *--invert*) echo 'error: specification is ambiguous' >&2; \
                     exit 101 ;; *) echo 'bevy_ecs v0.18.0' ;; esac\n";
    let (calls, shown, failure) = build(ambiguous);
    assert_eq!(calls, ["tree", "tree"]);
    assert!(!shown.contains("ambiguous"), "{shown}");
    let logged = fs::read_to_string(home.build_log()).unwrap_or_default();
    assert_eq!(logged.matches("ambiguous").count(), 1, "{logged}");
    let told = failure
        .map(|failure| failure.to_string())
        .unwrap_or_default();
    assert!(told.starts_with("the agent project pulls in"), "{told}");

    // A private copy beside the agent's own builds, and a compiler error
    // with it is cargo's, as rig says nothing of it.
    let second_reflect =
        format!("echo 'bevy_reflect v0.19.1'; echo 'bevy_reflect v{BEVY_VERSION}'\n");
    let (calls, shown, failure) = build(&second_reflect);
    assert_eq!(calls, ["tree", "build"]);
    assert!(failure.is_none(), "{failure:?}");
    assert!(!shown.contains("must write"), "{shown}");
    let compiler = "error[E0277]: `Uses` is not a `Component`";
    fs::write(
        bin.join("cargo.build"),
        format!("echo '{compiler}' >&2; exit 101\n"),
    )
    .ok();
    let (calls, _, failure) = build(&second_reflect);
    fs::write(bin.join("cargo.build"), ":\n").ok();
    assert_eq!(calls, ["tree", "build"]);
    let errors = failure.map(|failure| failure.errors).unwrap_or_default();
    assert_eq!(errors.first().map(String::as_str), Some(compiler));

    let conflict = real(PIN_CONFLICT);
    let unresolvable =
        format!("echo '    Updating crates.io index' >&2; echo '{conflict}' >&2; exit 101\n");
    let (calls, shown, failure) = build(&unresolvable);
    assert_eq!(calls, ["tree"]);
    assert!(shown.contains("Updating crates.io index"), "{shown}");
    assert!(!shown.contains("failed to select"), "{shown}");
    let logged = fs::read_to_string(home.build_log()).unwrap_or_default();
    assert!(logged.contains("failed to select"), "{logged}");
    let told = failure
        .map(|failure| failure.to_string())
        .unwrap_or_default();
    assert!(told.starts_with("a plugin must write"), "{told}");

    let unrelated = "error: no matching package named `serde` found\n\nCaused by:\n  offline\n";
    let (calls, shown, failure) = build(&format!(
        "echo '{warning}' >&2; printf '{frame}\\r' >&2; printf '{unrelated}' >&2; exit 101\n"
    ));
    assert_eq!(calls, ["tree"]);
    assert!(
        shown.contains(unrelated) && shown.contains(warning),
        "{shown}"
    );
    // A frame cargo drew on its own does not share the held text's line.
    assert!(shown.lines().any(|line| line == warning), "{shown:?}");
    let explanation = failure.as_ref().and_then(BuildFailure::explanation);
    assert_eq!(explanation, None);
    let told = failure
        .map(|failure| failure.to_string())
        .unwrap_or_default();
    assert!(told.contains("no matching package named `serde`"), "{told}");

    // A lone `\r` ends a held line, as it ends a live one.
    let (calls, shown, failure) =
        build("printf 'warning: retrying\\rerror: registry unavailable\\r' >&2; exit 101\n");
    assert_eq!(calls, ["tree"]);
    assert!(!shown.contains('\r'), "{shown:?}");
    assert!(
        shown
            .lines()
            .any(|line| line == "error: registry unavailable"),
        "{shown:?}"
    );
    let errors = failure.map(|failure| failure.errors).unwrap_or_default();
    assert_eq!(
        errors.first().map(String::as_str),
        Some("error: registry unavailable")
    );
}

/// With a prebuilt agent installed under `RIG_SOURCE`-free registry mode and
/// no `cargo` on `PATH`, `compile_logged` writes the wrapper script without
/// running cargo; when `rig-inspect` is enabled, it fails with an `Explained`
/// error naming the plugin, `https://rustup.rs`, and `rig plugin disable`.
#[cfg(unix)]
#[test]
fn compile_logged_writes_prebuilt_script_or_explains_missing_cargo() {
    const PROBE: &str = "RIG_PREBUILT_BUILD_PROBE";
    let Some(root) = std::env::var_os(PROBE).map(PathBuf::from) else {
        let root = std::env::temp_dir().join(format!("rig-prebuilt-build-{}", std::process::id()));
        fs::remove_dir_all(&root).ok();
        let empty_path = root.join("empty-path");
        fs::create_dir_all(&empty_path).ok();
        let name = "build::tests::compile_logged_writes_prebuilt_script_or_explains_missing_cargo";
        let output = std::env::current_exe().and_then(|test| {
            Command::new(test)
                .args(["--exact", name, "--test-threads", "1"])
                .env(PROBE, &root)
                .env("PATH", &empty_path)
                .output()
        });
        fs::remove_dir_all(&root).ok();
        let output = output.map(|output| {
            let said = String::from_utf8_lossy(&output.stdout).into_owned();
            (output.status.success() && said.contains("1 passed"), said)
        });
        return assert!(matches!(output, Ok((true, _))), "{output:?}");
    };
    let home = Home::at(root.join("home"));
    let prefix = root.join("prefix");
    let launcher = prefix.join("bin/rig");
    let agent = prefix.join("libexec/rig").join(format!(
        "agent-{}{}",
        crate::VERSION,
        std::env::consts::EXE_SUFFIX
    ));
    for path in [&launcher, &agent] {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).ok();
        }
        fs::write(path, "#!/bin/sh\nexit 0\n").ok();
        fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).ok();
    }
    let launch = crate::test_launch(&home, &launcher);
    let Ok(launch) = launch else {
        return assert!(launch.is_ok());
    };
    let mut plugins = project::defaults();
    let mut log = BuildLog::create(home.build_log(), BuildOutput::LogOnly, Box::new(Vec::new()));
    let script_path = crate::prebuilt::script(&home);
    let ok = compile_logged(
        &launch,
        &home.project(),
        &plugins,
        &RigSource::Registry,
        &mut log,
        &script_path,
        "",
    );
    assert_eq!(ok.ok(), Some(script_path.clone()));
    assert!(script_path.is_file());

    plugins.on.push("rig_inspect::InspectPlugin".to_owned());
    let err = compile_logged(
        &launch,
        &home.project(),
        &plugins,
        &RigSource::Registry,
        &mut log,
        &script_path,
        "",
    );
    assert!(err.is_err(), "expected missing cargo failure");
    let Some(failure) = err.err() else { return };
    assert!(failure.is::<Explained>(), "{failure}");
    let msg = failure.to_string();
    assert!(msg.contains("rig_inspect::InspectPlugin"), "{msg}");
    assert!(msg.contains("https://rustup.rs"), "{msg}");
    assert!(
        msg.contains("rig plugin disable rig_inspect::InspectPlugin"),
        "{msg}"
    );
}
