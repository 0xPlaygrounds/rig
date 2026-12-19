#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures run programs and touch files of their own"
)]

use rig_harness_protocol::fake_agent::{self, Step};

use super::*;
use crate::test_launch as at;
#[cfg(unix)]
use crate::test_support::{TempDir, assert_probe_passes, need, write_script};
use crate::test_support::{TempHome, need_ok};

/// A step of the test's own shell commands.
#[cfg(unix)]
fn sh(commands: &str) -> Step {
    Step::Shell(commands.to_owned())
}

/// Notes the session the agent runs in `RIG_HOME/last`.
#[cfg(unix)]
const MARK: &str = "echo \"$RIG_SESSION\" > \"$RIG_HOME/last\"";

/// Marks the agent's session saved.
#[cfg(unix)]
const SAVE: &str = "touch \"$RIG_HOME/sessions/$RIG_SESSION/saved\"";

/// The launcher path the tests' runs pass on: no file, so never replaced.
#[cfg(unix)]
const NO_LAUNCHER: &str = "/nonexistent/rig";

/// Notes each start's session, why it started and its notice in `RIG_HOME/started`.
#[cfg(unix)]
const LOG_START: &str = "echo \"$RIG_SESSION $RIG_START $RIG_NOTICE\" >> \"$RIG_HOME/started\"";

/// Notes each start's session in `RIG_HOME/started`.
#[cfg(unix)]
const LOG_SESSION: &str = "echo \"$RIG_SESSION\" >> \"$RIG_HOME/started\"";

/// Renames a new file over the agent's launcher, as `rig update` does.
#[cfg(unix)]
const REPLACE_LAUNCHER: &str =
    "echo new > \"$RIG_LAUNCHER.new\"; mv \"$RIG_LAUNCHER.new\" \"$RIG_LAUNCHER\"";

/// The refusal of a session an older rig saved.
#[cfg(unix)]
fn too_old() -> AgentEnd {
    AgentEnd::Refused("too old.".to_owned())
}

#[cfg(unix)]
fn no_launcher(home: &Home) -> Result<Launch, Box<dyn Error>> {
    at(home, Path::new(NO_LAUNCHER))
}

#[cfg(unix)]
fn select_no_launcher(
    home: &Home,
    session: &SessionId,
    run: &RunDir,
) -> Result<Running, Box<dyn Error>> {
    select(&no_launcher(home)?, session, run, None)
}

#[cfg(unix)]
fn print_hi() -> Invocation {
    Invocation {
        print: Some("hi".to_owned()),
        ..Invocation::default()
    }
}

#[cfg(unix)]
fn write_both_builds(home: &Home, script: &str) -> Result<(), Box<dyn Error>> {
    fs::write(home.staged(), script)?;
    fs::write(home.good(), script)?;
    Ok(())
}

#[cfg(unix)]
fn make_launcher(home: &Home) -> Result<PathBuf, Box<dyn Error>> {
    let dir = home.root().join("launcher");
    fs::create_dir_all(&dir)?;
    let launcher = dir.join("rig");
    fs::write(&launcher, "old")?;
    Ok(launcher)
}

#[cfg(unix)]
fn run_claimed(
    home: &Home,
    start: Start,
    invocation: Invocation,
    headless: bool,
) -> Result<Ended, Box<dyn Error>> {
    let run = locks::hold_run(home)?;
    run_agent_with(
        home,
        no_launcher(home)?,
        run.dir(),
        start,
        None,
        invocation,
        headless,
    )
}

#[cfg(unix)]
fn session_names(home: &Home) -> Result<Vec<String>, Box<dyn Error>> {
    Ok(fs::read_dir(home.sessions())?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .collect())
}

#[cfg(unix)]
fn describe_stub(flags: &str) -> String {
    format!(
        "[ -n \"$RIG_DESCRIBE\" ] && {{ printf 'rig-describe 1\\n{flags}' > \"$RIG_DESCRIBE\"; exit 0; }}"
    )
}

#[cfg(unix)]
fn read_home(home: &Home, name: &str) -> String {
    fs::read_to_string(home.root().join(name)).unwrap_or_default()
}

#[cfg(unix)]
fn saved_in(home: &Home, dir: &Path) -> Result<(SessionId, SessionDir), Box<dyn Error>> {
    let (id, session) = home.new_session()?;
    session.mark_saved()?;
    session.set_working_directory(dir)?;
    Ok((id, session))
}

#[cfg(unix)]
fn resume_args(id: &SessionId) -> Vec<String> {
    vec!["--resume".to_owned(), id.to_string()]
}

#[cfg(unix)]
fn run_agent_with(
    home: &Home,
    launch: Launch,
    run: &RunDir,
    start: Start,
    here: Option<&Path>,
    invocation: Invocation,
    headless: bool,
) -> Result<Ended, Box<dyn Error>> {
    let (claimed, _) = claim(home, start, here)?;
    let running = select(&launch, &claimed.id, run, None)?;
    run_agent(launch, run, invocation, headless, claimed, running)
}

#[cfg(unix)]
#[test]
fn only_a_failure_says_the_agent_stopped_and_only_a_saved_session_is_offered_to_resume() {
    use std::os::unix::process::ExitStatusExt;

    let status = |code: i32| ExitStatus::from_raw(code << 8);
    let failed = AgentEnd::of_status(status(1));
    let log = Some(Path::new("/home/.rig/sessions/s/agent.log"));
    let saved = stopped(&failed, status(1), Some("rig --resume 1-2"), false, log);
    assert!(
        saved.is_some_and(|saved| saved.contains("`rig --resume 1-2` resumes")),
        "a failure offers to resume"
    );
    let expected = "The agent stopped (exit status: 1). Log: /home/.rig/sessions/s/agent.log";
    assert_eq!(
        stopped(&failed, status(1), None, false, log).as_deref(),
        Some(expected)
    );
    assert_eq!(
        stopped(&failed, status(1), None, false, None).as_deref(),
        Some("The agent stopped (exit status: 1).")
    );
    let killed = ExitStatus::from_raw(9);
    let crashed = stopped(&AgentEnd::of_status(killed), killed, None, false, log);
    assert!(crashed.is_some_and(|said| said.starts_with("The agent stopped (signal: 9")));
    let refused = AgentEnd::Refused("plain.".to_owned());
    let code = status(i32::from(REFUSED_EXIT_CODE));
    assert_eq!(stopped(&refused, code, None, false, log), None);
    assert_eq!(
        stopped(&refused, code, None, true, log).as_deref(),
        Some("rig: plain.")
    );
    let signalled = status(i32::from(SIGNAL_EXIT_CODE));
    assert_eq!(
        stopped(
            &AgentEnd::Signal,
            signalled,
            Some("rig --resume 1-2"),
            false,
            log
        )
        .as_deref(),
        Some("To resume this session: rig --resume 1-2")
    );
    assert_eq!(
        stopped(&AgentEnd::Signal, signalled, None, false, log),
        None
    );
}

/// The resume command for a session named `name`, beside a second saved
/// session named `other`, in a home of the test's own named `test`; and
/// the session's id.
fn resume_named(test: &str, name: &str, other: &str) -> Option<(Option<String>, SessionId)> {
    let home = TempHome::new("rig-resume", test);
    let named = |name: &str| -> Result<SessionId, Box<dyn Error>> {
        let (id, session) = home.new_session()?;
        session.mark_saved()?;
        fs::write(session.path().join("name"), name)?;
        Ok(id)
    };
    let id = named(name).and_then(|id| named(other).map(|_| id)).ok()?;
    Some((resume_command(&home, &id, false, false), id))
}

#[test]
fn a_resume_command_names_the_session_quoted_or_by_its_id() {
    for (test, name, shown) in [
        ("plain", "fix tests", "'fix tests'"),
        ("apostrophe", "it's done", r"'it'\''s done'"),
        (
            "metacharacters",
            "a $(b) `c` | d; e & *",
            "'a $(b) `c` | d; e & *'",
        ),
        ("trimmed", "  padded\n", "'padded'"),
    ] {
        let command = resume_named(test, name, "other").and_then(|(command, _)| command);
        assert_eq!(command, Some(format!("rig --resume {shown}")), "{name:?}");
    }
    for (test, name, other) in [
        ("duplicate", "same", "same"),
        ("dash", "-p", "other"),
        ("control", "a\tb", "other"),
        ("newline", "a\nb", "other"),
        ("bidi", "a\u{202e}b", "other"),
        ("tag", "a\u{e0041}b", "other"),
        ("line-separator", "a\u{2028}b", "other"),
        ("variation-selector", "a\u{fe0f}b", "other"),
        ("id-shaped", "2026-10-25", "other"),
    ] {
        let id = resume_named(test, name, other)
            .map(|(command, id)| (command, format!("rig --resume {id}")));
        assert!(
            id.as_ref()
                .is_some_and(|(command, id)| command.as_ref() == Some(id)),
            "{name:?}: {id:?}"
        );
    }
}

/// How an interactive run of a new session ends whose agent takes the
/// steps `starts` (one list per start, [`fake_agent::script`]); and the
/// session the run ended in.
#[cfg(unix)]
fn interactive(test: &str, starts: &[&[Step]], headless: bool) -> Option<(Ended, SessionId)> {
    let home = builds(&format!("interactive-{test}"), "", "");
    let ended = (|| -> Result<_, Box<dyn Error>> {
        // The good build only: a trial that never says it started is rolled back.
        fs::remove_file(home.staged())?;
        fs::write(home.good(), fake_agent::script(starts))?;
        let ended = run_claimed(&home, Start::New, Invocation::default(), headless)?;
        let last = fs::read_to_string(home.root().join("last"))?;
        Ok((ended, last.trim().parse()?))
    })();
    ended.ok()
}

/// A clean exit of a saved session, after `/new` switched to it, says how
/// to resume the session it ended in; an unsaved session, a headless run
/// and an agent that never said it started say nothing.
#[cfg(unix)]
#[test]
fn a_clean_exit_says_how_to_resume_the_session_it_ended_in() {
    let saved: &[&[Step]] = &[
        &[
            sh(MARK),
            Step::Ready,
            sh(SAVE),
            Step::End(AgentEnd::Switch(None)),
        ],
        &[sh(MARK), Step::Ready, sh(SAVE)],
    ];
    let said = interactive("clean", saved, false)
        .map(|(ended, id)| (ended, format!("To resume this session: rig --resume {id}")));
    assert!(
        said.as_ref()
            .is_some_and(|(ended, said)| ended.code == ExitCode::SUCCESS
                && ended.said.as_ref() == Some(said)),
        "{said:?}"
    );
    let quiet = |test: &str, agent: &[Step], headless: bool| {
        let ended = interactive(test, &[agent], headless).map(|(ended, _)| ended);
        assert!(
            matches!(&ended, Some(Ended { code, screen, said: None, reexec: None }) if *code == ExitCode::SUCCESS && !screen.taken),
            "{test}: {ended:?}"
        );
    };
    quiet("unsaved", &[sh(MARK), Step::Ready], false);
    quiet("headless", &[sh(MARK), Step::Ready, sh(SAVE)], true);
    quiet("never-started", &[sh(MARK), sh(SAVE)], false);
}

/// A failed exit of a saved session says how to resume it only when its
/// agent said it started.
#[cfg(unix)]
#[test]
fn a_failed_exit_offers_the_resume_only_after_the_agent_started() {
    let offers = |test: &str, ready: bool| {
        let agent = [sh(MARK), sh(SAVE)]
            .into_iter()
            .chain(ready.then_some(Step::Ready))
            .chain([Step::Exit(3)])
            .collect::<Vec<_>>();
        interactive(test, &[&agent], false).map(|(ended, id)| {
            let offered = ended
                .said
                .is_some_and(|said| said.contains(&format!("`rig --resume {id}`")));
            (ended.code, offered)
        })
    };
    let failed = ExitCode::from(3);
    assert_eq!(offers("failed-started", true), Some((failed, true)));
    assert_eq!(offers("failed-never-started", false), Some((failed, false)));
}

/// The process groups an agent leaves running when it dies without stopping
/// them, such as on `SIGKILL`, are killed once it is gone; one it leaves
/// for a reload is not, nor a listed one whose leader lacks the mark of a
/// process the agent started (an id since given to another process).
/// Sessions start through Perl's `setsid`, which macOS has too.
#[cfg(unix)]
#[test]
fn groups_the_agent_left_are_killed_after_it_dies_and_kept_across_a_reload() {
    let notes = TempDir::created("rig-left", "groups");
    let start = format!(
        "cd '{}'
perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' env {}=\"$RIG_RUN/groups\" \\
  sh -c 'sleep 30 & echo $! > child; wait' &
echo $! > marked
while [ ! -s child ]; do sleep 0.01; done
perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' sleep 30 &
echo $! > unmarked
cat marked unmarked > \"$RIG_RUN/groups\"",
        notes.display(),
        rig_harness_protocol::env::PROCESS_LEDGER,
    );
    let killed = format!(
        "cd '{}'
kill -0 \"$(cat marked)\" && touch kept
cat marked unmarked > \"$RIG_RUN/groups\"
kill -KILL $$",
        notes.display(),
    );
    let starts: &[&[Step]] = &[
        &[
            sh(MARK),
            Step::Ready,
            sh(&start),
            Step::End(AgentEnd::Reload),
        ],
        &[sh(MARK), Step::Ready, sh(&killed)],
    ];
    assert!(interactive("left-groups", starts, false).is_some());
    let id = |name: &str| {
        fs::read_to_string(notes.join(name))
            .ok()
            .and_then(|id| id.trim().parse::<u32>().ok())
    };
    let (marked, started, unmarked) = (id("marked"), id("child"), id("unmarked"));
    assert!(marked.is_some() && started.is_some() && unmarked.is_some());
    assert!(notes.join("kept").exists(), "killed on the reload");
    let alive = |pid: u32| {
        Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output()
            .is_ok_and(|state| {
                let state = String::from_utf8_lossy(&state.stdout);
                !state.trim().is_empty() && !state.trim_start().starts_with('Z')
            })
    };
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let any_alive = || marked.is_some_and(alive) || started.is_some_and(alive);
    while any_alive() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!any_alive());
    assert!(unmarked.is_some_and(alive));
    if let Some(unmarked) = unmarked {
        Command::new("kill").arg(unmarked.to_string()).status().ok();
    }
}

/// A home whose staged build is `trial` and whose good build is `good`:
/// shell scripts that add their name to the home's `ran` file and then run
/// their body, which may use the launcher's environment.
#[cfg(unix)]
fn builds(name: &str, trial: &str, good: &str) -> TempHome {
    let home = TempHome::new("rig-launch", name);
    for (path, which, body) in [(home.staged(), "trial", trial), (home.good(), "good", good)] {
        write_script(&path, &format!("echo {which} >> \"$RIG_HOME/ran\"\n{body}")).ok();
    }
    home
}

/// Launches a new session of `home` as a one-shot run, and returns its exit
/// code, the builds that ran, in order, and the one that is now the good
/// build.
#[cfg(unix)]
fn one_shot(home: &Home) -> (Option<ExitCode>, String, String) {
    let code = run_claimed(home, Start::New, print_hi(), true)
        .map(|ended| ended.code)
        .ok();
    let ran = fs::read_to_string(home.root().join("ran")).unwrap_or_default();
    let good = fs::read_to_string(home.good()).unwrap_or_default();
    let good = ["trial", "good"]
        .into_iter()
        .find(|which| good.contains(&format!("echo {which}")))
        .unwrap_or_default();
    (code, ran, good.to_owned())
}

#[cfg(unix)]
#[test]
fn a_one_shot_run_is_never_run_again_on_the_previous_build() {
    let home = builds("early", "exit 3", "exit 0");
    let (code, ran, good) = one_shot(&home);
    assert_eq!(ran, "trial\n", "the previous build ran too");
    assert_eq!((code, good.as_str()), (Some(ExitCode::from(3)), "good"));
    // A build that said it started is kept, whatever its exit.
    let ready = fake_agent::commands(&[Step::Ready, Step::Exit(1)]);
    let home = builds("ready", &ready, "exit 0");
    let (code, ran, good) = one_shot(&home);
    assert_eq!(ran, "trial\n");
    assert_eq!((code, good.as_str()), (Some(ExitCode::from(1)), "trial"));
}

/// A staged build that is a directory, a symlink loop, a file that cannot
/// be read, one that may not be run, one that is no program or a script
/// without `#!` is no build: the start runs the good build instead of
/// failing on it, and never hands the file to a shell.
#[cfg(unix)]
#[test]
fn a_staged_file_that_is_no_build_starts_the_good_build() {
    use std::os::unix::fs::PermissionsExt;
    for broken in [
        "directory",
        "loop",
        "unreadable",
        "not-a-program",
        "not-executable",
        "no-shebang",
    ] {
        let home = builds(&format!("staged-{broken}"), "exit 3", "exit 0");
        let staged = home.staged();
        match broken {
            "directory" => fs::remove_file(&staged).and_then(|()| fs::create_dir_all(&staged)),
            "loop" => {
                fs::remove_file(&staged).and_then(|()| std::os::unix::fs::symlink(&staged, &staged))
            }
            "unreadable" => fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o000)),
            "not-executable" => {
                fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o644))
            }
            "no-shebang" => fs::write(
                &staged,
                format!("echo trial >> '{}'\n", home.root().join("ran").display()),
            ),
            _ => fs::write(&staged, [0x7f, b'E', b'L', b'F', 0, 0xff, 0xfe, 0]),
        }
        .ok();
        let (code, ran, _) = one_shot(&home);
        assert_eq!(
            (code, ran.as_str()),
            (Some(ExitCode::SUCCESS), "good\n"),
            "{broken}"
        );
    }
}

/// A start whose settings name a plugin rig does not know, or a local
/// crate that is not there or whose `Cargo.toml` is not TOML, refuses,
/// naming the mistake and the fix, and runs no build: the previous one was
/// built from other settings.
#[cfg(unix)]
#[test]
fn an_unknown_plugin_refuses_the_start_instead_of_running_the_previous_build() {
    let plugin = "rig_basics::gone::GonePlugin";
    for (name, settings, said) in [
        (
            "unknown-plugin",
            format!("[plugins]\nenable = [\"{plugin}\"]\n"),
            format!("unknown plugin `{plugin}`"),
        ),
        (
            "missing-crate",
            "[[plugins.extra]]\ncrate = \"gone\"\npath = \"plugins/gone\"\nplugin = \"gone::GonePlugin\"\n"
                .to_owned(),
            "plugins/gone/Cargo.toml: No such file or directory".to_owned(),
        ),
        (
            "malformed-crate",
            "[[plugins.extra]]\ncrate = \"bad\"\npath = \"plugins/bad\"\nplugin = \"bad::BadPlugin\"\n"
                .to_owned(),
            "is not TOML: TOML parse error".to_owned(),
        ),
    ] {
        let home = builds(name, "exit 0", "exit 0");
        fs::write(home.settings(), settings).ok();
        fs::create_dir_all(home.root().join("plugins/bad")).ok();
        fs::write(home.root().join("plugins/bad/Cargo.toml"), "[package\n").ok();
        let started = no_launcher(&home)
            .and_then(|launch| run(launch, &["-p".to_owned(), "hi".to_owned()], false))
            .map_err(|why| why.to_string());
        let ran = fs::read_to_string(home.root().join("ran")).unwrap_or_default();
        assert_eq!(ran, "", "a build ran for {name}");
        assert!(
            matches!(&started, Err(why) if why.contains(&said) && why.contains("take")),
            "{started:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn a_build_without_a_report_is_described_once_and_the_command_line_read_against_it() {
    let describe = "[ -n \"$RIG_DESCRIBE\" ] || exit 0
echo described >> \"$RIG_HOME/../../../../described\"
printf 'rig-describe 1\\ncommand\\tstats\\t-\\theadless\\tsession\\tCount\\n' > \"$RIG_DESCRIBE\"";
    let home = builds("report", describe, "exit 0");
    let run = RunDir::at(home.runs().join("report"));
    let session = SessionId::generate();
    let staged = need_ok!(select_no_launcher(&home, &session, &run));
    let again = need_ok!(build::described(
        &need_ok!(no_launcher(&home)),
        &staged.current.executable,
    ));
    let old = need_ok!(select_no_launcher(&home, &session, &run));
    let first = staged.current.description.clone();
    let described = fs::read_to_string(home.root().join("described")).unwrap_or_default();
    assert!(first.command("stats").is_some(), "{first:?}");
    assert_eq!((first.clone(), described.as_str()), (again, "described\n"));
    assert_eq!(old.current.description, AgentDescription::default());
    let unknown = first.invocation(&["statz"]).err().unwrap_or_default();
    assert!(
        unknown.ends_with("commands: build, update, plugin, help, help-agents, stats"),
        "{unknown}"
    );
}

/// A run that failed before its session saved anything, such as one
/// refused, leaves no session directory; its text log stays in the
/// launcher's run directory, where the launcher points.
#[cfg(unix)]
#[test]
fn a_failed_run_leaves_no_unsaved_session_but_its_log() {
    let failing = fake_agent::commands(&[
        Step::Ready,
        sh("echo refused > \"$RIG_HOME/sessions/$RIG_SESSION/agent.log\""),
        Step::Exit(2),
    ]);
    let home = builds("unsaved", &failing, "exit 0");
    let run = need_ok!(locks::hold_run(&home));
    let (claimed, _) = need_ok!(claim(&home, Start::New, None));
    let running = need_ok!(select_no_launcher(&home, &claimed.id, run.dir()));
    let session = home.session(&claimed.id);
    let code = need_ok!(run_agent(
        need_ok!(no_launcher(&home)),
        run.dir(),
        print_hi(),
        true,
        claimed,
        running,
    ))
    .code;
    let log = fs::read_to_string(run.dir().log()).ok();
    assert_eq!(
        (code, session.path().exists(), log),
        (ExitCode::from(2), false, Some("refused\n".to_owned()))
    );
}

/// A refused run of a saved session, such as a `/resume` of one an older
/// rig saved, logged into the launcher's run directory: the launcher
/// names that log, not the session's, which earlier runs wrote.
#[cfg(unix)]
#[test]
fn a_refused_run_of_a_saved_session_names_the_log_of_the_run() {
    let home = TempHome::new("rig-refused", "log");
    let run = need_ok!(locks::hold_run(&home));
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    need_ok!(fs::write(session.log(), "earlier runs\n"));
    let (claimed, _) = need_ok!(claim(&home, Start::Resume(id), None));
    let refused = AgentEnd::Refused("refused.".to_owned());
    let named = claimed.leave(run.dir(), &refused);
    assert_eq!(named, run.dir().log());
    assert_eq!(
        need_ok!(fs::read_to_string(session.log())),
        "earlier runs\n"
    );
}

/// A resumed session whose saved directory is gone runs where rig was
/// started, and its start notice names both.
#[cfg(unix)]
#[test]
fn a_resumed_session_whose_directory_is_gone_says_where_it_runs() {
    let home = TempHome::new("rig-gone", "dir");
    let (gone, here) = (home.root().join("gone"), home.root().join("here"));
    let _run = need_ok!(locks::hold_run(&home));
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    need_ok!(session.set_working_directory(&gone));
    need_ok!(fs::create_dir_all(&here));
    let (claimed, _) = need_ok!(claim(&home, Start::Resume(id), Some(&here)));
    let moved = format!(
        "The session's directory {} is gone, so it runs in {}.",
        gone.display(),
        here.display()
    );
    assert_eq!(
        (claimed.directory.clone(), claimed.moved.clone()),
        (Some(here), Some(moved))
    );
}

/// A resumed session whose saved directory file cannot be read, here as it
/// is not text, is refused, naming the file, and the file stays: rig does
/// not take the read as no directory and move the session to where it was
/// started.
#[cfg(unix)]
#[test]
fn a_resumed_session_whose_directory_cannot_be_read_is_refused() {
    let home = TempHome::new("rig-unread", "dir");
    let here = home.root().join("here");
    let unreadable = [0xff, 0xfe, b'\n'];
    let _run = need_ok!(locks::hold_run(&home));
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    need_ok!(fs::write(session.directory(), unreadable));
    need_ok!(fs::create_dir_all(&here));
    let claimed = claim(&home, Start::Resume(id), Some(&here))
        .err()
        .map(|failure| failure.to_string());
    assert!(
        claimed
            .as_deref()
            .is_some_and(|failure| failure.contains("/directory: ")),
        "{claimed:?}"
    );
    assert_eq!(need_ok!(fs::read(session.directory())), unreadable);
}

/// A `/resume` of a session whose run is refused, such as one an older rig
/// saved, goes back to the session it left, told why, instead of ending.
#[cfg(unix)]
#[test]
fn a_refused_switch_goes_back_to_the_session_it_left() {
    let home = builds("switch-back", "", "");
    let (left, refused) = (
        need_ok!(home.saved_session()),
        need_ok!(home.saved_session()),
    );
    let log = || sh(LOG_START);
    let agent = fake_agent::script(&[
        &[
            log(),
            Step::Ready,
            Step::End(AgentEnd::Switch(Some(refused.clone()))),
        ],
        &[log(), Step::Ready, Step::End(too_old())],
        &[log(), Step::Ready],
    ]);
    need_ok!(write_both_builds(&home, &agent));
    let ended = need_ok!(run_claimed(
        &home,
        Start::Resume(left.clone()),
        Invocation::default(),
        false,
    ));
    assert_eq!(ended.code, ExitCode::SUCCESS);
    assert_eq!(
        need_ok!(fs::read_to_string(home.root().join("started"))),
        format!(
            "{left} resumed \n{refused} resumed Resumed the session.\n\
             {left} resumed Could not switch sessions: too old.\n"
        )
    );
}

/// Each start says why it started: a new session, a `/reload` of it, a
/// `/new`, then the previous build after the new one stopped during
/// startup.
#[cfg(unix)]
#[test]
fn each_start_says_why_it_started() {
    let home = builds("reasons", "", "");
    let log = || sh("echo \"$RIG_START\" >> \"$RIG_HOME/starts\"");
    let stage = sh(&format!("cp \"$0\" {}", home.staged().display()));
    let agent = fake_agent::script(&[
        &[log(), Step::Ready, Step::End(AgentEnd::Reload)],
        &[log(), Step::Ready, stage, Step::End(AgentEnd::Switch(None))],
        &[log(), Step::Exit(1)],
        &[log(), Step::Ready],
    ]);
    need_ok!(write_both_builds(&home, &agent));
    let ended = need_ok!(run_claimed(&home, Start::New, Invocation::default(), false));
    assert_eq!(ended.code, ExitCode::SUCCESS);
    assert_eq!(
        need_ok!(fs::read_to_string(home.root().join("starts"))),
        "new\nreloaded\nnew\nrestarted\n"
    );
}

/// A one-shot run whose agent reloads is restarted without the prompt it
/// answered, and run again on the previous build when the reload's new
/// build stops during startup, so the agent hears of the rollback.
#[cfg(unix)]
#[test]
fn a_one_shot_run_that_reloads_carries_on_without_its_prompt() {
    let home = builds("headless-reload", "", "");
    let log = || sh("echo \"$RIG_START $*\" >> \"$RIG_HOME/starts\"");
    let stage = sh(&format!("cp \"$0\" {}", home.staged().display()));
    let agent = fake_agent::script(&[
        &[log(), Step::Ready, stage, Step::End(AgentEnd::Reload)],
        &[log(), Step::Exit(1)],
        &[log(), Step::Ready],
    ]);
    need_ok!(write_both_builds(&home, &agent));
    let ended = need_ok!(run_claimed(&home, Start::New, print_hi(), true));
    assert_eq!(ended.code, ExitCode::SUCCESS);
    assert_eq!(
        need_ok!(fs::read_to_string(home.root().join("starts"))),
        "new --print -- hi\nreloaded --print\nrestarted --print\n"
    );
}

/// A build that describes itself as adding the command `name`.
#[cfg(unix)]
fn describing(name: &str) -> String {
    format!(
        "[ -n \"$RIG_DESCRIBE\" ] || exit 0
printf 'rig-describe 1\\ncommand\\t{name}\\t-\\theadless\\tsession\\tCount\\n' > \"$RIG_DESCRIBE\""
    )
}

/// `rig help` lists what the build a new session starts with adds: the
/// staged one, newer than the good one that ran before.
#[cfg(unix)]
#[test]
fn help_reads_the_build_that_starts_next() {
    let home = builds("help", &describing("new"), &describing("old"));
    let launch = need_ok!(no_launcher(&home));
    for binary in [home.staged(), home.good()] {
        need_ok!(build::described(&launch, &binary));
    }
    let report = last_report(&home).unwrap_or_default();
    assert!(report.command("new").is_some(), "{report:?}");
}

#[test]
fn a_secret_is_read_byte_by_byte_and_ctrl_c_gives_none() {
    let read = |typed: &[u8]| read_secret(&mut &typed[..]).ok().flatten();
    assert_eq!(read(b"ab\x7fc\rleft over"), Some(b"ac".to_vec()));
    assert_eq!(read("pé\x7f".as_bytes()), Some(b"p".to_vec()));
    assert_eq!(read(b"ab\x03\r"), None);
}

/// A trial build stopped by a Ctrl-C the launcher heard before the trial's
/// first frame is not rejected: the build never got its chance. The trial
/// sends SIGINT to this test's process by its pid, which nextest gives the
/// test alone, and never says it is ready.
#[cfg(unix)]
#[test]
fn a_trial_stopped_by_a_heard_ctrl_c_is_not_rejected() {
    let interrupt = format!(
        "[ -n \"$RIG_DESCRIBE\" ] && exit 0; kill -INT {}; sleep 1; exit 130",
        std::process::id()
    );
    let home = builds("heard-ctrl-c", &interrupt, "exit 0");
    need_ok!(run_claimed(&home, Start::New, print_hi(), true));
    assert_eq!(stop::heard(), Some(libc::SIGINT), "the launcher heard it");
    assert!(
        !home.rejected().exists(),
        "the interrupted trial is recorded in bin/rejected"
    );
}

/// Writes an agent's log holding a user message where the default store
/// keeps it, `logs/<agent>.jsonl`, as a session whose saved marker could
/// not be written has it.
fn log_a_conversation(session: &rig_harness_protocol::SessionDir) -> Result<(), Box<dyn Error>> {
    let logs = session.path().join("logs");
    fs::create_dir_all(&logs)?;
    let log = r#"{"seq":0,"n":3,"t":1700000000000,"type":"header","format":"rig-session/2","log":"0a589d65-24d0-42bc-ae72-da7e134a17a6","lineage":1}
{"seq":1,"n":4,"t":1700000000001,"type":"push","entries":[{"message":{"role":"user","content":[{"type":"text","text":"hi"}]},"id":0}]}
"#;
    fs::write(logs.join("0a589d65-24d0-42bc-ae72-da7e134a17a6.jsonl"), log)?;
    Ok(())
}

/// Neither the launcher's leave nor its startup sweep removes a session
/// whose agent logs hold a conversation, though it has no saved marker.
#[test]
fn a_session_with_a_logged_conversation_outlives_the_leave_and_the_sweep() {
    let home = TempHome::new("rig-logged", "conversation");
    let run = need_ok!(locks::hold_run(&home));
    let (claimed, _) = need_ok!(claim(&home, Start::New, None));
    let left = home.session(&claimed.id);
    need_ok!(log_a_conversation(&left));
    claimed.leave(run.dir(), &AgentEnd::Quit);
    let after_leave = left.path().exists();
    locks::sweep(&home);
    assert_eq!(
        (after_leave, left.path().exists()),
        (true, true),
        "(kept by the leave, kept by the sweep)"
    );
}

/// The agent gets the version `rig --version` prints, so its screens show
/// the same.
#[cfg(unix)]
#[test]
fn the_agent_gets_the_launchers_version() {
    let home = builds(
        "version",
        "printf %s \"$RIG_VERSION\" > \"$RIG_HOME-seen\"",
        "exit 0",
    );
    let seen = PathBuf::from(format!("{}-seen", home.root().display()));
    one_shot(&home);
    let version = fs::read_to_string(&seen).unwrap_or_default();
    fs::remove_file(&seen).ok();
    assert_eq!(version, crate::LONG_VERSION);
    assert!(version.starts_with(crate::VERSION), "{version}");
}

/// A run whose agent reloads once, first asking to switch to `switch`
/// (`Some("")` for a new session, else the second session) and, when
/// `replace`, renaming a new file over its launcher.
#[cfg(unix)]
#[derive(Clone, Copy, Default)]
struct Reload<'a> {
    replace: bool,
    switch: Option<&'a str>,
    headless: bool,
    /// Whether the session it runs is saved.
    unsaved: bool,
    /// Whether another rig holds the second session.
    busy: bool,
}

/// How a run as `reload` says ends, with its launcher, its session, the
/// second saved session, and whether its session is still there.
#[cfg(unix)]
fn reloaded(test: &str, reload: Reload) -> Option<(Ended, PathBuf, SessionId, SessionId, bool)> {
    let home = builds(&format!("replaced-{test}"), "", "");
    let ran = locks::hold_run(&home).and_then(|run| {
        let session = |saved: bool| -> Result<SessionId, Box<dyn Error>> {
            let (id, session) = home.new_session()?;
            if saved {
                session.mark_saved()?;
            }
            Ok(id)
        };
        let (current, other) = (session(!reload.unsaved)?, session(true)?);
        let _busy = if reload.busy {
            home.session(&other).hold()?
        } else {
            None
        };
        let launcher = make_launcher(&home)?;
        let end = reload.switch.map_or(AgentEnd::Reload, |target| {
            AgentEnd::Switch((!target.is_empty()).then(|| other.clone()))
        });
        let replace = sh(if reload.replace {
            REPLACE_LAUNCHER
        } else {
            ":"
        });
        fs::remove_file(home.staged())?;
        fs::write(
            home.good(),
            fake_agent::script(&[&[replace, Step::End(end)], &[]]),
        )?;
        let here = Some(home.root());
        let (claimed, _) = claim(&home, Start::Resume(current.clone()), here)
            .or_else(|_| claim(&home, Start::New, here))?;
        let running = select_no_launcher(&home, &claimed.id, run.dir())?;
        let current = claimed.id.clone();
        let ended = run_agent(
            at(&home, &launcher)?,
            run.dir(),
            Invocation::default(),
            reload.headless,
            claimed,
            running,
        )?;
        let kept = home.session(&current).path().exists();
        Ok((ended, launcher, current, other, kept))
    });
    ran.ok()
}

/// A view's reload after the launcher's file was replaced ends this
/// launcher's runs for the new launcher: on the session the agent switched
/// to, when it can run, or its own. A plain reload, and a headless run's,
/// restart the agent as before.
#[cfg(unix)]
#[test]
fn a_reload_after_the_launcher_was_replaced_restarts_on_the_new_one() {
    let replace = Reload {
        replace: true,
        ..Reload::default()
    };
    let reexec = |launcher: &Path, session: Option<&SessionId>, carry: Carry| {
        let here = launcher.parent().and_then(Path::parent)?;
        let mut launch = at(&Home::at(here), launcher).ok()?;
        launch.here = AbsPath::new(here).ok();
        launch.args = (session.into_iter())
            .flat_map(|id| ["--resume".into(), OsString::from(id.as_str())])
            .collect();
        launch.carry = carry;
        Some(launch)
    };
    let reloaded_on = Carry {
        reason: Some(StartReason::Reloaded),
        ..Carry::default()
    };
    let resumed = |left| Carry {
        reason: Some(StartReason::Resumed),
        left: Some(left),
        notice: Some("Resumed the session.".to_owned()),
        ..Carry::default()
    };
    let other = Reload {
        switch: Some("other"),
        ..replace
    };
    assert!(
        reloaded("plain", Reload::default())
            .is_some_and(|(e, ..)| e.reexec.is_none() && e.code == ExitCode::SUCCESS),
        "a plain reload restarts the agent"
    );
    assert!(
        reloaded("own", replace).is_some_and(|(e, l, cur, ..)| e.reexec
            == reexec(&l, Some(&cur), reloaded_on.clone())
            && e.said.is_none())
    );
    assert!(
        reloaded("switch", other)
            .is_some_and(|(e, l, cur, oth, _)| e.reexec == reexec(&l, Some(&oth), resumed(cur)))
    );
    assert!(
        reloaded(
            "unsaved",
            Reload {
                unsaved: true,
                ..other
            }
        )
        .is_some_and(|(e, l, cur, oth, kept)| e.reexec
            == reexec(&l, Some(&oth), resumed(cur))
            && !kept)
    );
    assert!(
        reloaded(
            "busy",
            Reload {
                busy: true,
                ..other
            }
        )
        .is_some_and(|(e, l, cur, oth, _)| {
            let carry = Carry {
                notice: Some(format!(
                    "Could not switch sessions: session {oth} is open in another rig."
                )),
                ..reloaded_on.clone()
            };
            e.reexec == reexec(&l, Some(&cur), carry) && e.said.is_none()
        })
    );
    assert!(
        reloaded(
            "new",
            Reload {
                switch: Some(""),
                ..replace
            }
        )
        .is_some_and(|(e, l, cur, ..)| {
            e.reexec
                == reexec(
                    &l,
                    None,
                    Carry {
                        reason: Some(StartReason::New),
                        left: Some(cur),
                        ..Carry::default()
                    },
                )
        })
    );
    assert!(
        reloaded(
            "headless",
            Reload {
                headless: true,
                ..replace
            }
        )
        .is_some_and(|(e, _, _, _, kept)| e.reexec.is_none()
            && e.code == ExitCode::SUCCESS
            && kept)
    );
}

/// Runs the launcher `next`'s re-exec starts, past its build, as its
/// command carries it ([`Launch::from_parts`]): it resumes the session
/// its command line names, and its first start goes on with what the
/// launcher before it handed on.
#[cfg(unix)]
fn as_reexecuted(home: &Home, next: &Launch, run: &RunDir) -> Result<Ended, Box<dyn Error>> {
    let command = next.reexec();
    let mut launch = Launch::from_parts(
        Path::new(command.get_program()),
        false,
        command.get_envs(),
        command.get_current_dir(),
        command.get_args(),
    )?;
    let args: Vec<String> = (launch.args.iter())
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let (safe, args) = safe_flag(args);
    let start = start_of(home, AgentDescription::default().resume(&args).as_deref())?;
    let (claimed, notice) = claim(home, start, launch.here.as_deref())?;
    if launch.carry.reason.is_none() {
        launch.carry.notice = notice;
    }
    let running = if safe {
        select_safe(&launch, &claimed.id, run)?
    } else {
        select(&launch, &claimed.id, run, None)?
    };
    run_agent(launch, run, Invocation::default(), false, claimed, running)
}

/// A `/resume` after the launcher's file was replaced, of a session the
/// new launcher's agent refuses, such as one an older rig saved, goes back
/// to the session it left, told why, as it does without a new launcher.
#[cfg(unix)]
#[test]
fn a_refused_switch_on_the_new_launcher_goes_back_to_the_session_it_left() {
    let home = builds("replaced-switch-back", "", "");
    let run = need_ok!(locks::hold_run(&home));
    let (left, refused) = (
        need_ok!(home.saved_session()),
        need_ok!(home.saved_session()),
    );
    let launcher = need_ok!(make_launcher(&home));
    let log = || sh(LOG_START);
    let agent = fake_agent::script(&[
        &[
            log(),
            Step::Ready,
            sh(REPLACE_LAUNCHER),
            Step::End(AgentEnd::Switch(Some(refused.clone()))),
        ],
        &[log(), Step::Ready, Step::End(too_old())],
        &[log(), Step::Ready],
    ]);
    need_ok!(write_both_builds(&home, &agent));
    let (claimed, _) = need_ok!(claim(&home, Start::Resume(left.clone()), Some(home.root())));
    let launch = need_ok!(at(&home, &launcher));
    let running = need_ok!(select(&launch, &claimed.id, run.dir(), None));
    let ended = need_ok!(run_agent(
        launch,
        run.dir(),
        Invocation::default(),
        false,
        claimed,
        running,
    ));
    let next = need!(ended.reexec, "no re-exec");
    assert_eq!(
        next.carry.left.as_ref(),
        Some(&left),
        "the new launcher is told the session it left"
    );
    let code = need_ok!(as_reexecuted(&home, &next, run.dir())).code;
    assert_eq!(code, ExitCode::SUCCESS);
    assert_eq!(
        need_ok!(fs::read_to_string(home.root().join("started"))),
        format!(
            "{left} resumed \n{refused} resumed Resumed the session.\n\
             {left} resumed Could not switch sessions: too old.\n"
        )
    );
}

/// The warnings each start of a run of `home` got, one start per item,
/// from an agent that reloads once and then exits.
#[cfg(unix)]
fn warned(home: &Home) -> Result<Vec<Vec<String>>, Box<dyn Error>> {
    let log = || sh("printf '%s\\n---\\n' \"$RIG_WARNING\" >> \"$RIG_HOME/warned\"");
    let agent = fake_agent::script(&[
        &[log(), Step::Ready, Step::End(AgentEnd::Reload)],
        &[log(), Step::Ready],
    ]);
    write_both_builds(home, &agent)?;
    run_claimed(home, Start::New, Invocation::default(), false)?;
    let warned = fs::read_to_string(home.root().join("warned"))?;
    Ok(warned
        .split_terminator("---\n")
        .map(|start| rig_harness_protocol::warnings(start.trim_end()))
        .collect())
}

/// A home rig 0.46 left, with `plugins.toml` and `defaults.json` that
/// `settings.toml` has no `[plugins]` or `[model]` for, is warned of once
/// per run, a warning per file naming the file, the table its settings
/// move to and MIGRATING.md, even when the home's path holds a line break,
/// and its files are left as they are. A home whose settings cover them,
/// even with empty tables, and a fresh home, are not warned of.
#[cfg(unix)]
#[test]
fn a_0_46_home_is_warned_of_once_per_run_and_left_as_it_is() {
    let plugins = "[[plugin]]\ncrate = \"rig-basics\"\nplugin = \"rig_basics::prompt::DefaultPromptPlugin\"\n";
    let defaults = "{\n  \"model\": \"ollama/qwen3\",\n  \"effort\": null\n}";
    for name in ["legacy-old", "legacy-old\nline"] {
        let old = builds(name, "", "");
        need_ok!(fs::write(old.root().join("plugins.toml"), plugins));
        need_ok!(fs::write(old.root().join("defaults.json"), defaults));
        let starts = need_ok!(warned(&old));
        assert_eq!(starts.len(), 2, "{starts:?}");
        let warnings = starts.first().cloned().unwrap_or_default();
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        for (file, table) in [("plugins.toml", "[plugins]"), ("defaults.json", "[model]")] {
            let path = old.root().join(file).display().to_string();
            assert!(
                warnings.iter().any(|warning| {
                    warning.starts_with("rig no longer reads ")
                        && warning.contains(&path)
                        && warning.contains(table)
                        && warning.contains("MIGRATING.md")
                }),
                "no warning names {path}, {table} and MIGRATING.md: {warnings:?}"
            );
        }
        assert_eq!(starts.get(1), Some(&Vec::new()), "a reload warned again");
        assert_eq!(
            (
                fs::read_to_string(old.root().join("plugins.toml")).ok(),
                fs::read_to_string(old.root().join("defaults.json")).ok(),
            ),
            (Some(plugins.to_owned()), Some(defaults.to_owned()))
        );
    }

    for (name, settings) in [
        (
            "legacy-covered",
            Some("[plugins]\ndisable = []\n\n[model]\ndefault = \"ollama/qwen3\"\n"),
        ),
        ("legacy-empty", Some("[plugins]\n\n[model]\n")),
        ("legacy-fresh", None),
    ] {
        let home = builds(name, "", "");
        if let Some(settings) = settings {
            need_ok!(fs::write(home.root().join("plugins.toml"), plugins));
            need_ok!(fs::write(home.root().join("defaults.json"), defaults));
            need_ok!(fs::write(home.settings(), settings));
        }
        assert_eq!(
            need_ok!(warned(&home)),
            vec![Vec::<String>::new(), Vec::new()]
        );
    }
}

/// A run whose new build stops before it is ready still warns of a 0.46
/// home: the previous build it rolls back to gets the warning.
#[cfg(unix)]
#[test]
fn a_rolled_back_first_start_still_warns_of_a_0_46_home() {
    let good = fake_agent::commands(&[
        sh("printf %s \"$RIG_WARNING\" > \"$RIG_HOME/warned\""),
        Step::Ready,
    ]);
    let home = builds("legacy-rollback", "exit 1", &good);
    need_ok!(fs::write(home.root().join("plugins.toml"), "[[plugin]]\n"));
    need_ok!(run_claimed(&home, Start::New, Invocation::default(), false));
    assert_eq!(
        fs::read_to_string(home.root().join("ran")).unwrap_or_default(),
        "trial\ngood\n",
        "no rollback"
    );
    let warned = need_ok!(fs::read_to_string(home.root().join("warned")));
    assert!(warned.contains("plugins.toml"), "{warned}");
}

/// Two launchers on one home, their steps called in order: launcher A runs
/// the build whose description it read its command line and secrets
/// against, when B claims the shared staged build in between, and when B
/// makes another build the good one in between.
#[cfg(unix)]
#[test]
fn a_launcher_runs_the_build_it_read_its_command_line_against() {
    let home = builds("one-build", &describing("staged"), &describing("good"));
    let (a, b) = (SessionId::generate(), SessionId::generate());
    let [run_a, run_b] = ["a", "b"].map(|run| RunDir::at(home.runs().join(run)));
    let launch = need_ok!(no_launcher(&home));
    // B selects after A read the staged build.
    let a_staged = need_ok!(select(&launch, &a, &run_a, None));
    let _b = need_ok!(select(&launch, &b, &run_b, None));
    let read_staged = a_staged.current.description.clone();
    let ran_staged = need_ok!(build::described(&launch, &a_staged.current.executable));
    // B's trial, which describes itself otherwise, becomes the good build.
    drop(a_staged);
    let a_good = need_ok!(select(&launch, &a, &run_a, None));
    let newer = home.bin().join("newer");
    need_ok!(write_script(&newer, &describing("newer")));
    need_ok!(fs::rename(&newer, home.good()));
    let read_good = a_good.current.description.clone();
    let ran_good = need_ok!(build::described(&launch, &a_good.current.executable));
    let name = |report: &AgentDescription| {
        ["staged", "good", "newer"]
            .into_iter()
            .find(|name| report.command(name).is_some())
    };
    assert_eq!(
        [(read_staged, ran_staged), (read_good, ran_good)]
            .map(|(read, ran)| (name(&read), name(&ran))),
        [
            (Some("staged"), Some("staged")),
            (Some("good"), Some("good"))
        ]
    );
}

/// A reload whose new build stops during startup rolls back to the build
/// the session ran before it, though another session made a third build
/// the good one meanwhile.
#[cfg(unix)]
#[test]
fn a_rolled_back_reload_runs_the_sessions_own_previous_build() {
    let home = builds("own-rollback", "", "");
    need_ok!(fs::remove_file(home.staged()));
    let other = home.root().join("other");
    need_ok!(write_script(&other, "echo other >> \"$RIG_HOME/ran\""));
    let failing = home.root().join("failing");
    need_ok!(write_script(
        &failing,
        "echo failing >> \"$RIG_HOME/ran\"; exit 1"
    ));
    let swap = format!(
        "cp {other} \"$RIG_HOME/bin/other\" && mv \"$RIG_HOME/bin/other\" \"$RIG_HOME/bin/good\"
cp {failing} \"$RIG_HOME/bin/staged-$RIG_SESSION\"",
        other = other.display(),
        failing = failing.display(),
    );
    let own = || sh("echo own >> \"$RIG_HOME/ran\"");
    let agent = fake_agent::script(&[
        &[own(), Step::Ready, sh(&swap), Step::End(AgentEnd::Reload)],
        &[own()],
    ]);
    need_ok!(fs::write(home.good(), agent));
    need_ok!(run_claimed(&home, Start::New, Invocation::default(), false));
    assert_eq!(
        need_ok!(fs::read_to_string(home.root().join("ran"))),
        "own\nfailing\nown\n"
    );
}

/// A trial that starts up after another session made a newer build the
/// good one leaves that build good.
#[cfg(unix)]
#[test]
fn a_trial_ready_after_a_newer_good_build_leaves_it_good() {
    let home = builds("stale-trial", "", "");
    let newer = home.root().join("newer");
    need_ok!(write_script(&newer, "echo newer"));
    need_ok!(write_script(
        &home.staged(),
        &format!(
            "[ -n \"$RIG_DESCRIBE\" ] && exit 0
cp {newer} \"$RIG_HOME/bin/newer\" && mv \"$RIG_HOME/bin/newer\" \"$RIG_HOME/bin/good\"
{ready}",
            newer = newer.display(),
            ready = fake_agent::commands(&[Step::Ready]),
        ),
    ));
    need_ok!(run_claimed(&home, Start::New, print_hi(), true));
    assert_eq!(
        need_ok!(fs::read_to_string(home.good())),
        "#!/bin/sh\necho newer\n"
    );
}

/// Runs `home`'s staged build, a ready trial running `then`, as a one-shot
/// session while `good.tmp` is a directory, which makes a promote fail.
/// Returns how long the run took, and the agent's exit code if the run ended
/// without a launcher error.
#[cfg(unix)]
fn promote_blocked(home: &Home, then: &str) -> (Duration, Result<ExitCode, Box<dyn Error>>) {
    let started = std::time::Instant::now();
    let ended = (|| -> Result<ExitCode, Box<dyn Error>> {
        fs::create_dir_all(home.bin().join("good.tmp").join("x"))?;
        write_script(
            &home.staged(),
            &format!(
                "[ -n \"$RIG_DESCRIBE\" ] && exit 0
echo trial >/dev/null
{}{then}",
                fake_agent::commands(&[Step::Ready]),
            ),
        )?;
        Ok(run_claimed(home, Start::New, print_hi(), true)?.code)
    })();
    (started.elapsed(), ended)
}

/// A promote that fails while the ready trial runs is retried before the
/// agent exits, so the live child observes `good` become the trial once the
/// obstruction is gone and the run ends cleanly.
#[cfg(unix)]
#[test]
fn a_failed_promote_is_retried_while_the_agent_runs() {
    let home = builds("promote-retry", "", "exit 0");
    let (_, ended) = promote_blocked(
        &home,
        "sleep 1
rm -rf \"$RIG_HOME/bin/good.tmp\"
i=0
while [ $i -lt 50 ]; do
    grep -q 'echo trial' \"$RIG_HOME/bin/good\" && exit 0
    sleep 0.1
    i=$((i + 1))
done
exit 1",
    );
    let good = fs::read_to_string(home.good()).unwrap_or_default();
    assert_eq!(ended.as_ref().ok(), Some(&ExitCode::SUCCESS), "{ended:?}");
    assert!(good.contains("echo trial"), "{good}");
}

/// A promote that still fails once the agent exited ends the launcher
/// with that failure rather than waiting.
#[cfg(unix)]
#[test]
fn a_promote_failing_after_the_agent_exited_is_reported() {
    let home = builds("promote-fails", "", "exit 0");
    let (took, ended) = promote_blocked(&home, "");
    let good = fs::read_to_string(home.good()).unwrap_or_default();
    assert!(ended.is_err());
    assert!(took < Duration::from_secs(5), "{took:?}");
    assert!(!good.contains("echo trial"), "{good}");
}

/// A launcher whose ready trial ended while another launcher holds the
/// build lock ends on a signal heard as it waits to make the trial good.
#[cfg(unix)]
#[test]
fn a_signal_ends_the_wait_to_promote_a_ready_trial() {
    let home = builds("promote-wait", "", "exit 0");
    let run = need_ok!(locks::hold_run(&home));
    need_ok!(write_script(
        &home.staged(),
        &format!(
            "[ -n \"$RIG_DESCRIBE\" ] && exit 0
{}(sleep 1; kill -TERM {}) &",
            fake_agent::commands(&[Step::Ready]),
            std::process::id()
        ),
    ));
    let (claimed, _) = need_ok!(claim(&home, Start::New, None));
    let running = need_ok!(select_no_launcher(&home, &claimed.id, run.dir()));
    // Another launcher's build holds the lock for longer than the test.
    let other = need!(
        need_ok!(locks::try_build_lock(&home)),
        "the build lock is held"
    );
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(10));
        drop(other);
    });
    let started = std::time::Instant::now();
    need_ok!(run_agent(
        need_ok!(no_launcher(&home)),
        run.dir(),
        print_hi(),
        true,
        claimed,
        running,
    ));
    let waited = started.elapsed();
    assert_eq!(stop::heard(), Some(libc::SIGTERM), "the launcher heard it");
    assert!(waited < Duration::from_secs(5), "{waited:?}");
}

/// Two launchers that start after `rig build` staged a build for any
/// launcher, A then B, each staging as a start's build does (only a build
/// not already known) and selecting in one hold of the build lock: both
/// run the new build, B from its own copy once A claimed the shared one.
#[cfg(unix)]
#[test]
fn two_launchers_starting_after_rig_build_both_run_the_new_build() {
    let home = builds("both-new", "", &describing("old"));
    need_ok!(fs::remove_file(home.staged()));
    let artifact = build::artifact(&home);
    need_ok!(write_script(&artifact, &describing("new")));
    let launch = need_ok!(no_launcher(&home));
    need_ok!(build::stage(&launch, Staging::Always(&home.staged())));
    let mut ran = Vec::new();
    for name in ["a", "b"] {
        let session = SessionId::generate();
        let run = RunDir::at(home.runs().join(name));
        let _lock = need_ok!(locks::hold_build_lock(&home, BuildOutput::LogOnly));
        need_ok!(build::stage(
            &launch,
            Staging::OnlyNew(&home.staged_for(&session)),
        ));
        let running = need_ok!(select(&launch, &session, &run, None));
        ran.push((
            running.current.description.command("new").is_some(),
            running.current.is_trial(),
        ));
    }
    assert_eq!(ran, [(true, true), (true, true)]);
}

/// A reload after the launcher's file was replaced goes on, on the new
/// launcher, as the same reload would on this one: its agent is told it
/// reloaded, not that the session was resumed, is not warned again of a
/// 0.46 home the run warned of already, and gets the secrets typed at the
/// old launcher's prompt.
#[cfg(unix)]
#[test]
fn a_reload_on_the_new_launcher_starts_as_a_reload() {
    let home = builds("replaced-carry", "", "");
    let run = need_ok!(locks::hold_run(&home));
    need_ok!(fs::write(home.root().join("plugins.toml"), ""));
    let session = need_ok!(home.saved_session());
    let launcher = need_ok!(make_launcher(&home));
    let log = || {
        sh(
            "echo \"$RIG_START|$RIG_NOTICE|$(printf %s \"$RIG_WARNING\" | tr '\\n' ' ')|$RIG_SECRET_TYPED\" >> \"$RIG_HOME/started\"",
        )
    };
    let agent = fake_agent::script(&[
        &[
            log(),
            Step::Ready,
            sh(REPLACE_LAUNCHER),
            Step::End(AgentEnd::Reload),
        ],
        &[log(), Step::Ready],
    ]);
    need_ok!(write_both_builds(&home, &agent));
    let (claimed, notice) = need_ok!(claim(&home, Start::Resume(session), Some(home.root())));
    let mut launch = need_ok!(at(&home, &launcher));
    launch.carry.notice = notice;
    launch
        .secrets
        .insert("RIG_SECRET_TYPED".into(), "typed".into());
    let running = need_ok!(select(&launch, &claimed.id, run.dir(), None));
    let ended = need_ok!(run_agent(
        launch,
        run.dir(),
        Invocation::default(),
        false,
        claimed,
        running,
    ));
    let next = need!(ended.reexec, "no re-exec");
    need_ok!(as_reexecuted(&home, &next, run.dir()));
    let started = need_ok!(fs::read_to_string(home.root().join("started")));
    let lines: Vec<&str> = started.lines().collect();
    assert_eq!(lines.len(), 2, "{started:?}");
    assert!(
        lines.first().is_some_and(|first| {
            first.starts_with("resumed|Resumed the session.|[")
                && first.contains("rig no longer reads ")
                && first.ends_with("|typed")
        }),
        "{lines:?}"
    );
    assert_eq!(lines.get(1).copied(), Some("reloaded|||typed"), "{lines:?}");
}

/// Runs an agent that takes the steps `starts` (one list per start,
/// [`fake_agent::script`]) as the only build of `home` for `start`, as
/// `invocation` says, and returns how the run ended and what the agent
/// wrote to the home's `started` file.
#[cfg(unix)]
fn run_once(
    home: &Home,
    starts: &[&[Step]],
    start: Start,
    invocation: &Invocation,
    headless: bool,
) -> Result<(Ended, String), Box<dyn Error>> {
    fs::optional(fs::remove_file(home.staged()))?;
    fs::optional(fs::remove_file(home.root().join("fake-agent-starts")))?;
    fs::write(home.good(), fake_agent::script(starts))?;
    let ended = run_claimed(home, start, invocation.clone(), headless)?;
    let started = fs::optional(fs::read_to_string(home.root().join("started")))?;
    Ok((ended, started.unwrap_or_default()))
}

/// A one-shot run whose prompt is `/new` or `/resume` ends with the codes
/// `rig help-agents` promises: the agent's switch is not followed, and the
/// script is not told the reload code.
#[cfg(unix)]
#[test]
fn a_one_shot_switch_ends_with_a_code_scripts_are_promised() {
    let home = builds("one-shot-switch", "", "");
    let print = Invocation {
        print: Some("/new".to_owned()),
        ..Invocation::default()
    };
    let agent: &[&[Step]] = &[&[
        sh(LOG_SESSION),
        Step::Ready,
        Step::End(AgentEnd::Switch(None)),
    ]];
    let (ended, started) = need_ok!(run_once(&home, agent, Start::New, &print, true));
    assert_eq!(
        (ended.code, started.lines().count()),
        (ExitCode::SUCCESS, 1)
    );
}

/// An agent that exits with the reload code without asking to reload, as
/// `EX_TEMPFAIL` (75) from another failure, ends the run as a failure and is
/// not restarted.
#[cfg(unix)]
#[test]
fn an_exit_code_of_75_alone_is_a_failure_not_a_reload() {
    let home = builds("raw-75", "", "");
    let agent: &[&[Step]] = &[
        &[sh(LOG_SESSION), Step::Ready, Step::Exit(75)],
        &[sh(LOG_SESSION), Step::Ready],
    ];
    let (ended, started) = need_ok!(run_once(
        &home,
        agent,
        Start::New,
        &Invocation::default(),
        false
    ));
    assert_eq!(
        (ended.code, started.lines().count()),
        (ExitCode::FAILURE, 1)
    );
}

/// A reload's record is cleared before the next start: an agent that
/// reloaded, then exits with the reload code alone, ended.
#[cfg(unix)]
#[test]
fn an_earlier_start_s_record_is_not_read_for_the_next() {
    let home = builds("stale-end", "", "");
    let agent: &[&[Step]] = &[
        &[sh(LOG_SESSION), Step::Ready, Step::End(AgentEnd::Reload)],
        &[sh(LOG_SESSION), Step::Ready, Step::Exit(75)],
        &[sh(LOG_SESSION), Step::Ready],
    ];
    let (ended, started) = need_ok!(run_once(
        &home,
        agent,
        Start::New,
        &Invocation::default(),
        false
    ));
    assert_eq!(
        (ended.code, started.lines().count()),
        (ExitCode::FAILURE, 2)
    );
}

/// An agent killed after it asked to switch sessions, before it exited,
/// switches nothing: neither then nor on the session's next reload.
#[cfg(unix)]
#[test]
fn an_agent_killed_after_asking_to_switch_switches_nothing() {
    let home = builds("killed-switch", "", "");
    let (current, other) = (
        need_ok!(home.saved_session()),
        need_ok!(home.saved_session()),
    );
    let killed: &[&[Step]] = &[&[
        sh(LOG_SESSION),
        Step::Ready,
        Step::Record(AgentEnd::Switch(Some(other))),
        sh("kill -9 $$"),
    ]];
    let resume = || Start::Resume(current.clone());
    let none = Invocation::default();
    let (ended, _) = need_ok!(run_once(&home, killed, resume(), &none, false));
    let reloads: &[&[Step]] = &[
        &[sh(LOG_SESSION), Step::Ready, Step::End(AgentEnd::Reload)],
        &[sh(LOG_SESSION), Step::Ready],
    ];
    let (_, started) = need_ok!(run_once(&home, reloads, resume(), &none, false));
    assert_eq!(ended.code, ExitCode::FAILURE);
    assert_eq!(started, format!("{current}\n").repeat(3));
}

/// An error in the launcher's loop after a front took the terminal's
/// screen, such as one at the start after a `/new`, puts the terminal back
/// before the error is said. The test runs itself again as the launcher,
/// to read what it wrote to its stderr.
#[cfg(unix)]
#[test]
fn an_error_after_a_front_took_the_screen_puts_the_terminal_back() {
    const PROBE: &str = "RIG_SCREEN_ERROR_PROBE";
    if std::env::var_os(PROBE).is_some() {
        let taken = sh("mkdir -p \"$RIG_RUN/screen/kept\"");
        let starts: &[&[Step]] = &[
            &[Step::Ready, taken, Step::End(AgentEnd::Switch(None))],
            &[Step::Ready],
        ];
        let home = builds("screen-error", "", "");
        if let Err(failure) = run_once(&home, starts, Start::New, &Invocation::default(), false) {
            eprintln!("error: {failure}");
        }
        return;
    }
    let name = "run::tests::an_error_after_a_front_took_the_screen_puts_the_terminal_back";
    let output = need_ok!(std::env::current_exe().and_then(|test| {
        Command::new(test)
            .args(["--exact", name, "--test-threads", "1", "--nocapture"])
            .env(PROBE, "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .output()
    }));
    let said = String::from_utf8_lossy(&output.stderr);
    let restored = said.find("\x1b[?1049l");
    let error = said.find("error: ");
    assert!(
        matches!((restored, error), (Some(restored), Some(error)) if restored < error),
        "{said:?}"
    );
}

/// The step after each end an agent can leave, as a table: the decision
/// the fake-agent runs above make, without running an agent.
#[test]
fn each_end_decides_the_next_step() {
    use super::Step as Next;
    use rig_harness_protocol::end::FailCode;

    let id = SessionId::generate();
    let view = Runs {
        mode: Mode::View,
        reason: StartReason::New,
        kept_screen: false,
        back: None,
        trial: false,
        previous: false,
    };
    let prompt = Runs {
        mode: Mode::Prompt,
        ..view.clone()
    };
    let command = Runs {
        mode: Mode::Command,
        ..view.clone()
    };
    let kept = Runs {
        kept_screen: true,
        ..view.clone()
    };
    let trial = Runs {
        trial: true,
        previous: true,
        ..view.clone()
    };
    let quit = Left {
        end: AgentEnd::Quit,
        ready: true,
        screen: false,
        heard: false,
        replaced: false,
        saved: true,
    };
    let ended = |end: AgentEnd| Left {
        end,
        ..quit.clone()
    };
    let reload = ended(AgentEnd::Reload);
    let new = ended(AgentEnd::Switch(None));
    let resume = ended(AgentEnd::Switch(Some(id.clone())));
    let refused = ended(AgentEnd::Refused("too old.".to_owned()));
    let failed = ended(AgentEnd::Failed(FailCode::or_failure(3)));
    let end = |said, restore| (Next::End(said), restore);
    let nothing = || end(Said::Nothing, false);
    let stopped = |hidden| end(Said::Stopped { hidden }, hidden);
    let restart = |to, reexec| (Next::Restart { to, reexec }, false);
    let replaced = |l: &Left| Left {
        replaced: true,
        ..l.clone()
    };
    let screen = |l: &Left| Left {
        screen: true,
        ..l.clone()
    };
    let heard = |l: &Left| Left {
        heard: true,
        ..l.clone()
    };
    let unready = |l: &Left| Left {
        ready: false,
        ..l.clone()
    };
    let unsaved = |l: &Left| Left {
        saved: false,
        ..l.clone()
    };
    let back = |r: &Runs| Runs {
        back: Some(id.clone()),
        ..r.clone()
    };
    let check = |row: &str, runs: &Runs, left: &Left, (step, restore): (Next, bool)| {
        assert_eq!(next(runs, left), step, "{row}");
        if let Next::End(said)
        | Next::GoBack {
            otherwise: said, ..
        } = step
        {
            assert_eq!(said.restore(left.screen), restore, "{row}");
        }
    };
    let go_back = (
        Next::GoBack {
            to: id.clone(),
            why: "too old.".to_owned(),
            otherwise: Said::Stopped { hidden: false },
        },
        false,
    );
    let res_to = || Some(Start::Resume(id.clone()));
    let unready_fail = unready(&failed);
    check("quit", &view, &quit, end(Said::Resume, false));
    check("quit unsaved", &view, &unsaved(&quit), nothing());
    check("quit never ready", &view, &unready(&quit), nothing());
    check("quit headless", &prompt, &quit, nothing());
    check(
        "quit screen",
        &view,
        &screen(&quit),
        end(Said::Resume, true),
    );
    check(
        "quit screen unsaved",
        &view,
        &unsaved(&screen(&quit)),
        nothing(),
    );
    check("failed", &view, &failed, stopped(false));
    check(
        "failed after a view kept the screen",
        &kept,
        &screen(&failed),
        stopped(true),
    );
    check("failed headless", &prompt, &failed, nothing());
    check("reload", &view, &reload, restart(None, false));
    check("new", &view, &new, restart(Some(Start::New), false));
    check("resume", &view, &resume, restart(res_to(), false));
    check(
        "reload replaced",
        &view,
        &replaced(&reload),
        restart(None, true),
    );
    check(
        "resume replaced",
        &view,
        &replaced(&resume),
        restart(res_to(), true),
    );
    check("reload heard", &view, &heard(&reload), stopped(false));
    check(
        "reload headless replaced",
        &prompt,
        &replaced(&reload),
        restart(None, false),
    );
    check("new headless", &prompt, &new, nothing());
    check("reload of a command", &command, &reload, nothing());
    check("refused after a switch", &back(&view), &refused, go_back);
    check(
        "refused after a switch, heard",
        &back(&view),
        &heard(&refused),
        stopped(false),
    );
    check(
        "refused after a switch, headless",
        &back(&prompt),
        &refused,
        nothing(),
    );
    check("refused", &view, &refused, stopped(false));
    check(
        "a kept view hides the refusal even without a screen claim",
        &kept,
        &refused,
        end(Said::Stopped { hidden: true }, false),
    );
    check(
        "trial stopped",
        &trial,
        &unready_fail,
        (Next::RollBack, false),
    );
    check(
        "trial stopped headless",
        &Runs {
            mode: Mode::Prompt,
            ..trial.clone()
        },
        &unready_fail,
        end(Said::RolledBack, false),
    );
    check(
        "trial stopped after a headless reload",
        &Runs {
            mode: Mode::Prompt,
            reason: StartReason::Reloaded,
            ..trial.clone()
        },
        &unready_fail,
        (Next::RollBack, false),
    );
    check(
        "trial stopped, no previous",
        &Runs {
            previous: false,
            ..trial.clone()
        },
        &screen(&unready_fail),
        end(Said::NoPrevious, true),
    );
    check(
        "trial stopped, heard",
        &Runs {
            mode: Mode::Command,
            ..trial.clone()
        },
        &heard(&unready_fail),
        nothing(),
    );
    check(
        "trial reloaded unready",
        &trial,
        &unready(&reload),
        restart(None, false),
    );
    check(
        "trial refused after a switch",
        &back(&trial),
        &unready(&refused),
        (Next::RollBack, false),
    );
    assert!(trial.rejected(&unready_fail));
    assert!(!trial.rejected(&failed), "a ready trial is kept");
    assert!(!trial.rejected(&heard(&unready_fail)), "heard");
    assert!(!view.rejected(&unready_fail), "a proven build");
}

/// A screen a view took stays taken across a restart whose agent never
/// takes it, and is handed over once.
#[test]
fn a_screen_taken_before_a_restart_stays_taken_until_handed_over() {
    let mut screen = Screen {
        taken: false,
        sane: None,
    };
    assert!(!screen.took(false));
    assert!(screen.took(true));
    assert!(screen.took(false));
    assert!(screen.hand_over());
    assert!(!screen.hand_over());
    assert!(!screen.took(false));
}

/// A signal that ends the launcher while it asks for a secret, here after
/// a reload whose front took the screen, puts the terminal back before the
/// launcher ends by that signal; a closed terminal (SIGHUP, and every write
/// failing) still ends it by the signal. The test runs itself again as the
/// launcher, to signal it at the prompt and read its stderr.
#[cfg(unix)]
#[test]
fn a_signal_at_a_secret_prompt_puts_the_terminal_back_and_ends_the_launcher() {
    const PROBE: &str = "RIG_SECRET_SIGNAL_PROBE";
    if std::env::var_os(PROBE).is_some() {
        let home = builds("secret-signal", "", "");
        let ended = (|| -> Result<Ended, Box<dyn Error>> {
            fs::remove_file(home.staged())?;
            let asks = home.bin().join("asks");
            write_script(
                &asks,
                "[ -n \"$RIG_DESCRIBE\" ] || exit 0
printf 'rig-describe 1\\nsecret\\tcrypt\\tPassphrase\\n' > \"$RIG_DESCRIBE\"",
            )?;
            let stage = format!("mv '{}' '{}'", asks.display(), home.staged().display());
            let starts: &[&[Step]] = &[&[
                Step::Ready,
                Step::Screen,
                sh(&stage),
                Step::End(AgentEnd::Reload),
            ]];
            fs::write(home.good(), fake_agent::script(starts))?;
            let run = locks::hold_run(&home)?;
            let mut launch = no_launcher(&home)?;
            launch.terminal = true;
            run_agent_with(
                &home,
                launch,
                run.dir(),
                Start::New,
                None,
                Invocation::default(),
                false,
            )
        })();
        drop(home);
        match ended {
            Ok(mut ended) => ended.screen.close(ended.said),
            Err(failure) => {
                eprintln!("error: {failure}");
                return;
            }
        };
        stop::end_as_heard();
        return;
    }
    let (said, signal) = need_ok!(signalled_at_prompt(PROBE, libc::SIGTERM, Stderr::Read));
    assert!(
        said.split_once(SECRET_PROMPT)
            .is_some_and(|(_, after)| after.contains("\x1b[?1049l"))
            && signal == Some(libc::SIGTERM),
        "{said:?} {signal:?}"
    );
    assert_eq!(
        need_ok!(signalled_at_prompt(PROBE, libc::SIGHUP, Stderr::Closed)).1,
        Some(libc::SIGHUP)
    );
    assert_eq!(
        need_ok!(signalled_at_prompt(PROBE, libc::SIGTERM, Stderr::Full)).1,
        Some(libc::SIGTERM)
    );
}

#[cfg(unix)]
const SECRET_PROMPT: &str = "Passphrase (crypt): ";

#[cfg(unix)]
#[derive(Clone, Copy, PartialEq)]
enum Stderr {
    Read,
    Closed,
    Full,
}

#[cfg(unix)]
fn signalled_at_prompt(
    probe: &str,
    signal: libc::c_int,
    stderr: Stderr,
) -> std::io::Result<(String, Option<i32>)> {
    use std::io::BufRead;
    use std::os::unix::process::ExitStatusExt;

    let name =
        "run::tests::a_signal_at_a_secret_prompt_puts_the_terminal_back_and_ends_the_launcher";
    let (output, written) = std::io::pipe()?;
    let filler = (stderr == Stderr::Full)
        .then(|| written.try_clone())
        .transpose()?;
    let launcher = Command::new(std::env::current_exe()?)
        .args(["--exact", name, "--test-threads", "1", "--nocapture"])
        .env(probe, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(written)
        .spawn()?;
    let pid = libc::pid_t::try_from(launcher.id()).unwrap_or_default();
    let launcher = std::sync::Arc::new(std::sync::Mutex::new(launcher));
    let watched = std::sync::Arc::clone(&launcher);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(60));
        if let Ok(mut launcher) = watched.lock() {
            launcher.kill().ok();
        }
    });
    let mut said = Vec::new();
    let mut output = std::io::BufReader::new(output);
    while !String::from_utf8_lossy(&said).contains(SECRET_PROMPT) {
        if output.read_until(b' ', &mut said)? == 0 {
            break;
        }
    }
    let kept = (stderr != Stderr::Closed).then_some(output);
    if let Some(mut filler) = filler {
        std::thread::spawn(move || while filler.write_all(&[0; 4096]).is_ok() {});
    }
    std::thread::sleep(Duration::from_millis(300));
    // SAFETY: `kill` takes plain integers; the launcher is not reaped yet.
    unsafe { libc::kill(pid, signal) };
    let kept = match kept {
        Some(mut output) if stderr == Stderr::Read => {
            output.read_to_end(&mut said)?;
            None
        }
        kept => kept,
    };
    let status = loop {
        let exited = launcher
            .lock()
            .map_err(|_| std::io::Error::other("the watchdog panicked"))?
            .try_wait()?;
        if let Some(status) = exited {
            break status;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    drop(kept);
    Ok((String::from_utf8_lossy(&said).into_owned(), status.signal()))
}

/// Only a first word `--safe` starts in safe mode: a prompt, an option's
/// value or a word after `--` that reads `--safe` stays the agent's.
#[test]
fn only_a_first_word_safe_starts_safe_mode() {
    let words = |line: &str| line.split(' ').map(str::to_owned).collect::<Vec<_>>();
    assert_eq!(safe_flag(words("--safe -r work")), (true, words("-r work")));
    for line in ["-p -- --safe", "-r --safe", "-p --safe", "build --safe"] {
        assert_eq!(safe_flag(words(line)), (false, words(line)), "{line}");
    }
}

#[cfg(unix)]
fn safe_reload(
    name: &str,
    ready: bool,
    replace: bool,
) -> Result<(String, String, String, bool), Box<dyn Error>> {
    let home = builds(name, "", "");
    let run = locks::hold_run(&home)?;
    let session = home.saved_session()?;
    let launcher = make_launcher(&home)?;
    let own = home.root().join("own");
    let started = if ready {
        fake_agent::commands(&[Step::Ready])
    } else {
        "exit 1".to_owned()
    };
    write_script(
        &own,
        &format!("[ -n \"$RIG_DESCRIBE\" ] && exit 0\necho own >> \"$RIG_HOME/ran\"\n{started}"),
    )?;
    let reload = format!("cp {} \"$RIG_HOME/bin/staged-$RIG_SESSION\"", own.display());
    let notice = "printf '%s' \"$RIG_NOTICE\" > \"$RIG_HOME/notice\"";
    let safe = fake_agent::script(&[
        &[
            sh("echo safe >> \"$RIG_HOME/ran\""),
            sh(notice),
            Step::Ready,
            sh(&reload),
            sh(if replace { REPLACE_LAUNCHER } else { ":" }),
            Step::End(AgentEnd::Reload),
        ],
        &[sh("echo safe >> \"$RIG_HOME/ran\"")],
    ]);
    fs::write(build::safe(&home), safe)?;
    fs::set_permissions(
        build::safe(&home),
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )?;
    let mut launch = at(&home, &launcher)?;
    let (claimed, _) = claim(&home, Start::Resume(session), Some(home.root()))?;
    let running = select_safe(&launch, &claimed.id, run.dir())?;
    launch.carry.notice = running.current.is_safe().then(|| SAFE_NOTICE.to_owned());
    let ended = run_agent(
        launch,
        run.dir(),
        Invocation::default(),
        false,
        claimed,
        running,
    )?;
    if let Some(next) = ended.reexec {
        let first = next
            .reexec()
            .get_args()
            .next()
            .map(std::ffi::OsStr::to_owned);
        if first.as_deref() != Some(std::ffi::OsStr::new("--safe")) {
            return Err(format!("the re-exec leaves safe mode: {first:?}").into());
        }
        as_reexecuted(&home, &next, run.dir())?;
    }
    Ok((
        read_home(&home, "ran"),
        read_home(&home, "notice"),
        fs::read_to_string(home.good())?,
        home.staged().exists(),
    ))
}

#[cfg(unix)]
#[test]
fn safe_mode_runs_the_safe_build_and_a_reload_leaves_it() {
    let (ran, notice, good, staged) = need_ok!(safe_reload("safe-reload", true, false));
    assert_eq!(ran, "safe\nown\n");
    assert!(
        notice.contains("Safe mode") && notice.contains("/reload"),
        "{notice:?}"
    );
    assert!(
        good.contains("echo own"),
        "the reloaded build is not the good one: {good}"
    );
    assert!(staged, "safe mode took the shared staged build");
}

#[cfg(unix)]
#[test]
fn a_reload_from_safe_mode_that_fails_rolls_back_to_the_safe_build() {
    for replace in [false, true] {
        let (ran, _, good, _) = need_ok!(safe_reload(
            &format!("safe-rollback-{replace}"),
            false,
            replace,
        ));
        assert_eq!(ran, "safe\nown\nsafe\n", "replace {replace}");
        assert!(good.contains("echo good"), "replace {replace}: {good}");
    }
}

#[cfg(unix)]
#[test]
fn a_reload_re_executed_from_safe_mode_builds_the_users_plugins_again() {
    let home = builds("safe-reexec-build", "", "");
    let run = need_ok!(locks::hold_run(&home));
    need_ok!(fs::write(
        home.settings(),
        "[[plugins.extra]]\ncrate = \"bad\"\npath = \"plugins/bad\"\nplugin = \"bad::BadPlugin\"\n",
    ));
    need_ok!(fs::create_dir_all(home.root().join("plugins/bad")));
    need_ok!(fs::write(
        home.root().join("plugins/bad/Cargo.toml"),
        "[package\n"
    ));
    need_ok!(write_script(&build::safe(&home), &describing("safe")));
    let launch = need_ok!(no_launcher(&home));
    let session = SessionId::generate();
    let start = |reloaded: bool| -> Result<_, Box<dyn Error>> {
        fs::optional(fs::remove_file(home.build_log()))?;
        let (failure, running) =
            start_safe(&launch, &session, run.dir(), reloaded, BuildOutput::LogOnly)?;
        let log = fs::optional(fs::read_to_string(home.build_log()))?.unwrap_or_default();
        Ok((
            failure.map(|failure| failure.reason),
            running.current.is_safe(),
            log.contains("is not TOML"),
        ))
    };
    assert_eq!(need_ok!(start(false)), (None, true, false));
    let reloaded = need_ok!(start(true));
    assert!(
        matches!(&reloaded, (Some(why), true, true) if why.contains("is not TOML")),
        "{reloaded:?}"
    );
}

/// After a safe session, the resume hint starts in safe mode too.
#[cfg(unix)]
#[test]
fn a_safe_sessions_resume_hint_keeps_safe_mode() {
    let home = TempHome::new("rig-safe", "resume");
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    need_ok!(fs::write(session.path().join("name"), "work"));
    assert_eq!(
        resume_command(&home, &id, false, true),
        Some("rig --safe --resume 'work'".to_owned())
    );
}

/// Builds a `Launch` with a preinstalled good agent script and a stub
/// `RIG_SOURCE` whose cargo build fails immediately, so `run()` falls back
/// to the preinstalled build without compiling a real agent.
#[cfg(unix)]
fn launch_with_stub_build(
    home: &Home,
    here: Option<&Path>,
    agent: &str,
) -> Result<Launch, Box<dyn Error>> {
    write_script(&home.good(), agent)?;
    let source = home.root().join("stub-src");
    fs::create_dir_all(source.join("crates/rig-harness"))?;
    fs::write(source.join("crates/rig-harness/Cargo.toml"), "[package\n")?;
    let envs = [
        (rig_harness_protocol::env::HOME, home.root().as_os_str()),
        (rig_harness_protocol::env::SOURCE, source.as_os_str()),
    ]
    .map(|(k, v)| (std::ffi::OsStr::new(k), Some(v)));
    Ok(Launch::from_parts(
        Path::new(NO_LAUNCHER),
        false,
        envs,
        here,
        [],
    )?)
}

/// Resuming a saved session whose old directory is gone with an invalid CLI
/// option refuses the run without mutating the saved session's recorded cwd.
#[cfg(unix)]
#[test]
fn a_refused_cli_resume_leaves_the_saved_sessions_cwd_untouched() {
    let home = TempHome::new("rig-refused", "cwd");
    let (gone, here) = (home.root().join("gone"), home.root().join("here"));
    let agent = format!("{}\nexit 0", describe_stub(""));
    need_ok!(fs::create_dir_all(&here));
    let (id, session) = need_ok!(saved_in(&home, &gone));
    let launch = need_ok!(launch_with_stub_build(&home, Some(&here), &agent));
    let mut args = resume_args(&id);
    args.push("--no-such-option".to_owned());
    let code = need_ok!(run(launch, &args, false));
    assert_eq!(code, ExitCode::from(REFUSED_EXIT_CODE));
    assert_eq!(need_ok!(session.saved_directory()), Some(gone));
}

/// A stale or absent advisory report never refuses an option value shaped
/// like `--resume=nonexistent` before the selected build parses argv.
#[cfg(unix)]
#[test]
fn an_advisory_resume_scan_never_refuses_a_valid_option_value() {
    let home = TempHome::new("rig-advisory", "resume");
    let here = home.root().join("here");
    let agent = format!(
        "{}\nexit 0",
        describe_stub("flag\\tnote\\tTEXT\\tAdd a note\\n")
    );
    need_ok!(fs::create_dir_all(&here));
    let launch = need_ok!(launch_with_stub_build(&home, Some(&here), &agent));
    let args = vec!["--note".to_owned(), "--resume=nonexistent".to_owned()];
    assert_eq!(need_ok!(run(launch, &args, false)), ExitCode::SUCCESS);
}

/// Resuming a session whose directory vanished or was deleted fails without
/// recreating the vanished directory.
#[cfg(unix)]
#[test]
fn a_resume_of_a_vanished_session_does_not_recreate_its_directory() {
    let home = TempHome::new("rig-vanished", "resume");
    let here = home.root().join("here");
    need_ok!(fs::create_dir_all(&here));
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    need_ok!(fs::remove_dir_all(session.path()));
    assert!(claim(&home, Start::Resume(id.clone()), Some(&here)).is_err());
    assert!(!home.session(&id).path().exists());
}

/// Resuming a saved session that is already locked in another rig fails
/// immediately without creating any new provisional session directory.
#[cfg(unix)]
#[test]
fn a_resume_of_a_locked_session_fails_without_creating_a_new_directory() {
    let home = TempHome::new("rig-locked", "resume");
    let here = home.root().join("here");
    let agent = format!("{}\nexit 0", describe_stub(""));
    need_ok!(fs::create_dir_all(&here));
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    let _lock = need_ok!(session.hold_existing());
    let launch = need_ok!(launch_with_stub_build(&home, Some(&here), &agent));
    assert!(
        run(
            launch,
            &["--resume".to_owned(), id.as_str().to_owned()],
            false
        )
        .is_err(),
        "resuming a locked session must fail"
    );
    assert_eq!(
        need_ok!(session_names(&home)),
        vec![id.as_str().to_owned()],
        "locked --resume must not leak any new session directory"
    );
}

/// A syntactically valid resume whose saved directory is gone leaves that
/// saved directory untouched when the agent refuses the run (even after
/// signalling ready) or fails to spawn, and updates it once the agent
/// actually succeeds.
#[cfg(unix)]
#[test]
fn a_resume_refused_by_agent_or_failed_to_spawn_leaves_cwd_untouched() {
    let home = TempHome::new("rig-agent-refused", "cwd");
    let (gone, here) = (home.root().join("gone"), home.root().join("here"));
    let refusing_agent = format!(
        "{}\n: > \"$RIG_RUN/ready\"\nprintf 'refused\\nno piped input\\n' > \"$RIG_RUN/end\"\nexit {REFUSED_EXIT_CODE}",
        describe_stub("")
    );
    need_ok!(fs::create_dir_all(&here));
    let (id, session) = need_ok!(saved_in(&home, &gone));
    let args = resume_args(&id);

    // 1. Syntactically valid resume refused by the agent (even after ready).
    let launch = need_ok!(launch_with_stub_build(&home, Some(&here), &refusing_agent));
    assert_eq!(
        need_ok!(run(launch, &args, false)),
        ExitCode::from(REFUSED_EXIT_CODE)
    );
    assert_eq!(need_ok!(session.saved_directory()), Some(gone.clone()));

    // 2. Syntactically valid resume whose agent fails to spawn.
    {
        let run_lock = need_ok!(locks::hold_run(&home));
        let (claimed, _) = need_ok!(claim(&home, Start::Resume(id.clone()), Some(&here)));
        let missing = Running {
            current: BuildRef {
                executable: home.root().join("missing-agent-binary"),
                description: AgentDescription::default(),
                role: Role::Proven,
            },
            previous: None,
        };
        assert!(
            run_agent(
                need_ok!(no_launcher(&home)),
                run_lock.dir(),
                Invocation::default(),
                true,
                claimed,
                missing,
            )
            .is_err()
        );
    }
    assert_eq!(need_ok!(session.saved_directory()), Some(gone));

    // 3. Successful resume updates the saved directory to `here`.
    let ok_agent = format!("{}\nexit 0", describe_stub(""));
    let launch = need_ok!(launch_with_stub_build(&home, Some(&here), &ok_agent));
    assert_eq!(need_ok!(run(launch, &args, false)), ExitCode::SUCCESS);
    assert_eq!(need_ok!(session.saved_directory()), Some(here));
}

/// A new session says where it runs as soon as it is claimed, so whatever
/// lists or reads it while it runs finds its directory.
#[test]
fn a_new_session_says_where_it_runs_at_once() {
    let home = TempHome::new("rig-new", "cwd");
    let here = home.root().join("here");
    need_ok!(fs::create_dir_all(&here));
    let (claimed, _) = need_ok!(claim(&home, Start::New, Some(&here)));
    let saved = need_ok!(home.session(&claimed.id).saved_directory());
    assert_eq!(
        (saved, claimed.directory.clone(), claimed.pending_directory),
        (Some(here.clone()), Some(here), false)
    );
}

/// A resumed session whose saved directory is gone, removed by its agent
/// before it quit, as a plugin's command that keeps no session does, is not
/// made again by the working directory the launcher writes after the run.
/// A session another program made at that path meanwhile is neither
/// written nor removed when the launcher leaves.
#[cfg(unix)]
#[test]
fn a_resumed_session_its_agent_removed_is_not_recreated() {
    let home = TempHome::new("rig-removed", "resume");
    let (gone, here) = (home.root().join("gone"), home.root().join("here"));
    let agent = format!(
        "{}\nrm -rf \"$RIG_HOME/sessions/$RIG_SESSION\"\nexit 0",
        describe_stub("")
    );
    need_ok!(fs::create_dir_all(&here));
    let (id, session) = need_ok!(saved_in(&home, &gone));
    let (mut claimed, _) = need_ok!(claim(&home, Start::Resume(id), Some(&here)));
    let pending = (claimed.pending_directory, claimed.directory.clone());
    need_ok!(fs::remove_dir_all(session.path()));
    need_ok!(claimed.commit_working_directory());
    assert!(!session.path().exists());
    let other = need!(need_ok!(session.hold()), "held elsewhere");
    claimed.pending_directory = pending.0;
    need_ok!(claimed.commit_working_directory());
    let unwritten = need_ok!(session.saved_directory()).is_none();
    let held = need_ok!(locks::hold_run(&home));
    claimed.leave(held.dir(), &AgentEnd::Quit);
    drop(held);
    assert!(unwritten && session.launcher_lock().exists() && session.runs_elsewhere());
    drop(other);
    need_ok!(fs::remove_dir_all(session.path()));

    let (id, session) = need_ok!(saved_in(&home, &gone));
    let launch = need_ok!(launch_with_stub_build(&home, Some(&here), &agent));
    let code = need_ok!(run(launch, &resume_args(&id), false));
    assert_eq!(pending, (true, Some(here)));
    assert_eq!(code, ExitCode::SUCCESS);
    assert!(!session.path().exists());
}

/// A word the last report reads as `--resume` of a session another rig has
/// open, because that report does not know the option before it takes a
/// value, is not refused before the build that starts reads the command
/// line: the run starts a new session. A resume that build confirms is
/// still refused, and neither leaves a session directory behind. The
/// refused resume takes no build either: one staged for any launcher
/// stays staged.
#[cfg(unix)]
#[test]
fn a_resume_only_the_last_report_reads_is_not_refused_for_a_locked_session() {
    let home = TempHome::new("rig-misread", "resume");
    let here = home.root().join("here");
    let agent = format!(
        "{}\nexit 0",
        describe_stub("flag\\tnote\\tTEXT\\tAdd a note\\n")
    );
    need_ok!(fs::create_dir_all(&here));
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    let _lock = need!(need_ok!(session.hold_existing()), "held elsewhere");
    let launch = need_ok!(launch_with_stub_build(&home, Some(&here), &agent));
    let value = format!("--resume={id}");
    assert_eq!(
        AgentDescription::default().resume(&["--note", &value]),
        Some(id.to_string()),
        "the last report must read the word as a resume"
    );
    let noted = need_ok!(run(launch, &["--note".to_owned(), value], false));
    assert_eq!(noted, ExitCode::SUCCESS);
    let after_note = need_ok!(session_names(&home));
    let launch = need_ok!(launch_with_stub_build(&home, Some(&here), &agent));
    let staged_body = format!("{agent}\n# staged");
    need_ok!(write_script(&home.staged(), &staged_body));
    let staged = format!("#!/bin/sh\n{staged_body}\n");
    assert!(
        run(launch, &resume_args(&id), false).is_err(),
        "a confirmed resume of a locked session must fail"
    );
    assert_eq!(
        need_ok!(fs::optional(fs::read_to_string(home.staged()))),
        Some(staged),
        "the refused resume must leave the staged build"
    );
    assert_eq!(
        (after_note, need_ok!(session_names(&home))),
        (vec![id.to_string()], vec![id.to_string()])
    );
}

/// A resume of a session another rig has open, refused once the build
/// this start made, newer than the one staged for any launcher, confirms
/// it, leaves that staged build as it was and makes no session. A start
/// the new build reads as a new session then stages and runs the new
/// build. Run with a cargo that builds a script first on `PATH`, in a run
/// of its own.
#[cfg(unix)]
#[test]
fn a_refused_resume_after_a_newer_build_leaves_the_staged_build() {
    const PROBE: &str = "RIG_NEWER_BUILD_PROBE";
    let Some(root) = std::env::var_os(PROBE).map(PathBuf::from) else {
        let root = TempDir::new("rig-newer", "build");
        let path = format!(
            "{}:{}",
            root.join("bin").display(),
            std::env::var("PATH").unwrap_or_default()
        );
        assert_probe_passes(
            "run::tests::a_refused_resume_after_a_newer_build_leaves_the_staged_build",
            &[
                (PROBE, root.path().as_os_str()),
                ("PATH", std::ffi::OsStr::new(&path)),
            ],
        );
        return;
    };
    let home = Home::at(root.join("home"));
    let here = root.join("here");
    let old = format!("{}\nexit 0", describe_stub(""));
    let new = format!(
        "{}\n: > \"$RIG_RUN/ready\"\necho new >> \"$RIG_HOME/ran\"\nexit 0",
        describe_stub("flag\\tnote\\tTEXT\\tAdd a note\\n")
    );
    need_ok!(fs::create_dir_all(&here));
    let artifact = build::artifact(&home);
    let target = need!(artifact.parent(), "no target directory");
    let built = root.join("built");
    let cargo_calls = root.join("cargo-calls");
    need_ok!(write_script(&built, &new));
    need_ok!(write_script(
        &root.join("bin/cargo"),
        &format!(
            "[ \"$1\" = build ] || exit 0\necho build >> '{}'\nmkdir -p '{}' && cp '{}' '{}'",
            cargo_calls.display(),
            target.display(),
            built.display(),
            artifact.display()
        ),
    ));
    let checkout = need_ok!(fs::canonicalize(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    ));
    let launch = || {
        let envs = [
            (rig_harness_protocol::env::HOME, home.root()),
            (rig_harness_protocol::env::SOURCE, checkout.as_path()),
        ]
        .map(|(name, value)| (std::ffi::OsStr::new(name), Some(value.as_os_str())));
        Launch::from_parts(Path::new(NO_LAUNCHER), false, envs, Some(&here), [])
    };
    let (id, session) = need_ok!(home.new_session());
    need_ok!(session.mark_saved());
    let _lock = need!(need_ok!(session.hold_existing()), "held elsewhere");
    need_ok!(write_script(&home.good(), &old));
    need_ok!(write_script(&home.staged(), &format!("{old}\n# staged")));
    let staged = need_ok!(fs::read(home.staged()));
    let stamp = need_ok!(build::stamp(&home.staged()));
    assert!(
        run(need_ok!(launch()), &resume_args(&id), false).is_err(),
        "a confirmed resume of a locked session must fail"
    );
    assert_ne!(
        need_ok!(build::stamp(&artifact)),
        stamp,
        "the start must have made a build newer than the staged one"
    );
    assert_eq!(
        need_ok!(fs::optional(fs::read(home.staged()))),
        Some(staged.clone()),
        "the refused resume must leave the staged build"
    );
    let after_resume = need_ok!(session_names(&home));
    let calls_before_safe =
        need_ok!(fs::optional(fs::read_to_string(&cargo_calls))).unwrap_or_default();
    let mut reloaded = need_ok!(launch());
    reloaded.carry.reason = Some(StartReason::Reloaded);
    let safe_refused = run(reloaded, &resume_args(&id), true)
        .err()
        .map(|why| why.to_string());
    assert!(
        safe_refused
            .as_deref()
            .is_some_and(|why| why.contains("is open in another rig")),
        "a safe reload resume of a locked session must report it open elsewhere: {safe_refused:?}"
    );
    let calls_after_safe =
        need_ok!(fs::optional(fs::read_to_string(&cargo_calls))).unwrap_or_default();
    assert_eq!(
        calls_after_safe, calls_before_safe,
        "a refused safe reload resume must not invoke cargo"
    );
    assert_eq!(
        need_ok!(fs::optional(fs::read(home.staged()))),
        Some(staged),
        "the refused safe reload resume must leave the staged build"
    );
    let after_safe_resume = need_ok!(session_names(&home));
    let noted = need_ok!(run(
        need_ok!(launch()),
        &["--note".to_owned(), format!("--resume={id}")],
        false,
    ));
    assert_eq!(noted, ExitCode::SUCCESS);
    assert_eq!(
        need_ok!(fs::optional(fs::read_to_string(home.root().join("ran")))).as_deref(),
        Some("new\n"),
        "the new build must run"
    );
    let id = id.to_string();
    assert_eq!(
        (
            after_resume,
            after_safe_resume,
            need_ok!(session_names(&home))
        ),
        (vec![id.clone()], vec![id.clone()], vec![id])
    );
}

#[test]
fn only_bare_interactive_graphical_launch_uses_the_installed_front() {
    let mut report = AgentDescription::default();
    let none: &[&str] = &[];
    assert!(!default_canvas(&report, true, none, true));
    report.flags.push(rig_harness_protocol::DescribedFlag {
        name: "canvas".into(),
        value: None,
        help: String::new(),
    });
    assert!(default_canvas(&report, true, none, true));
    assert!(!default_canvas(&report, false, none, true));
    assert!(!default_canvas(&report, true, none, false));
    for arg in [
        "--terminal",
        "--json",
        "-p",
        "--native-owner",
        "host",
        "--resume",
    ] {
        assert!(!default_canvas(&report, true, &[arg], true));
    }
}

/// A reload that hands a window's state over stays under this launcher,
/// which alone holds it, though the launcher's file was replaced; one
/// that hands nothing over goes on to the new launcher, and every other
/// step is left as it is.
#[test]
fn a_reload_handing_over_stays_under_the_launcher_that_holds_it() {
    use super::Step as Next;

    let stay = |step: Next| keeping_handoff(step, true);
    assert_eq!(
        stay(Next::Restart {
            to: None,
            reexec: true,
        }),
        Next::Restart {
            to: None,
            reexec: false,
        }
    );
    assert_eq!(
        stay(Next::Restart {
            to: Some(Start::New),
            reexec: true,
        }),
        Next::Restart {
            to: Some(Start::New),
            reexec: false,
        }
    );
    assert_eq!(
        keeping_handoff(
            Next::Restart {
                to: None,
                reexec: true,
            },
            false
        ),
        Next::Restart {
            to: None,
            reexec: true,
        }
    );
    assert_eq!(stay(Next::RollBack), Next::RollBack);
}

/// Stands in for the window's own sends and receives, which a shell
/// script cannot make: the fake agent touches `RIG_HOME/send` or
/// `RIG_HOME/ask` and waits for `RIG_HOME/done`; this thread answers over
/// the launcher's socket, appending what it received to `RIG_HOME/got`,
/// until `stop` is set.
#[cfg(unix)]
fn window_proxy(
    home: PathBuf,
    run: RunDir,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    use rig_harness_protocol::handoff;
    use std::sync::atomic::Ordering;

    std::thread::spawn(move || {
        while !stop.load(Ordering::Acquire) {
            let (send, ask) = (home.join("send"), home.join("ask"));
            if fs::remove_file(&send).is_ok() {
                let sent = handoff::send_to(&run, b"window state");
                fs::write(home.join("sent"), format!("{}\n", sent.is_ok())).ok();
                fs::write(home.join("done"), "").ok();
            }
            if fs::remove_file(&ask).is_ok() {
                let got = match handoff::receive_from(&run) {
                    Ok(Some(bytes)) => String::from_utf8_lossy(&bytes).into_owned(),
                    Ok(None) => "none".to_owned(),
                    Err(_) => "error".to_owned(),
                };
                let line = format!("{got}\n");
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(home.join("got"));
                if let Ok(file) = file.as_mut() {
                    file.write_all(line.as_bytes()).ok();
                }
                fs::write(home.join("done"), "").ok();
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    })
}

/// The shell commands a fake agent runs to have [`window_proxy`] do
/// `what` (`send` or `ask`) and wait for it, at most ten seconds.
#[cfg(unix)]
fn by_proxy(what: &str) -> String {
    format!(
        "touch \"$RIG_HOME/{what}\"; i=0; while [ ! -e \"$RIG_HOME/done\" ] && [ $i -lt 500 ]; \
         do sleep 0.02; i=$((i+1)); done; rm -f \"$RIG_HOME/done\""
    )
}

/// Notes whether the agent was told to expect a handoff and whether the
/// launcher's socket exists, in `RIG_HOME/flags`.
#[cfg(unix)]
const NOTE_HANDOFF: &str = "echo \"${RIG_HANDOFF:-unset} $([ -S \"$RIG_RUN/handoff\" ] && echo socket || echo none)\" >> \"$RIG_HOME/flags\"";

/// Runs `home`'s good build as a native window (`--canvas` when `window`)
/// or not, with the fake agent's starts in `agent`, a proxy answering for
/// it, and a script `RIG_HOME/failing` of `failing`'s body when given;
/// returns the home's `flags`, `got` and `ran` files, and whether the
/// socket outlived the run.
#[cfg(unix)]
fn handed_over(
    home: &Home,
    window: bool,
    agent: &str,
    failing: Option<&str>,
) -> Result<(String, String, String, bool), Box<dyn Error>> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let run = locks::hold_run(home)?;
    if let Some(failing) = failing {
        let path = home.root().join("failing");
        write_script(&path, failing)?;
    }
    fs::write(home.good(), agent)?;
    let stop = Arc::new(AtomicBool::new(false));
    let proxy = window_proxy(
        home.root().to_path_buf(),
        run.dir().clone(),
        Arc::clone(&stop),
    );
    let invocation = Invocation {
        flags: if window {
            vec![("canvas".to_owned(), None)]
        } else {
            Vec::new()
        },
        ..Invocation::default()
    };
    let ran = run_agent_with(
        home,
        no_launcher(home)?,
        run.dir(),
        Start::New,
        None,
        invocation,
        false,
    );
    stop.store(true, Ordering::Release);
    proxy.join().ok();
    ran?;
    let socket = run.dir().path().join("handoff").exists();
    Ok((
        read_home(home, "flags"),
        read_home(home, "got"),
        read_home(home, "ran"),
        socket,
    ))
}

/// Removes the agent's session directory as a sessionless front's reload
/// does, so the launcher restarts a session that left nothing behind.
#[cfg(unix)]
const SESSIONLESS: &str = "rm -rf \"$RIG_HOME/sessions/$RIG_SESSION\"";

/// A sessionless window's state sent before a reload reaches the new
/// build, told to expect it; the new build that stops before it is ready
/// is rolled back, and the previous build is offered the very same bytes;
/// ready, the window's next start is offered nothing. Nothing of it is a
/// file.
#[cfg(unix)]
#[test]
fn a_window_handoff_reaches_the_new_build_and_survives_its_rollback() {
    let home = builds("handoff", "", "");
    let failing = home.root().join("failing");
    let failing_body = format!(
        "[ -n \"$RIG_DESCRIBE\" ] && exit 0\necho failing >> \"$RIG_HOME/ran\"\n{NOTE_HANDOFF}\n{}\nexit 1",
        by_proxy("ask")
    );
    let swap = format!(
        "cp {} \"$RIG_HOME/bin/staged-$RIG_SESSION\"",
        failing.display()
    );
    let own = || sh("echo own >> \"$RIG_HOME/ran\"");
    let agent = fake_agent::script(&[
        &[
            own(),
            sh(NOTE_HANDOFF),
            Step::Ready,
            sh(&swap),
            sh(&by_proxy("send")),
            sh(SESSIONLESS),
            Step::End(AgentEnd::Reload),
        ],
        &[
            own(),
            sh(NOTE_HANDOFF),
            sh(&by_proxy("ask")),
            Step::Ready,
            sh(SESSIONLESS),
            Step::End(AgentEnd::Reload),
        ],
        &[own(), sh(NOTE_HANDOFF), sh(&by_proxy("ask"))],
    ]);
    let checked = fs::remove_file(home.staged())
        .map_err(Into::into)
        .and_then(|()| handed_over(&home, true, &agent, Some(&failing_body)));
    // `got` is the test's own record; no other file holds the bytes.
    let unwritten = std::process::Command::new("grep")
        .args(["-rl", "--exclude=got", "window state"])
        .arg(home.root())
        .output()
        .map(|out| out.stdout.is_empty())
        .map_err(|failure| failure.to_string());
    fs::remove_dir_all(home.root()).ok();
    assert_eq!(unwritten, Ok(true));
    let checked = checked.map_err(|failure| failure.to_string());
    assert_eq!(
        checked,
        Ok((
            "unset socket\n1 socket\n1 socket\nunset socket\n".to_owned(),
            "window state\nwindow state\nnone\n".to_owned(),
            "own\nfailing\nown\nown\n".to_owned(),
            false
        ))
    );
}

/// An agent that is not a native window gets neither a socket nor the
/// flag.
#[cfg(unix)]
#[test]
fn only_a_window_has_a_handoff_socket() {
    let home = builds("no-handoff", "", "");
    let agent = fake_agent::script(&[&[sh(NOTE_HANDOFF), Step::Ready]]);
    let checked = fs::remove_file(home.staged())
        .map_err(Into::into)
        .and_then(|()| handed_over(&home, false, &agent, None));
    fs::remove_dir_all(home.root()).ok();
    let flags = checked
        .map(|(flags, ..)| flags)
        .map_err(|failure| failure.to_string());
    assert_eq!(flags, Ok("unset none\n".to_owned()));
}

/// Only a Canvas launch inherits the launcher's detected local checkout as
/// `RIG_SOURCE` when `launch.source` is unset; explicit `RIG_SOURCE` wins,
/// and other fronts stay unset.
#[cfg(unix)]
#[test]
fn canvas_launch_inherits_detected_local_source_only_when_unset() {
    let Ok(RigSource::Local(detected)) = RigSource::detect(None) else {
        return;
    };
    let agent = fake_agent::script(&[&[
        sh("echo \"${RIG_SOURCE:-unset}\" > \"$RIG_HOME/source\""),
        Step::Ready,
    ]]);
    let run_with =
        |name: &str, canvas: bool, explicit: Option<PathBuf>| -> Result<String, String> {
            (|| -> Result<String, Box<dyn Error>> {
                let home = builds(name, "", "");
                fs::remove_file(home.staged())?;
                fs::write(home.good(), &agent)?;
                let mut launch = no_launcher(&home)?;
                if let Some(path) = explicit {
                    launch.source = Some(AbsPath::new(path)?);
                }
                let invocation = Invocation {
                    flags: if canvas {
                        vec![("canvas".to_owned(), None)]
                    } else {
                        Vec::new()
                    },
                    ..Invocation::default()
                };
                let run = locks::hold_run(&home)?;
                run_agent_with(
                    &home,
                    launch,
                    run.dir(),
                    Start::New,
                    None,
                    invocation,
                    false,
                )?;
                Ok(read_home(&home, "source").trim().to_owned())
            })()
            .map_err(|why| why.to_string())
        };
    let custom = detected.join("custom");
    assert_eq!(
        run_with("canvas-source-detected", true, None),
        Ok(detected.display().to_string())
    );
    assert_eq!(
        run_with("canvas-source-explicit", true, Some(custom.clone())),
        Ok(custom.display().to_string())
    );
    assert_eq!(
        run_with("terminal-source-unset", false, None),
        Ok("unset".to_owned())
    );
}
