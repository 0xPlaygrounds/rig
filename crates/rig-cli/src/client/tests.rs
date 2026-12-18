#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures run programs and touch files of their own"
)]

use std::cell::Cell;
use std::path::Path;
use std::process::{Command, ExitCode};

use rig_harness_protocol::{Home, fs};

use super::*;
use crate::test_launch as at;
use crate::test_support::{TempHome, need_err, need_ok, write_script};

/// The launcher the tests' clients are told of: no file.
const LAUNCHER: &str = "/nonexistent/rig";

/// A client that says it is ready and asks for a new build of itself. On
/// the cutover it hands its workspace on; when the build fails it notes
/// what it was told and quits. Started with a workspace, it restores it
/// and stays until the supervisor took the workspace away.
const OLD: &str = "\
if [ -n \"$RIG_CLIENT_HANDOFF\" ]; then
  echo \"old restored $(cat \"$RIG_CLIENT_HANDOFF\") notice=${RIG_NOTICE:+yes}\" >> \"$RIG_HOME/log\"
  touch \"$RIG_RUN/ready\"
  while [ -e \"$RIG_CLIENT_HANDOFF\" ]; do sleep 0.05; done
  exit 0
fi
echo \"old started launcher=$RIG_MUX_LAUNCHER\" >> \"$RIG_HOME/log\"
touch \"$RIG_RUN/ready\"
touch \"$RIG_RUN/client-reload\"
until [ -e \"$RIG_RUN/client-cutover\" ] || grep -q failed \"$RIG_RUN/client-build\" 2>/dev/null; do
  sleep 0.05
done
if [ -e \"$RIG_RUN/client-cutover\" ]; then
  printf snapshot > \"$RIG_RUN/client-handoff.tmp\"
  mv \"$RIG_RUN/client-handoff.tmp\" \"$RIG_RUN/client-handoff\"
  echo \"old handed on\" >> \"$RIG_HOME/log\"
  exit 0
fi
echo \"old heard $(sed -n 1p \"$RIG_RUN/client-build\")\" >> \"$RIG_HOME/log\"
sed -n 3p \"$RIG_RUN/client-build\" > \"$RIG_HOME/failed-log\"
exit 0
";

/// A new client that restores the workspace and says so.
const NEW: &str = "\
echo \"new restored $(cat \"$RIG_CLIENT_HANDOFF\")\" >> \"$RIG_HOME/log\"
touch \"$RIG_RUN/ready\"
while [ -e \"$RIG_CLIENT_HANDOFF\" ]; do sleep 0.05; done
echo \"new saw the workspace taken away\" >> \"$RIG_HOME/log\"
exit 0
";

/// A new client that reads the workspace and stops before it is ready.
const BROKEN: &str = "\
echo \"broken saw $(cat \"$RIG_CLIENT_HANDOFF\")\" >> \"$RIG_HOME/log\"
exit 9
";

/// A client that says it is ready and quits.
const QUITS: &str = "\
echo \"quits notice=${RIG_NOTICE:+yes}\" >> \"$RIG_HOME/log\"
touch \"$RIG_RUN/ready\"
exit 0
";

/// The builds of a test, in order: each call of the returned function is
/// the next build, which puts that client where cargo would, or fails as
/// cargo does when there is none (`None`, and after the last).
fn builds(
    home: &Home,
    clients: &[Option<&str>],
) -> impl Fn(bool) -> Result<Command, Box<dyn Error>> {
    let sources = home.root().join("sources");
    fs::create_dir_all(&sources).ok();
    for (number, client) in clients.iter().enumerate() {
        if let Some(client) = client {
            write_script(&sources.join(number.to_string()), client).ok();
        }
    }
    let artifact = Layout::of(home).artifact();
    let built = Cell::new(0_usize);
    move |_live| {
        let source = sources.join(built.get().to_string());
        built.set(built.get() + 1);
        let mut command = Command::new("sh");
        if source.exists() {
            command
                .args([
                    "-c",
                    "mkdir -p \"$(dirname \"$2\")\" && cp \"$1\" \"$2\"",
                    "sh",
                ])
                .arg(source)
                .arg(&artifact);
        } else {
            command.args(["-c", "echo 'error: it does not compile' >&2; exit 101"]);
        }
        Ok(command)
    }
}

/// What the test's clients noted, a line each.
fn noted(home: &Home) -> String {
    fs::read_to_string(home.root().join("log")).unwrap_or_default()
}

/// The good build's text.
fn good(home: &Home) -> String {
    fs::read_to_string(Layout::of(home).good()).unwrap_or_default()
}

/// Whether a supervisor's run directory is left.
fn runs_left(home: &Home) -> usize {
    fs::read_dir(Layout::of(home).runs())
        .map(Iterator::count)
        .unwrap_or_default()
}

/// A client that asks for a new build keeps running while it is built,
/// hands its workspace to the new client, and the workspace is gone once
/// that one is ready; the new build is then the good one.
#[test]
fn a_reload_hands_the_workspace_to_the_new_client_once() {
    let home = TempHome::created("rig-client", "cutover");
    let launch = need_ok!(at(&home, Path::new(LAUNCHER)));
    let make = builds(&home, &[Some(OLD), Some(NEW)]);
    let code = need_ok!(supervise(&launch, &Layout::of(&home), &[], &make));
    assert_eq!(code, ExitCode::SUCCESS);
    assert_eq!(
        noted(&home),
        format!(
            "old started launcher={LAUNCHER}\nold handed on\nnew restored snapshot\n\
             new saw the workspace taken away\n"
        )
    );
    assert!(good(&home).contains("new restored"));
    assert_eq!(runs_left(&home), 0);
}

/// A new client that stops before it is ready gives way to the previous
/// one, which is told why and restores the very workspace it handed on;
/// the good build stays the previous one.
#[test]
fn a_new_client_that_never_gets_ready_is_rolled_back_with_the_same_workspace() {
    let home = TempHome::created("rig-client", "rollback");
    let launch = need_ok!(at(&home, Path::new(LAUNCHER)));
    let make = builds(&home, &[Some(OLD), Some(BROKEN)]);
    let code = need_ok!(supervise(&launch, &Layout::of(&home), &[], &make));
    assert_eq!(code, ExitCode::SUCCESS);
    assert_eq!(
        noted(&home),
        format!(
            "old started launcher={LAUNCHER}\nold handed on\nbroken saw snapshot\n\
             old restored snapshot notice=yes\n"
        )
    );
    assert!(good(&home).contains("old restored"));
    assert_eq!(runs_left(&home), 0);
}

/// A build that fails leaves the client as it runs: it is told that it
/// failed and where the log is, and nothing replaces it.
#[test]
fn a_reload_whose_build_fails_leaves_the_client_running() {
    let home = TempHome::created("rig-client", "build-fails");
    let launch = need_ok!(at(&home, Path::new(LAUNCHER)));
    let make = builds(&home, &[Some(OLD), None]);
    let layout = Layout::of(&home);
    let code = need_ok!(supervise(&launch, &layout, &[], &make));
    assert_eq!(code, ExitCode::SUCCESS);
    assert_eq!(
        noted(&home),
        format!("old started launcher={LAUNCHER}\nold heard failed\n")
    );
    assert_eq!(
        need_ok!(fs::read_to_string(home.root().join("failed-log"))).trim(),
        layout.build_log().display().to_string()
    );
    assert!(good(&home).contains("old restored"));
}

/// The first build's failure is an error with no good build, and runs the
/// good build, told of the failure, once there is one.
#[test]
fn a_failed_first_build_runs_the_good_build_when_there_is_one() {
    let home = TempHome::created("rig-client", "first-build");
    let launch = need_ok!(at(&home, Path::new(LAUNCHER)));
    let layout = Layout::of(&home);
    let nothing = builds(&home, &[None]);
    let failure = need_err!(supervise(&launch, &layout, &[], &nothing)).to_string();
    assert!(failure.contains("could not build the client"), "{failure}");
    assert_eq!(noted(&home), "");

    let make = builds(&home, &[Some(QUITS), None]);
    for _ in 0..2 {
        let code = need_ok!(supervise(&launch, &layout, &[], &make));
        assert_eq!(code, ExitCode::SUCCESS);
    }
    assert_eq!(noted(&home), "quits notice=\nquits notice=yes\n");
    assert!(good(&home).contains("quits notice"));
}

/// A workspace no client restored outlives its supervisor's directory.
#[test]
fn a_workspace_nobody_restored_is_kept_when_the_run_directory_goes() {
    let home = TempHome::created("rig-client", "kept-workspace");
    let layout = Layout::of(&home);
    let run = need_ok!(Run::hold(&layout));
    let (handoff, other) = (run.file(HANDOFF), run.file(BUILD));
    need_ok!(fs::write(&handoff, "snapshot"));
    need_ok!(fs::write(&other, "ready\n"));
    drop(run);
    assert_eq!(need_ok!(fs::read_to_string(&handoff)), "snapshot");
    assert!(!other.exists());

    // The next process of that id starts with none.
    let next = need_ok!(Run::hold(&layout));
    assert!(!handoff.exists());
    let dir = next.dir.clone();
    drop(next);
    assert!(!dir.exists());
}

/// The client project holds the client and the extras of the client's own
/// settings, each added by its default, and builds into the client's
/// target directory; without extras it adds none.
#[test]
fn the_project_adds_only_the_clients_own_extras() {
    let home = TempHome::created("rig-client", "project");
    let layout = Layout::of(&home);
    // The agent's settings are not the client's.
    need_ok!(fs::write(
        home.settings(),
        "[[plugins.extra]]\ncrate = \"agents\"\nversion = \"1\"\nplugin = \"agents::AgentsPlugin\"\n",
    ));
    let settings = layout.settings();
    let bare = need_ok!(generate::extras(&settings));
    assert_eq!(bare.extras_on().count(), 0);
    let main = generate::main_rs(&settings, &bare);
    assert!(main.contains("rig_mux_client::run(|_app| {})"), "{main}");

    need_ok!(fs::create_dir_all(&layout.root));
    need_ok!(fs::write(
        &settings,
        "[[plugins.extra]]\ncrate = \"mine\"\nversion = \"1.2\"\nplugin = \"mine::MinePlugin\"\n\
         [[plugins.extra]]\ncrate = \"mine\"\nversion = \"1.2\"\nplugin = \"mine::Other\"\n",
    ));
    let plugins = need_ok!(generate::extras(&settings));
    let source = RigSource::Registry;
    let main = generate::main_rs(&settings, &plugins);
    assert!(main.contains("rig_mux_client::run(|app| {"), "{main}");
    for plugin in ["mine::MinePlugin", "mine::Other"] {
        let added = format!("app.add_plugins({plugin}::default());");
        assert_eq!(main.matches(&added).count(), 1, "{main}");
    }
    let manifest = need_ok!(generate::manifest(&settings, &plugins, &source));
    for dependency in ["rig-harness = ", "rig-mux-client = ", "mine = "] {
        assert_eq!(manifest.matches(dependency).count(), 1, "{manifest}");
    }
    assert!(!manifest.contains("agents") && !main.contains("agents"));

    need_ok!(generate::write(
        &layout.project(),
        &layout.target(),
        &settings,
        &plugins,
        &source,
    ));
    let config = need_ok!(fs::read_to_string(
        layout.project().join(".cargo/config.toml")
    ));
    let target = crate::project::quoted_path(&layout.target());
    assert!(
        config.contains(&format!("target-dir = {target}")),
        "{config}"
    );
    assert_eq!(
        need_ok!(fs::read_to_string(layout.project().join("src/main.rs"))),
        main
    );
}
