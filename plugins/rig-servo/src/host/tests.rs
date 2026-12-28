//! Rig with a shell that is a script: what the page asks reaches the agents,
//! and what the agents say reaches the page, whatever becomes of the shell.

use std::os::unix::fs::PermissionsExt;
use std::sync::mpsc::Receiver as Wakes;

use rig_core::Model;
use rig_harness::activity::ActivityPlugin;
use rig_harness::harness_protocol::{Invocation, SessionId};
use rig_harness::watch::WatchPlugin;
use rig_harness_test_support::{app_in, reply, run_until, scratch_home, scripted_models};

use super::*;

/// A shell that takes everything and writes what it was told to `$0.log`.
/// Its page asks for what a line of `$0.ask` says. `--rehearse` passes
/// unless the interface says `broken`.
const SHELL: &str = r#"#!/bin/sh
if [ "$1" = --rehearse ]; then
  if grep -q broken "$2/app.js"; then why='"broken"'; else why=null; fi
  echo "{\"rehearsed\":{\"why\":$why}}"; exit
fi
[ -e "$0.crash" ] && { rm "$0.crash"; exit 1; }
env > "$0.env"
shown=
while read -r line; do
  printf '%s\n' "$line" >> "$0.log"
  v=$(printf %s "$line" | sed 's/.*"version":\([0-9]*\).*/\1/')
  case $line in
    '{"show"'*) echo "{\"ready\":{\"version\":$v}}" ;;
    *)
      [ "$shown" = "$v" ] || { shown=$v; echo "{\"shown\":{\"version\":$v}}"; }
      if [ -e "$0.ask" ]; then
        while read -r ask; do echo "{\"page\":{\"version\":$v,\"action\":$ask}}"; done < "$0.ask"
        rm "$0.ask"
      fi
      echo "{\"took\":{\"version\":$v}}" ;;
  esac
done
"#;

struct Run {
    app: App,
    wakes: Wakes<()>,
    shell: PathBuf,
}

impl Run {
    fn new(name: &str) -> std::io::Result<Self> {
        let home = scratch_home(name);
        std::fs::create_dir_all(home.root().join("servo"))?;
        let shell = home.root().join("servo/rig-servo-shell");
        std::fs::write(&shell, SHELL)?;
        std::fs::set_permissions(&shell, std::fs::Permissions::from_mode(0o700))?;
        let (mut app, wakes) = app_in(&home, &SessionId::generate());
        let answers = ["first answer", "second answer", "third answer"].map(reply);
        let model = Model::from_stream_turns(answers);
        app.insert_resource(scripted_models([("test/model", &model)]))
            .insert_resource(Invoked {
                args: Invocation {
                    flags: vec![(crate::FRONT.to_owned(), None)],
                    ..Invocation::default()
                },
                terminal: false,
            })
            .add_plugins((
                AgentPlugin,
                SessionLogPlugin,
                CurrentAgentPlugin,
                ActivityPlugin,
                WatchPlugin,
                crate::ServoPlugin,
            ));
        for id in ["one", "two"] {
            let id = AgentId(id.to_owned());
            let model = ModelChoice("test/model".to_owned());
            spawn_root(app.world_mut(), (Name::new("agent"), id, model));
        }
        app.finish();
        app.cleanup();
        let mut run = Self { app, wakes, shell };
        run.until(|host| host.shown.is_some());
        Ok(run)
    }

    fn until(&mut self, done: impl Fn(&Host) -> bool) {
        run_until(&mut self.app, &self.wakes, |world| {
            world.get_resource().is_some_and(&done)
        });
    }

    fn file(&self, end: &str) -> PathBuf {
        let mut path = self.shell.clone().into_os_string();
        path.push(end);
        path.into()
    }

    /// Has the page ask for `actions`, once it is told something.
    fn ask(&mut self, actions: &str) -> std::io::Result<()> {
        std::fs::write(self.file(".ask"), format!("{actions}\n"))?;
        let mut host = self.app.world_mut().resource_mut::<Host>();
        host.notice(Level::Info, "ask".to_owned());
        Ok(())
    }

    /// Runs until the shell was told `text`.
    fn told(&mut self, text: &str) {
        let log = self.file(".log");
        self.until(|_| std::fs::read_to_string(&log).is_ok_and(|log| log.contains(text)));
    }
}

#[test]
fn a_prompt_is_answered_in_the_window() -> std::io::Result<()> {
    let mut run = Run::new("prompt")?;
    // To the agent named, not the one shown, and never as a command.
    run.ask(concat!(
        r#"{"t":"prompt","agent":"two","text":"/quit"}"#,
        "\n",
        r#"{"t":"show","agent":"two"}"#
    ))?;
    run.told("first answer");
    run.told(r#"\"shown\":\"two\""#);
    run.told("/quit");
    let exit = run.app.should_exit();
    let env = std::fs::read_to_string(run.file(".env"))?;
    assert_eq!(exit, None);
    assert!(!env.contains("CARGO"), "it got more than it needs: {env}");
    Ok(())
}

#[test]
fn agents_go_on_when_the_shell_ends() -> std::io::Result<()> {
    let mut run = Run::new("ends")?;
    run.ask(concat!(
        r#"{"t":"draft","text":"half a thought"}"#,
        "\n",
        r#"{"t":"prompt","agent":"one","text":"hello"}"#
    ))?;
    run.told("first answer");
    let host = run.app.world().resource::<Host>();
    if let Some(shell) = &host.shell {
        shell.group.kill();
    }
    run.until(|host| host.started == 2 && host.shown.is_some());
    // The new window has the draft and the conversation.
    let log = std::fs::read_to_string(run.file(".log"))?;
    let last = log.rfind(r#"{"show""#).and_then(|at| log.get(at..));
    let last = last.unwrap_or_default().to_owned();
    assert!(last.contains("half a thought"), "{last}");
    assert!(last.contains("first answer"), "{last}");
    Ok(())
}

#[test]
fn only_an_interface_that_passes_is_shown() -> std::io::Result<()> {
    let mut run = Run::new("edits")?;
    let page = run
        .app
        .world()
        .resource::<Host>()
        .versions
        .ui
        .join("app.js");
    run.until(|host| !host.rehearsing);
    std::fs::write(&page, "broken")?;
    run.told("did not pass its rehearsal");
    let shown = run.app.world().resource::<Host>().shown;
    std::fs::write(&page, "// better")?;
    run.until(|host| host.shown.is_some_and(|version| version > 0));
    let started = run.app.world().resource::<Host>().started;
    assert_eq!(shown, Some(0));
    assert_eq!(started, 1, "the window stayed open");
    Ok(())
}

#[test]
fn one_crash_at_the_start_does_not_cost_the_edit() -> std::io::Result<()> {
    let mut run = Run::new("crash")?;
    let page = run
        .app
        .world()
        .resource::<Host>()
        .versions
        .ui
        .join("app.js");
    run.until(|host| !host.rehearsing);
    std::fs::write(&page, "// better")?;
    run.until(|host| host.shown.is_some_and(|version| version > 0));
    let version = run.app.world().resource::<Host>().shown;
    std::fs::write(run.file(".crash"), "")?;
    if let Some(shell) = &run.app.world().resource::<Host>().shell {
        shell.group.kill();
    }
    run.until(|host| host.started == 3 && host.shown.is_some());
    assert_eq!(run.app.world().resource::<Host>().shown, version);
    Ok(())
}

#[test]
fn a_version_that_fails_in_the_window_is_taken_back() -> std::io::Result<()> {
    let mut run = Run::new("back")?;
    let page = run
        .app
        .world()
        .resource::<Host>()
        .versions
        .ui
        .join("app.js");
    run.until(|host| !host.rehearsing);
    std::fs::write(&page, "// better")?;
    run.until(|host| host.shown.is_some_and(|version| version > 0));
    let host = run.app.world_mut().resource_mut::<Host>();
    let (number, version) = (host.started, host.versions.current());
    let failed = FromShell::Failed {
        version,
        why: "It stopped answering".to_owned(),
        stuck: true,
    };
    host.sender.send(News::Shell(number, failed)).ok();
    run.until(|host| host.started == 2 && host.shown == Some(0));
    Ok(())
}
