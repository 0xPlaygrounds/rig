use rig_ecs::commands::{AppCommandsExt, CommandArgs, RunCommand};
use rig_harness::prelude::*;

use super::BasicCommandsPlugin;

/// The `Workspace` methods of a test workspace that removes, renames, lists
/// and runs nothing, and takes each path as canonical.
macro_rules! workspace_stubs {
    () => {
        fn remove(&self, _: &::std::path::Path) -> ::std::io::Result<()> {
            Err(::std::io::ErrorKind::Unsupported.into())
        }

        fn rename(&self, _: &::std::path::Path, _: &::std::path::Path) -> ::std::io::Result<()> {
            Err(::std::io::ErrorKind::Unsupported.into())
        }

        fn canonical(&self, path: &::std::path::Path) -> ::std::path::PathBuf {
            path.to_path_buf()
        }

        fn files(
            &self,
            _: &::std::path::Path,
            _: Option<&str>,
            _: ::rig_tools::workspace::Listing,
        ) -> ::std::io::Result<::rig_tools::workspace::Listed> {
            Ok(::rig_tools::workspace::Listed::default())
        }

        fn spawn(
            &self,
            _: &::rig_tools::process::Launcher,
            _: Option<&::std::path::Path>,
            _: &::std::ffi::OsStr,
            _: &[::std::ffi::OsString],
            _: ::rig_tools::process::Spawn,
        ) -> ::std::io::Result<::rig_tools::process::Process> {
            Err(::std::io::ErrorKind::Unsupported.into())
        }
    };
}
pub(crate) use workspace_stubs;

/// Saving a brief starts no work. Restore its latest value, not each earlier version.
#[test]
fn an_assignment_survives_restart_until_explicitly_cleared() {
    use rig_harness_test_support::{MemoryStore, app_on, first_agent};
    let store = MemoryStore::default();
    let start = || {
        let (mut app, wakes) = app_on(&store);
        app.add_plugins((AgentPlugin, SessionLogPlugin, BasicCommandsPlugin));
        app.finish();
        app.update();
        (app, wakes)
    };
    let briefs = |world: &mut World| {
        world
            .query::<(&SectionOf, &PromptSection)>()
            .iter(world)
            .filter(|(_, section)| section.tag == "assignment" && !section.text.is_empty())
            .map(|(of, section)| (of.0, section.text.clone()))
            .collect::<Vec<_>>()
    };
    let (mut app, _wakes) = start();
    let agent = spawn_root(app.world_mut(), ()).id();
    for text in ["assignment set old", "assignment set verify offline"] {
        app.world_mut()
            .trigger(RunCommand::new(agent, text.to_owned()));
        app.update();
    }
    assert!(app.world().get::<ActiveTurn>(agent).is_none());
    let recorded = briefs(app.world_mut());
    assert!(
        matches!(recorded.as_slice(), [(id, text)] if *id == agent && text.ends_with("verify offline"))
    );
    drop(app);
    let (mut app, _wakes) = start();
    let restored = first_agent(app.world_mut());
    assert!(restored.is_some());
    let Some(agent) = restored else { return };
    let restored = briefs(app.world_mut());
    assert!(
        matches!(restored.as_slice(), [(id, text)] if *id == agent && text.ends_with("verify offline"))
    );
    app.world_mut()
        .trigger(RunCommand::new(agent, "assignment clear".to_owned()));
    app.update();
    assert!(briefs(app.world_mut()).is_empty());
    drop(app);
    let (mut app, _wakes) = start();
    assert!(first_agent(app.world_mut()).is_some());
    assert!(briefs(app.world_mut()).is_empty());
}

#[test]
fn retry_is_an_unknown_command() {
    let mut app = App::new();
    app.add_plugins((AgentPlugin, BasicCommandsPlugin));
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    world.trigger(RunCommand::new(agent, "retry".to_owned()));
    world.flush();
    let why: Vec<Option<&str>> = app
        .world()
        .resource::<Messages<Recalled>>()
        .iter_current_update_messages()
        .map(|recalled| recalled.why.as_deref())
        .collect();
    assert_eq!(why, [Some("Unknown command /retry.")]);
}

#[test]
fn every_help_starts_two_columns_after_the_widest_name() {
    let mut app = App::new();
    app.add_plugins((AgentPlugin, BasicCommandsPlugin))
        .add_command("claude-cloak", "Cloak", |_: In<CommandArgs>| {})
        .add_command("skill:diagnose-crash", "Diagnose", |_: In<CommandArgs>| {})
        .add_command("日本語", "Wide", |_: In<CommandArgs>| {});
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    world.trigger(RunCommand::new(agent, "help".to_owned()));
    world.flush();
    let mut notices = app.world_mut().resource_mut::<Messages<Notice>>();
    let text: Vec<String> = notices.drain().map(|notice| notice.text).collect();
    // Columns on the screen: a wide name's characters take two each.
    let columns: Vec<Option<usize>> = text
        .iter()
        .flat_map(|text| text.lines())
        .map(|line| {
            let (_, help) = line.split_once(' ')?;
            let start = line.len() - help.trim_start().len();
            line.get(..start).map(unicode_width::UnicodeWidthStr::width)
        })
        .collect();
    assert_eq!(columns.len(), 6, "{text:?}");
    assert!(
        columns
            .iter()
            .all(|column| *column == Some("/skill:diagnose-crash  ".len())),
        "{text:?}"
    );
}

#[test]
fn a_session_switch_refused_while_a_turn_runs_comes_back_in_the_input() {
    let home = rig_harness_test_support::scratch_home("rig-basics-switch-mid-turn");
    let mut app = App::new();
    app.insert_resource(RigHome(home.clone()))
        .add_plugins((AgentPlugin, crate::sessions::SessionsPlugin));
    let world = app.world_mut();
    let mut conversation = Conversation::default();
    conversation.push(rig_core::completion::Message::user("Keep this session"));
    let agent = spawn_root(world, conversation).id();
    world.spawn(TurnOf(agent));
    for line in ["new", "resume 1-1"] {
        world.trigger(RunCommand::new(agent, line));
        world.flush();
        let recalled: Vec<Recalled> = world.resource_mut::<Messages<Recalled>>().drain().collect();
        assert_eq!(recalled.len(), 1, "{line}");
        assert!(
            recalled.iter().all(|recalled| {
                recalled.agent == agent
                    && recalled.text == format!("/{line}")
                    && recalled
                        .why
                        .as_ref()
                        .is_some_and(|why| why.contains("A turn is running"))
            }),
            "{line}: {recalled:?}"
        );
    }
    std::fs::remove_dir_all(home.root()).ok();
}

#[test]
fn a_command_refused_while_a_turn_runs_comes_back_in_the_input() {
    let mut app = App::new();
    app.add_plugins((
        AgentPlugin,
        crate::models::ModelsPlugin,
        crate::compaction::CompactionPlugin,
    ));
    let world = app.world_mut();
    let agent = spawn_root(world, ()).id();
    world.spawn(TurnOf(agent));
    for line in ["model ollama/llama3", "compact"] {
        world.trigger(RunCommand::new(agent, line));
        world.flush();
        let recalled: Vec<Recalled> = world.resource_mut::<Messages<Recalled>>().drain().collect();
        assert_eq!(recalled.len(), 1, "{line}");
        assert!(
            recalled.iter().all(|recalled| {
                recalled.agent == agent
                    && recalled.text == format!("/{line}")
                    && recalled
                        .why
                        .as_ref()
                        .is_some_and(|why| why.contains("A turn is running"))
            }),
            "{line}: {recalled:?}"
        );
    }
}

mod dispatch;
