//! A front with no screen that clients attach to: `rig --native-owner`
//! keeps a session running and serves it on the private Unix socket that
//! [`wire::SOCKET_ENV`] names. Clients see the latest visible state and make
//! requests, each carried out once and followed to its outcome ([`wire`]).
//! Attaching and leaving change nothing the session does.
//!
//! ```no_run
//! # #[cfg(unix)] {
//! use rig_harness::prelude::*;
//!
//! App::new().add_plugins(rig_owner::OwnerPlugin);
//! # }
//! ```

pub use rig_session_protocol as wire;

#[cfg(unix)]
mod ledger;
#[cfg(unix)]
pub mod operations;
#[cfg(unix)]
mod project;
#[cfg(unix)]
mod requests;
#[cfg(unix)]
mod server;

#[cfg(all(test, unix))]
mod tests;

#[cfg(unix)]
pub use plugin::OwnerPlugin;

#[cfg(unix)]
mod plugin {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    use rig_basics::models::{FirstPickPlugin, FirstPickSystems};
    use rig_harness::pick::PickPlugin;
    use rig_harness::prelude::*;
    use rig_harness::rig_ecs::stage::follow_successor;
    use rig_harness::rig_ecs::tasks::PollTasks;
    use rig_harness::run::{RunPlugin, RunStartSystems};
    use tokio::sync::mpsc;

    use crate::project::{self, Notices, Published};
    use crate::requests::{self, Inbox, Pickers, Requested, Tracking};
    use crate::server::{self, Hub, REQUESTS, SocketFile};
    use crate::wire::SOCKET_ENV;

    /// The front's name and option.
    pub(crate) const FRONT: &str = "native-owner";

    /// Where the owner listens, in place of [`SOCKET_ENV`].
    #[derive(Resource, Clone)]
    pub(crate) struct SocketPath(pub(crate) PathBuf);

    /// The socket's file, while the owner serves it.
    #[derive(Resource)]
    struct Serving(#[expect(dead_code, reason = "removes the file when dropped")] SocketFile);

    /// `rig --native-owner`: the session served to clients on a private
    /// Unix socket.
    #[derive(Default)]
    pub struct OwnerPlugin;

    impl Plugin for OwnerPlugin {
        fn build(&self, app: &mut App) {
            app.ensure_plugin(RunPlugin);
            app.ensure_plugin(PickPlugin);
            app.ensure_plugin(FirstPickPlugin);
            app.add_front(Front::new(FRONT).shows_pickers().on_flag(
                FRONT,
                "Serve the session to native clients on the socket RIG_OWNER_SOCKET names",
            ));
        }

        fn finish(&self, app: &mut App) {
            if app.runs_front(FRONT)
                && let Err(why) = install(app)
            {
                app.refuse_run(format!("--{FRONT}: {why}"));
            }
        }
    }

    /// Why the owner cannot run.
    #[derive(Debug, thiserror::Error)]
    pub(crate) enum InstallError {
        #[error("{SOCKET_ENV} must name the socket to serve")]
        NoSocket,
        #[error("it needs rig's tokio runtime")]
        NoRuntime,
        #[error(transparent)]
        Socket(#[from] server::SocketError),
    }

    /// A draft in a client doesn't start a conversation log. Until the first
    /// message, a reload therefore has no saved agent to restore. Give only
    /// that initial root a session-scoped identity, before the kernel would
    /// create a fresh UUID. Never substitute a new recipient in the client.
    pub(crate) fn ensure_initial_root(world: &mut World, session: &str) {
        if session
            .parse::<rig_harness::harness_protocol::SessionId>()
            .is_err()
            || world
                .query_filtered::<(), With<Agent>>()
                .iter(world)
                .next()
                .is_some()
        {
            return;
        }
        spawn_root(world, AgentId(format!("root-{session}")));
    }

    /// Makes this app the owner.
    pub(crate) fn install(app: &mut App) -> Result<(), InstallError> {
        let world = app.world();
        let path = world
            .get_resource::<SocketPath>()
            .map(|path| path.0.clone())
            .or_else(|| std::env::var_os(SOCKET_ENV).map(PathBuf::from))
            .filter(|path| !path.as_os_str().is_empty())
            .ok_or(InstallError::NoSocket)?;
        let (Some(TokioRuntime(runtime)), Some(wake)) = (
            world.get_resource::<TokioRuntime>().cloned(),
            world.get_resource::<Wake>().cloned(),
        ) else {
            return Err(InstallError::NoRuntime);
        };
        let session = world
            .get_resource::<SessionPaths>()
            .and_then(|paths| paths.path().file_name())
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let since = SystemTime::now().duration_since(UNIX_EPOCH);
        let incarnation = format!(
            "{:x}-{:x}",
            std::process::id(),
            since.unwrap_or_default().as_nanos()
        );
        let (sender, inbox) = mpsc::channel(REQUESTS);
        let hub = Arc::new(Hub::new(session.clone(), incarnation, sender, wake));
        let entered = runtime.enter();
        let (listener, file, user) = server::bind(&path)?;
        runtime.spawn(server::serve(listener, user, Arc::clone(&hub)));
        drop(entered);
        app.insert_resource(Serving(file))
            .insert_resource(Inbox(inbox))
            .insert_resource(Tracking::new(hub))
            .init_resource::<Pickers>()
            .init_resource::<Notices>()
            .init_resource::<Published>()
            .add_systems(
                Startup,
                (move |world: &mut World| ensure_initial_root(world, &session))
                    .before(rig_harness::rig_ecs::StartupSystems::FirstAgent),
            )
            .run_after_start()
            .add_observer(requests::message_settled)
            .add_observer(requests::message_gone)
            .add_observer(requests::turn_ended)
            .add_observer(follow_successor::<Requested>)
            .add_systems(
                Update,
                requests::carry_out
                    .run_if(|start: Res<RunStart>| start.is_over())
                    .after(PollTasks)
                    .after(RunStartSystems)
                    .after(FirstPickSystems)
                    .before(AgentLoop),
            )
            .add_systems(
                Last,
                (project::note, project::publish)
                    .chain()
                    .after(CurrentAgentSystems),
            )
            .add_systems(
                Last,
                (|mut commands: Commands| commands.remove_resource::<Serving>())
                    .in_set(OnAppExitSystems)
                    .run_if(on_message::<AppExit>),
            );
        Ok(())
    }
}
