//! `/reload now`: the build runs beside the agents' work, and the restart
//! waits for none of it. The exit leaves each running turn for the restart
//! ([`CarryOn`]), which goes on with it once: a crash after that stops it as
//! any crash does. A tool that still runs is cut off, and its agent reads
//! so. An agent that only waited for a background call is woken.

use rig_harness::prelude::*;
use rig_harness::rig_ecs::StopTurnsOnExit;
use rig_harness::rig_ecs::session_log::Never;
use rig_harness::rig_ecs::turn::BackgroundWork;

/// Whether the reload that was asked for waits for no work.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Now(pub(crate) bool);

/// Whether the turns the last exit left are to go on.
#[derive(Resource, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Resource, Saved, Default, Clone, Debug)]
pub(crate) struct Leaving(bool);

/// On an idle agent whose background calls the restart cut off, until it
/// is woken after it.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Saved(Never), Default, Clone, Debug)]
pub(crate) struct CutOff;

const CUT_OFF: &str = "Rig restarted, which cut off your background calls, as the messages before \
    say. Carry on with what you were doing. Run one again only if it is still needed and what it \
    may have done already allows it.";

pub(crate) fn add(app: &mut App) {
    app.register_type::<Leaving>()
        .register_type::<CutOff>()
        .init_resource::<Now>()
        .init_resource::<Leaving>()
        .add_systems(PostStartup, wake)
        .add_systems(AgentPass, carry_on.in_set(Stage::Gate))
        .add_systems(
            Last,
            (
                leave
                    .in_set(OnAppExitSystems)
                    .before(StopTurnsOnExit)
                    .run_if(on_message::<AppExit>),
                arrived.run_if(not(on_message::<AppExit>)),
            ),
        );
}

/// Leaves the running turns for the restart, and marks who has none but
/// waits for a call.
pub(crate) fn leave(
    now: Res<Now>,
    reason: Option<Res<ExitReason>>,
    turns: Query<Entity, (With<TurnOf>, Without<Settled>)>,
    idle: Query<Entity, (With<Agent>, Without<ActiveTurn>)>,
    background: BackgroundWork,
    mut leaving: ResMut<Leaving>,
    mut commands: Commands,
) {
    if !now.0 || !matches!(reason.as_deref(), Some(ExitReason::Reload)) {
        return;
    }
    leaving.0 = true;
    for turn in &turns {
        commands.entity(turn).insert(CarryOn);
    }
    for agent in idle.iter().filter(|&agent| background.for_agent(agent)) {
        commands.entity(agent).insert(CutOff);
    }
}

fn carry_on(
    leaving: Res<Leaving>,
    turns: Query<Entity, (With<Restored>, With<TurnOf>, Without<CarryOn>)>,
    mut commands: Commands,
) {
    if leaving.0 {
        for turn in &turns {
            commands.entity(turn).insert(CarryOn);
        }
    }
}

/// Once every turn that was left goes on, a crash is a crash again.
fn arrived(turns: Query<(), (With<Restored>, With<TurnOf>)>, mut leaving: ResMut<Leaving>) {
    if leaving.0 && turns.is_empty() {
        leaving.0 = false;
    }
}

pub(crate) fn wake(agents: Query<Entity, With<CutOff>>, mut commands: Commands) {
    for agent in &agents {
        commands.entity(agent).remove::<CutOff>();
        let news = Deliver::new(agent, CUT_OFF, DeliveryMode::Steer);
        commands.trigger(news.with_author(Author::plugin("reload")));
    }
}
