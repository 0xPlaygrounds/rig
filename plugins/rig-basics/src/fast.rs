//! Fast mode ([`FastPlugin`]): `/fast on` asks for faster answers at a higher
//! price for one agent, `/fast off` ends it, and `/fast` alone changes it.
//!
//! Each model call of an agent's turns then asks for
//! [`ServiceTier::Priority`], which every provider and bridged program
//! carries its own way. A model whose route refuses it never has it: the
//! agent's fast mode ends, with a notice, once it is given such a model. New
//! agents, subagents included, start without it, and the session keeps it.

use rig_core::completion::{CompletionRequest, GenerationOptions, ServiceTier};
use rig_core::effect::EffectKind;
use rig_core::serve::Serve as _;
use rig_harness::prelude::*;

/// Adds `/fast`; with the `tui` feature the status line says `fast` while it
/// is on.
#[derive(Default)]
pub struct FastPlugin;

impl Plugin for FastPlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<Fast>()
            .add_command(
                "fast",
                "Faster answers at a higher price, where the model offers them: /fast [on|off]",
                fast,
            )
            .add_observer(end_where_refused)
            .add_systems(
                AgentPass,
                // The model a call goes to is settled then.
                ask.in_set(Stage::Prepare)
                    .after(PrepareSystems::Adapt)
                    .before(PrepareSystems::AdaptOutermost),
            );
        #[cfg(feature = "tui")]
        rig_tui::AppStatusPartsExt::add_status_part(app, &ITEM, "Fast mode")
            .add_systems(PostUpdate, show.in_set(rig_tui::StatusSystems::Show));
    }
}

/// On an agent in fast mode.
#[derive(Component, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Saved, Default, Clone, Debug)]
pub struct Fast;

/// Why the model of `connection` has no fast mode; nothing is sent.
fn refusal(connection: &Connection) -> Option<String> {
    let options = GenerationOptions::default().service_tier(ServiceTier::Priority);
    let kind = EffectKind::Completion {
        request: CompletionRequest::new("").options(options).into(),
        stream: true,
    };
    let mut refused = connection.handler.0.check(&kind).into_iter();
    let refused = refused.find(|refused| refused.option == "service_tier")?;
    let model = &connection.spec.display_name;
    Some(format!("Fast mode is off for {model}: {}.", refused.reason))
}

fn fast(
    In(args): In<CommandArgs>,
    agents: Query<(Option<&Connection>, Has<Fast>, Has<ActiveTurn>)>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let agent = args.agent;
    let Ok((connection, is, busy)) = agents.get(agent) else {
        return;
    };
    let on = match args.args.trim() {
        "" => !is,
        "on" => true,
        "off" => false,
        other => {
            let why = format!("/fast takes on or off, not `{other}`.");
            notices.write(Notice::error(agent, why));
            return;
        }
    };
    if busy {
        notices.write(Notice::turn_running(agent));
    } else if let Some(why) = connection.filter(|_| on).and_then(refusal) {
        notices.write(Notice::error(agent, why));
    } else if on {
        commands.entity(agent).insert(Fast);
        notices.write(Notice::info(agent, "Fast mode: on."));
    } else {
        commands.entity(agent).remove::<Fast>();
        notices.write(Notice::info(agent, "Fast mode: off."));
    }
}

/// Ends the fast mode of an agent given a model without it.
fn end_where_refused(
    given: On<Insert<(Connection, Fast)>>,
    agents: Query<&Connection, With<Fast>>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    if let Some(why) = agents.get(given.entity).ok().and_then(refusal) {
        commands.entity(given.entity).remove::<Fast>();
        notices.write(Notice::warn(given.entity, why));
    }
}

/// Asks for it in each model call of a fast agent's turns, unless the model
/// this call goes to, such as a fallback, refuses it.
fn ask(
    mut calls: Query<(&mut ModelRequest, &Adapted, &ForAgent), (Added<Admitted>, With<TurnCall>)>,
    fast: Query<(), With<Fast>>,
) {
    for (mut call, to, of) in &mut calls {
        if fast.contains(of.0) && refusal(&to.0).is_none() {
            call.request_mut().options.service_tier = Some(ServiceTier::Priority);
        }
    }
}

/// Where fast mode shows, after the model and its reasoning.
#[cfg(feature = "tui")]
const ITEM: rig_tui::StatusItem = rig_tui::StatusItem::new("fast", rig_tui::Side::Left, 42, 13);

#[cfg(feature = "tui")]
fn show(
    on: Query<Entity, Added<Fast>>,
    mut off: RemovedComponents<Fast>,
    mut items: Query<&mut rig_tui::StatusItems>,
) {
    // One turned off and on again in a frame is on.
    let off = off.read().map(|agent| (agent, ""));
    for (agent, text) in off.chain(on.iter().map(|agent| (agent, "fast"))) {
        if let Ok(mut items) = items.get_mut(agent) {
            items.show(ITEM.says(text, rig_tui::Tone::Yellow));
        }
    }
}

#[cfg(test)]
mod tests;
