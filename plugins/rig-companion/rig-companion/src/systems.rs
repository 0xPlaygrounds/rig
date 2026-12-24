//! The plugin's systems: what guards a reply, gates a call, trims old screenshots, follows the
//! children and carries out `/companion`.

use std::collections::HashMap;
use std::path::PathBuf;

use bevy_ecs::prelude::*;
use rig_basics::approval::{ApprovalPlugin, Approved, NeedsApproval};
use rig_companion_proto::hud::{DecisionSource, HudToPlugin, Mode};
use rig_companion_proto::seat::{DisarmReason, PhysicalKind, SeatEvent, Takeover, TakeoverSource};
use rig_harness::prelude::*;
use rig_harness::rig_core::conversation::Conversation as History;
use rig_harness::rig_core::message::{Message as ChatMessage, ToolResultContent};

use crate::args::{ActArgs, ModeArgs};
use crate::confirm::{self, Confirm};
use crate::host::{CloseOnDrop, Host, HostEvent, Launch, Program, now_ms};
use crate::mode::{Companion, DriveIdle, SavedMode, named};
use crate::policy::{Vet, is_stale};
use crate::project::{self, Shown};
use crate::settings::{CompanionSettings, PrivacySettings};
use crate::tools::{self, Ancestors, Desk, Memory, args_of};
use crate::voice::{self, Voice};
use crate::{ACT_TOOL, DRAW_TOOL, MODE_TOOL, OBSERVE_TOOL, PLUGIN};

/// One pointer or key action a reply, and no detaching: in [`PrepareSystems::Compose`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompanionGuardSystems;

/// Older screenshots leave what the model is sent: in [`PrepareSystems::Edit`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompanionElideSystems;

/// The mode ladder, the policy and the approvals: in [`Stage::Gate`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompanionGateSystems;

pub(crate) fn build(app: &mut App) {
    rig_harness::load::<ApprovalPlugin>(app, "rig-basics", "");
    app.ensure_plugin(rig_harness::clock::ClockPlugin)
        .add_setting::<CompanionSettings>("companion")
        .add_setting::<PrivacySettings>("privacy")
        .register_type::<SavedMode>()
        .init_resource::<SavedMode>()
        .init_resource::<Companion>()
        .init_resource::<Memory>()
        .init_resource::<Ancestors>()
        .init_resource::<Confirm>()
        .init_resource::<Shown>()
        .configure_sets(
            AgentPass,
            (
                CompanionGuardSystems.in_set(PrepareSystems::Compose),
                CompanionElideSystems.in_set(PrepareSystems::Edit),
                CompanionGateSystems.in_set(Stage::Gate),
            ),
        )
        .add_command(
            "companion",
            "The desktop companion: status, stop, pause, or a mode (guide, background, drive)",
            command,
        )
        .add_systems(
            AgentPass,
            (
                guard.in_set(CompanionGuardSystems),
                // Touches only this plugin's own images, so it commutes with other edits.
                elide
                    .in_set(CompanionElideSystems)
                    .ambiguous_with(PrepareSystems::Edit),
                gate.in_set(CompanionGateSystems),
            ),
        );
    // Handing over the pointer, or the applications, is for the person's own hands.
    let world = app.world_mut();
    let mut names = world.query_filtered::<(Entity, &Name), With<SlashCommand>>();
    let command = names.iter(world).find(|(_, name)| name.as_str() == "/companion").map(|(entity, _)| entity);
    if let Some(command) = command {
        world.entity_mut(command).insert(PhysicalOnly(raises));
    }
    let front = PhysicalFront::claim(app, Surface::Overlay);
    app.insert_resource(confirm::Overlay(front));
    tools::add(app);
    voice::add(app);
}

/// Whether these arguments of `/companion` name a mode above `guide`.
fn raises(args: &str) -> bool {
    args.split_whitespace().any(|word| named(word).is_some_and(|mode| mode > Mode::Guide))
}

/// Why nothing may start here, if so: only a person sitting at a Wayland desktop has one to
/// share.
fn unavailable(world: &World) -> Option<String> {
    let set = |key: &str| std::env::var_os(key).is_some_and(|value| !value.is_empty());
    if !world.resource::<CompanionSettings>().enabled {
        return Some("`enabled` is false under [companion]".to_owned());
    }
    if world.contains_resource::<Launch>() {
        return None;
    }
    if !world.get_resource::<Invoked>().is_some_and(Invoked::interactive) {
        return Some("nobody sits at this terminal".to_owned());
    }
    if set("SSH_CONNECTION") || set("SSH_TTY") {
        return Some("this is an SSH session".to_owned());
    }
    if !set("WAYLAND_DISPLAY") {
        return Some("there is no Wayland display".to_owned());
    }
    None
}

/// The binary `name`: the one the settings give, beside this one, or on `PATH`.
fn find(given: Option<&PathBuf>, name: &str) -> Option<PathBuf> {
    if let Some(path) = given {
        return Some(path.clone());
    }
    let beside = std::env::current_exe().ok()?.parent().map(PathBuf::from);
    let path = std::env::var_os("PATH").unwrap_or_default();
    beside
        .into_iter()
        .chain(std::env::split_paths(&path))
        .map(|dir| dir.join(name))
        .find(|path| path.is_file())
}

pub(crate) fn finish(app: &mut App) {
    if let Some(why) = unavailable(app.world()) {
        let world = app.world_mut();
        let tools: Vec<Entity> = world
            .query::<(Entity, &ToolDef)>()
            .iter(world)
            .filter(|(_, def)| {
                [MODE_TOOL, OBSERVE_TOOL, DRAW_TOOL, ACT_TOOL].contains(&def.0.name.as_str())
            })
            .map(|(entity, _)| entity)
            .collect();
        // Not offered to the model at all.
        for tool in tools {
            world.entity_mut(tool).insert(Disabled);
        }
        voice::withdraw(world);
        world.resource_mut::<Companion>().disabled = Some(why);
        return;
    }
    let world = app.world_mut();
    let launch = world.remove_resource::<Launch>().unwrap_or_else(|| {
        let settings = world.resource::<CompanionSettings>();
        let program = |given: &Option<PathBuf>, name: &str, args: &[&str]| {
            find(given.as_ref(), name).map(|path| Program {
                path,
                args: args.iter().map(Into::into).collect(),
            })
        };
        Launch {
            hud: program(&settings.hud_bin, "rig-companion-hud", &[]),
            // The one place that offers the seat a person's desktop.
            seat: program(&settings.seat_bin, "rig-companion-seat", &["--live"]),
            env: Vec::new(),
        }
    });
    let wake = world.get_resource_or_init::<Wake>().clone();
    let emergency = world.get_resource_or_init::<EmergencyStop>().clone();
    let host = Host::new(launch, crate::host::nonce(), wake, emergency);
    world.insert_resource(CloseOnDrop(host.clone()));
    world.insert_resource(host);
    app.add_observer(confirm::disarm_for_question)
        .add_observer(project::turn_ended)
        .add_observer(idle)
        .add_systems(Startup, (restore_mode, |host: Res<Host>| host.start()))
        .add_systems(
            Update,
            follow.before(rig_harness::rig_ecs::stage::AgentLoop),
        )
        .add_systems(PreUpdate, voice::renew_lease)
        .add_systems(PostUpdate, (confirm::present, project::project, project::transcripts).chain())
        .add_systems(
            Last,
            (|host: Res<Host>| host.close())
                .in_set(OnAppExitSystems)
                .run_if(on_message::<AppExit>),
        );
    #[cfg(feature = "tui")]
    if app.world().contains_resource::<rig_tui::AppStatus>() {
        app.add_systems(
            PostUpdate,
            project::status_line.in_set(rig_tui::StatusSystems::Show),
        );
    }
}

/// The mode the session was left in, else the setting's; Drive never comes back by itself.
fn restore_mode(
    settings: Res<CompanionSettings>,
    host: Res<Host>,
    mut saved: ResMut<SavedMode>,
    mut companion: ResMut<Companion>,
) {
    let mode = named(&saved.0).unwrap_or(settings.mode).min(Mode::Background);
    companion.set(mode, None, DisarmReason::ModeLowered, Some(&host), &mut saved);
}

/// Refuses every `desktop_act` of a reply but its first, unless all of them only name
/// elements, and keeps approvals from being detached from the reply that asked.
fn guard(
    all: Query<(&ForAgent, &InReply, &ToolRequest, Has<Started>), ToolCalls>,
    mut new: Query<
        (Entity, Option<&ForAgent>, Option<&InReply>, &ToolRequest, &mut Decision),
        (Added<Admitted>, ToolCalls),
    >,
    mut commands: Commands,
) {
    let is = |request: &ToolRequest, tool: &str| request.call.function.name.as_str() == tool;
    let on_element = |request: &ToolRequest| {
        args_of::<ActArgs>(request)
            .and_then(|args| args.action().ok())
            .is_some_and(|action| action.is_element_only())
    };
    // Per reply: its first act, a started one before others in its slot, and whether all of
    // them name elements.
    let mut replies = HashMap::new();
    for (agent, place, request, started) in &all {
        if is(request, ACT_TOOL) {
            let at = place.at();
            let candidate = (at.index, !started);
            let reply = replies
                .entry((agent.0, at.reply))
                .or_insert((candidate, true));
            reply.0 = reply.0.min(candidate);
            reply.1 &= on_element(request);
        }
    }
    for (call, agent, place, request, mut decision) in &mut new {
        let acts = is(request, ACT_TOOL);
        if acts || is(request, MODE_TOOL) {
            commands.entity(call).insert(Foreground);
        }
        let (Some(agent), Some(place), true) = (agent, place, acts) else {
            continue;
        };
        let at = place.at();
        if let Some(&(first, elements)) = replies.get(&(agent.0, at.reply))
            && !elements
            && first != (at.index, true)
        {
            decision.decide(
                Decider::plugin(PLUGIN),
                Outcome::refused(
                    "only one `desktop_act` is allowed per reply unless all name elements: read its \
                     answer first, then act on the new observation",
                ),
            );
        }
    }
}

/// Decides early what cannot run, and asks for what needs the person. The observers decide
/// again: approving a call starts it without coming back here.
fn gate(
    mut calls: Query<
        (Entity, &ForAgent, &ToolRequest, Has<Detached>, &mut Decision),
        (ReadyToStart, ToolCalls, Without<Approved>),
    >,
    desk: Desk,
    mut commands: Commands,
) {
    for (call, &ForAgent(agent), request, detached, mut decision) in &mut calls {
        if decision.is_decided() {
            continue;
        }
        let vetted = match request.call.function.name.as_str() {
            MODE_TOOL => args_of::<ModeArgs>(request)
                .and_then(|args| args.mode)
                .map(|mode| desk.companion.vet(mode.into(), agent, &desk.settings)),
            ACT_TOOL => args_of::<ActArgs>(request).map(|args| {
                let (vetted, planned) = desk.plan(agent, &args);
                match planned {
                    _ if detached => {
                        Vet::Refuse("the conversation moved on; look again and act anew".to_owned())
                    }
                    Some(planned) if is_stale(&planned.seen.stamp, now_ms()) => {
                        Vet::Refuse(format!("the observation is over 30 s old; call `{OBSERVE_TOOL}` again"))
                    }
                    _ => vetted,
                }
            }),
            _ => None,
        };
        match vetted {
            Some(Vet::Refuse(why)) => {
                decision.decide(Decider::plugin(PLUGIN), Outcome::refused(why));
            }
            Some(Vet::Ask(why)) => {
                commands.entity(call).queue(NeedsApproval::add(PLUGIN, why));
            }
            Some(Vet::Go) | None => {}
        }
    }
}

fn elide(
    settings: Res<CompanionSettings>,
    mut requests: Query<&mut ModelRequest, Added<Admitted>>,
) {
    for mut request in &mut requests {
        if let Some(history) = request.history.as_mut() {
            elide_screenshots(history, settings.keep_screenshots.max(1));
        }
    }
}

/// Replaces all but the newest `keep` images of `screen_observe` and `desktop_act` with a line
/// of text. Entries keep their ids and order; other tools' images stay.
pub fn elide_screenshots(history: &mut History, keep: usize) {
    let mut entries: Option<Vec<Entry>> = None;
    let mut left = keep;
    for (index, message) in history.messages().iter().enumerate().rev() {
        let ChatMessage::User { content } = message.as_ref() else {
            continue;
        };
        for (block, item) in content.iter().enumerate().rev() {
            let UserContent::ToolResult(result) = item else {
                continue;
            };
            if ![OBSERVE_TOOL, ACT_TOOL].contains(&result.name.as_str()) {
                continue;
            }
            for (at, part) in result.content.iter().enumerate().rev() {
                if !matches!(part, ToolResultContent::Image(_)) {
                    continue;
                }
                if left > 0 {
                    left -= 1;
                    continue;
                }
                let entries = entries.get_or_insert_with(|| {
                    (0..history.messages().len())
                        .filter_map(|i| history.entry(i))
                        .collect()
                });
                if let Some(entry) = entries.get_mut(index)
                    && let ChatMessage::User { content } = std::sync::Arc::make_mut(&mut entry.message)
                    && let Some(UserContent::ToolResult(result)) = content.get_mut(block)
                    && let Some(image) = result.content.get_mut(at)
                {
                    *image = ToolResultContent::text("[earlier screenshot omitted to save context]");
                }
            }
        }
    }
    if let Some(entries) = entries {
        history.set_entries(entries, Author::plugin(PLUGIN));
    }
}

/// Stops the agent `shown`, the one that drives and any that acts on the desktop.
fn stop_agents(
    companion: &Companion,
    shown: Option<Entity>,
    acting: &Query<(&ForAgent, &ToolRequest), (ToolCalls, Without<Settled>)>,
    agents: &Query<(), With<Agent>>,
    commands: &mut Commands,
) {
    let mut agents: Vec<Entity> = shown.into_iter().chain(companion.driver()).filter(|agent| agents.contains(*agent)).collect();
    agents.extend(
        acting
            .iter()
            .filter(|(_, request)| request.call.function.name.as_str() == ACT_TOOL)
            .map(|(of, _)| of.0),
    );
    agents.sort_unstable();
    agents.dedup();
    for agent in agents {
        commands.trigger(StopTurn::new(agent));
    }
}

/// Takes in what the children said since the last frame.
fn follow(
    host: Res<Host>,
    shown_agent: Option<Res<ShownAgent>>,
    main: MainAgentQuery,
    turns: Query<(), With<ActiveTurn>>,
    acting: Query<(&ForAgent, &ToolRequest), (ToolCalls, Without<Settled>)>,
    (memory, agents): (Res<Memory>, Query<(), With<Agent>>),
    (overlay, mut voice): (Res<confirm::Overlay>, Voice),
    mut companion: ResMut<Companion>,
    mut saved: ResMut<SavedMode>,
    mut confirm: ResMut<Confirm>,
    mut shown: ResMut<Shown>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let looked_at = shown_agent
        .and_then(|shown| shown.0)
        .or_else(|| main_agent(&main));
    for event in host.take_events() {
        match event {
            HostEvent::HudReady => {
                companion.overlay = true;
                shown.forget();
                confirm.forget();
            }
            HostEvent::HudGone(why) => {
                host.seat().heard_stop();
                companion.overlay = false;
                voice.end_lease();
                confirm.forget();
                if companion.end_drive(DisarmReason::ModeLowered, Some(&host), &mut saved) {
                    notices.write(Notice::warn(None, "Drive ended: its Stop left the screen with the overlay."));
                }
                notices.write(Notice::warn(None, format!("The companion overlay is off: {why}.")));
            }
            HostEvent::Hud(HudToPlugin::UserStop { .. }) => {
                host.seat().heard_stop();
                stop_agents(&companion, looked_at, &acting, &agents, &mut commands);
                companion.stop(DisarmReason::UserStop, Some(&host), &mut saved);
                voice.stop(&mut commands);
            }
            HostEvent::Hud(HudToPlugin::UserTogglePause { .. }) => {
                host.seat().heard_stop();
                companion.paused = !companion.paused;
            }
            HostEvent::Hud(HudToPlugin::ConfirmShown { review_id, nonce, .. }) => {
                confirm.shown(&review_id, &nonce);
            }
            HostEvent::Hud(HudToPlugin::ConfirmDecision { review_id, source: DecisionSource::Timeout, .. }) => {
                if let Some(message) = confirm.expire(&review_id) {
                    host.hud().send(message);
                }
            }
            HostEvent::Hud(HudToPlugin::ConfirmDecision { review_id, nonce, approved, input_at_ms, .. }) => {
                if let Some(decided) = confirm.decided(&review_id, nonce, approved, input_at_ms) {
                    confirm::answer(&overlay, &mut commands, decided);
                }
            }
            HostEvent::Hud(_) => {}
            HostEvent::Seat(SeatEvent::Ready { takeover, .. }) => {
                companion.takeover = takeover;
                if takeover == Takeover::None
                    && companion.end_drive(DisarmReason::Takeover, Some(&host), &mut saved)
                {
                    notices.write(Notice::warn(None, "Drive ended: nothing can hear you take over any more."));
                }
            }
            HostEvent::Seat(SeatEvent::PhysicalInput { at_ms, kind }) => {
                if kind == PhysicalKind::LeftButtonPress {
                    confirm.pressed(at_ms);
                }
                // Physical input during an active Drive turn (including between acts / post-act
                // settle) takes over immediately, unless a Confirm card is open for the person to
                // click without cancelling it.
                // The voice operator has no turns: it may act at any moment.
                let driving_turn = companion
                    .driver()
                    .is_some_and(|driver| turns.contains(driver) || voice.is_operator(driver));
                if companion.mode() == Mode::Drive && driving_turn && !confirm.is_open() {
                    host.seat().heard_stop();
                    voice.stop(&mut commands);
                    stop_agents(&companion, None, &acting, &agents, &mut commands);
                    if companion.stop(DisarmReason::Takeover, Some(&host), &mut saved) {
                        notices.write(Notice::warn(
                            None,
                            "You took over: the companion is back in guide mode.",
                        ));
                    }
                }
            }
            HostEvent::Seat(SeatEvent::Takeover { source, .. }) => {
                host.seat().heard_stop();
                voice.stop(&mut commands);
                // Touching the machine stops whoever acts on it; Escape twice is a Stop, and
                // stops the agent the person looks at too.
                let looked_at = looked_at.filter(|_| source == TakeoverSource::EscapeDouble);
                stop_agents(&companion, looked_at, &acting, &agents, &mut commands);
                if companion.stop(DisarmReason::Takeover, Some(&host), &mut saved) {
                    notices.write(Notice::warn(None, "You took over: the companion is back in guide mode."));
                }
            }
            HostEvent::Seat(SeatEvent::Shortcut { id, pressed, .. }) => voice.shortcut(id, pressed),
            HostEvent::Seat(SeatEvent::HeldUnknown) => {
                notices.write(Notice::error(
                    None,
                    "The desktop seat lost track of a key or button it held and ended. Tap Shift, Ctrl, Alt and Super if input behaves oddly.",
                ));
            }
            HostEvent::Seat(_) => {}
            HostEvent::SeatGone(why) => {
                companion.takeover = Takeover::None;
                companion.end_drive(DisarmReason::Shutdown, Some(&host), &mut saved);
                memory.forget();
                notices.write(Notice::warn(None, format!("The desktop seat is off: {why}. `/reload` starts it again.")));
            }
        }
    }
    // A press may be reported before or after the click it proves.
    if let Some(decided) = confirm.prove(!host.seat().is_armed()) {
        confirm::answer(&overlay, &mut commands, decided);
    }
}

/// Drive ends when nobody drove for a while.
fn idle(
    due: On<Add<Due>>,
    timers: Query<(), With<DriveIdle>>,
    host: Res<Host>,
    mut companion: ResMut<Companion>,
    mut saved: ResMut<SavedMode>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    if !timers.contains(due.entity) {
        return;
    }
    commands.entity(due.entity).despawn();
    if companion.end_drive(DisarmReason::IdleTimeout, Some(&host), &mut saved) {
        notices.write(Notice::info(None, "Drive ended: it was idle."));
    }
}

/// `/companion [status|stop|pause|[mode] guide|background|drive]`. The person typed it, so it
/// asks nothing more.
fn command(
    In(args): In<CommandArgs>,
    host: Option<Res<Host>>,
    settings: Res<CompanionSettings>,
    acting: Query<(&ForAgent, &ToolRequest), (ToolCalls, Without<Settled>)>,
    agents: Query<(), With<Agent>>,
    mut voice: Voice,
    mut companion: ResMut<Companion>,
    mut saved: ResMut<SavedMode>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let agent = args.agent;
    let words: Vec<&str> = args.args.split_whitespace().collect();
    let host = host.as_deref();
    let notice = match words.as_slice() {
        [] | ["status" | "mode"] => {
            let line = |up: bool| if up { "running" } else { "not running" };
            let children = host.map_or_else(String::new, |host| {
                format!(" Overlay {}, seat {}.", line(host.hud().is_up()), line(host.seat().is_up()))
            });
            Notice::info(agent, companion.describe() + &children)
        }
        ["stop"] => {
            if let Some(host) = host {
                host.seat().disarm(DisarmReason::UserStop);
            }
            voice.stop(&mut commands);
            stop_agents(&companion, Some(agent), &acting, &agents, &mut commands);
            companion.stop(DisarmReason::UserStop, host, &mut saved);
            Notice::info(agent, companion.describe())
        }
        ["pause"] => {
            companion.paused = !companion.paused;
            if let Some(host) = host.filter(|_| companion.paused) {
                host.seat().disarm(DisarmReason::UserStop);
            }
            Notice::info(agent, companion.describe())
        }
        ["mode", word] | [word] if named(word).is_some() => {
            let to = named(word).unwrap_or_default();
            match companion.vet(to, agent, &settings) {
                Vet::Refuse(why) => Notice::error(agent, why),
                Vet::Go | Vet::Ask(_) => {
                    companion.set(to, Some(agent), DisarmReason::ModeLowered, host, &mut saved);
                    if to == Mode::Drive {
                        tools::restart_idle(&mut commands, &settings);
                    }
                    Notice::info(agent, companion.describe())
                }
            }
        }
        _ => Notice::error(
            agent,
            "/companion takes status, stop, pause, guide, background or drive",
        ),
    };
    notices.write(notice);
}
