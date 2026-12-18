//! A client rebuild belongs to the window's launcher, never a session owner.
use super::{Client, plugin::NativeClient};
use bevy::prelude::*;
use rig_basics::reload::{CancelReload, FrontReload, ReloadStatus};
use rig_harness::prelude::{Exit, ExitReason, Notice};

pub(super) fn install(app: &mut App) {
    if handoff::expected() {
        app.add_systems(PreStartup, restore).add_systems(
            PreUpdate,
            restore_editor
                .before(crate::input::translate_window_input)
                .run_if(resource_exists::<Returning>),
        );
    }
    app.add_systems(
        PostUpdate,
        (control, cutover)
            .chain()
            .after(super::plugin::sync_editor)
            .run_if(resource_exists::<FrontReload>),
    );
}

impl Client {
    pub(super) fn pin_developer(&mut self) {
        let target = self.focused_agent().and_then(|r| {
            let slot = self.slot(&r.session)?;
            let source = std::path::PathBuf::from(std::env::var_os("RIG_SOURCE")?)
                .canonicalize()
                .ok()?;
            if slot.is_remote()
                || slot.stale.is_some()
                || slot.info.project.canonicalize().ok()? != source
            {
                return None;
            }
            slot.agent(&r.agent)?;
            Some((r, slot.incarnation.clone()?))
        });
        if let Some((r, incarnation)) = target {
            self.notes
                .push(format!("reports → {} @ {}", r.agent, r.session));
            self.dev_target = Some(r);
            self.dev_incarnation = Some(incarnation);
        } else {
            self.dev_target = None;
            self.dev_incarnation = None;
            self.notes
                .push("Select a local development agent in RIG_SOURCE first".into());
        }
    }
}

fn control(
    mut client: ResMut<NativeClient>,
    front: Res<FrontReload>,
    mut status: ResMut<ReloadStatus>,
    mut commands: Commands,
    mut notices: MessageReader<Notice>,
    mut failure: Local<Option<String>>,
) {
    // Read every frame, so a failed build is explained by the app's last
    // error, not by whichever notice happened to come last.
    if let Some(notice) = notices
        .read()
        .filter(|n| n.agent.is_none() && matches!(n.level, rig_ecs::prelude::NoticeLevel::Error))
        .last()
    {
        *failure = Some(notice.text.clone());
    }
    if let Some(start) = client.reload.take() {
        if start {
            *failure = None;
            match status.ask_front(&front) {
                Ok(()) => client.notes.push("Rebuilding window…".into()),
                Err(why) => client.notes.push(why.into()),
            }
        } else if *status == ReloadStatus::Ready {
            // The shared cancel has nothing to cancel once the build is
            // staged; here the window still holds the exit.
            *status = ReloadStatus::Idle;
            client
                .notes
                .push("Reload cancelled; this build keeps running".into());
        } else {
            commands.trigger(CancelReload);
            client.notes.push("Cancelling rebuild".into());
        }
    }
    if status.is_changed() {
        match &*status {
            ReloadStatus::Building { latest: Some(line) } => super::push_bounded(
                &mut client.notes,
                format!("Rebuilding: {line}"),
                super::KEEP_NOTES,
            ),
            ReloadStatus::Failed => client.notes.push(
                failure
                    .take()
                    .unwrap_or_else(|| "Build failed; still running".into()),
            ),
            _ => {}
        }
    }
}

fn cutover(
    mut client: ResMut<NativeClient>,
    mut status: ResMut<ReloadStatus>,
    ui: Res<ClientUi>,
    attacher: Res<Attacher>,
    voice: Res<VoiceBridge>,
    editor: Query<&Editor, With<MainEditor>>,
    pending: Res<crate::report::Pending>,
    mut commands: Commands,
) {
    if *status != ReloadStatus::Ready {
        return;
    }
    // Whatever holds the cutover back says so: the build stays staged and
    // the reload goes on by itself once it clears, or is cancelled.
    let waiting = if attacher.pending != 0 || !client.jobs.is_empty() {
        Some("a session is still attaching")
    } else if !client.voice.is_empty() || !ui.deferred.is_empty() {
        Some("an action is still running")
    } else if client.report.is_some() || pending.busy() {
        Some("a report is still being sent")
    } else if ui.picker.is_some() || ui.prompt.is_some() {
        Some("finish the prompt or picker first")
    } else {
        None
    };
    if let Some(why) = waiting {
        wait(&mut client, why);
        return;
    }
    let saved = match editor
        .single()
        .map_err(|_| "editor not ready")
        .and_then(|editor| Workspace::capture(&client, &ui, editor, &voice))
    {
        Ok(saved) => saved,
        // Nothing was asked of the launcher yet, so the build is not wasted.
        Err(why) => {
            wait(&mut client, why);
            return;
        }
    };
    // The launcher's answer is final for this build: stop, and say why.
    // An oversized workspace is refused whole; nothing is dropped to fit.
    if !saved.validate() {
        wait(&mut client, "workspace references are inconsistent");
        return;
    }
    let result = serde_json::to_vec(&saved)
        .map_err(|_| "cannot encode workspace".to_owned())
        .and_then(|bytes| {
            if bytes.len() > handoff::MAX_BYTES {
                return Err(format!(
                    "workspace is {} bytes, over the {} the launcher keeps; nothing was dropped",
                    bytes.len(),
                    handoff::MAX_BYTES
                ));
            }
            handoff::send(&bytes).map_err(|_| {
                "launcher cannot keep workspace (requires updated launcher)".to_owned()
            })
        });
    *status = ReloadStatus::Idle;
    match result {
        Ok(()) => commands.trigger(Exit(ExitReason::Reload)),
        Err(why) => client.notes.push(format!("Reload stopped: {why}")),
    }
}

/// Says once why a staged reload waits, without touching the client on the
/// frames that have nothing new to say.
fn wait(client: &mut ResMut<NativeClient>, why: &str) {
    let note = format!("Reload ready: {why} (:client:reload cancel gives up)");
    if client.notes.last() != Some(&note) {
        super::push_bounded(&mut client.notes, note, super::KEEP_NOTES);
    }
}
use super::{
    Mode, Request, Slot, VoiceOp,
    draft::{Drafts, Recipient},
    link::{Checkpoint, Connection, SessionInfo},
    panes::{Buffer, Panes},
    plugin::{Attacher, ClientUi},
};
use crate::voice::VoiceBridge;
use rig_harness::harness_protocol::handoff;
use rig_tui::{Editor, MainEditor};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Attachment {
    info: SessionInfo,
    incarnation: Option<String>,
    link: Checkpoint,
    // Keep the overview's row identities until fresh projections arrive.
    roster: Vec<rig_session_protocol::Agent>,
    omitted: usize,
}

#[derive(Serialize, Deserialize)]
struct Workspace {
    version: u8,
    attachments: Vec<Attachment>,
    active: usize,
    panes: Option<Panes>,
    drafts: Drafts,
    requests: Vec<Request>,
    mode: Mode,
    developer: Option<(Recipient, String)>,
    bound: Option<(u64, u64)>,
    cursor: usize,
    history: std::collections::BTreeMap<u64, (Vec<String>, Vec<String>)>,
    provider: Option<rig_native_voice::VoiceProviderKind>,
    listening: bool,
}

impl Workspace {
    fn capture(
        client: &Client,
        ui: &ClientUi,
        editor: &Editor,
        voice: &VoiceBridge,
    ) -> Result<Self, &'static str> {
        let mut attachments = Vec::new();
        for slot in &client.slots {
            let link = slot
                .link
                .checkpoint()
                .ok_or("this connection cannot be handed off")?;
            let roster = slot
                .state
                .iter()
                .flat_map(|s| &s.agents)
                .map(|a| rig_session_protocol::Agent {
                    id: a.id.clone(),
                    name: a.name.clone(),
                    parent: a.parent.clone(),
                    main: a.main,
                    working: false,
                    turn: None,
                    model: None,
                    queued: Vec::new(),
                    items: Vec::new(),
                    earlier: 0,
                    live: None,
                })
                .collect();
            attachments.push(Attachment {
                info: slot.info.clone(),
                incarnation: slot.incarnation.clone(),
                link,
                roster,
                omitted: slot.state.as_ref().map_or(0, |s| s.agents_omitted),
            });
        }
        let text = ui
            .bound
            .and_then(|(id, rev)| client.drafts.get(id).filter(|d| d.revision == rev))
            .map_or("", |d| d.text.as_str());
        if text != editor.text() {
            return Err("editor has unsaved changes");
        }
        Ok(Self {
            version: 1,
            attachments,
            active: client.active,
            panes: client.panes.clone(),
            drafts: client.drafts.clone(),
            requests: client.requests.clone(),
            mode: client.mode,
            developer: client
                .dev_target
                .clone()
                .zip(client.dev_incarnation.clone()),
            bound: ui.bound,
            cursor: editor.cursor(),
            history: ui.history.clone(),
            provider: voice.desired_provider.or(voice.status().active_provider),
            listening: voice.status().mic_mode == rig_native_voice::MicMode::HandsFree,
        })
    }

    fn validate(&self) -> bool {
        // Detaching a session drops its pin, drafts, requests and panes, so
        // each of those names an attached session or the bytes are damaged.
        let attached = |session: &str| self.attachments.iter().any(|a| a.info.id == session);
        self.version == 1
            && self.drafts.valid_ids()
            && self
                .developer
                .as_ref()
                .is_none_or(|(to, _)| attached(&to.session))
            && self.drafts.iter().all(|d| attached(&d.recipient.session))
            && self.requests.iter().all(|r| attached(&r.session))
            && self.panes.as_ref().is_none_or(|p| {
                p.panes().iter().all(|pane| match &pane.buffer {
                    Buffer::Transcript { session, .. } | Buffer::Desktop { session, .. } => {
                        attached(session)
                    }
                    Buffer::Draft(_) | Buffer::Sessions => true,
                })
            })
            && self.active < self.attachments.len().max(1)
            && self.attachments.iter().enumerate().all(|(i, a)| {
                a.info.id == a.link.session
                    && !self
                        .attachments
                        .iter()
                        .take(i)
                        .any(|b| a.info.id == b.info.id)
            })
            && self.bound.is_none_or(|(id, rev)| {
                self.drafts
                    .get(id)
                    .is_some_and(|d| d.revision == rev && d.text.is_char_boundary(self.cursor))
            })
            && self.panes.as_ref().is_none_or(|p| p.focused().is_some())
    }
}

#[derive(Resource)]
struct Returning {
    bound: Option<(u64, u64)>,
    cursor: usize,
}

fn restore(
    mut commands: Commands,
    mut client: ResMut<NativeClient>,
    mut ui: ResMut<ClientUi>,
    mut voice: ResMut<VoiceBridge>,
    wake: Option<Res<rig_ecs::tasks::Wake>>,
    mut exits: MessageWriter<AppExit>,
) {
    let result = handoff::receive()
        .ok()
        .flatten()
        .and_then(|bytes| serde_json::from_slice::<Workspace>(&bytes).ok())
        .filter(Workspace::validate);
    let Some(saved) = result else {
        exits.write(AppExit::error());
        return;
    };
    let mut slots = Vec::new();
    for a in saved.attachments {
        let Ok(link) = Connection::resume(a.link, super::plugin::waker(wake.as_deref())) else {
            exits.write(AppExit::error());
            return;
        };
        slots.push(Slot {
            info: a.info,
            link: Box::new(link),
            incarnation: a.incarnation,
            seq: 0,
            state: Some(rig_session_protocol::State {
                agents: a.roster,
                agents_omitted: a.omitted,
                ..default()
            }),
            stale: Some("reconnecting".into()),
            relayed: None,
        });
    }
    client.slots = slots;
    client.active = saved.active;
    client.overview_offered = client.slots.len() > 1;
    client.panes = saved.panes;
    client.drafts = saved.drafts;
    client.requests = saved.requests;
    client.mode = saved.mode;
    (client.dev_target, client.dev_incarnation) = saved.developer.unzip();
    ui.history = saved.history;
    voice.desired_provider = saved.provider;
    // Listening is restored only on a provider the user chose; without one
    // the window comes back muted, and says so.
    let muted = saved.listening && saved.provider.is_none();
    if saved.listening && saved.provider.is_some() {
        client.voice.push(VoiceOp::Toggle)
    }
    commands.insert_resource(Returning {
        bound: saved.bound,
        cursor: saved.cursor,
    });
    client.notes.push(
        if muted {
            "Workspace restored; voice is off (no provider was chosen)"
        } else {
            "Workspace restored"
        }
        .into(),
    );
}

fn restore_editor(
    saved: Res<Returning>,
    client: Res<NativeClient>,
    mut ui: ResMut<ClientUi>,
    mut editor: Query<&mut Editor, With<MainEditor>>,
    mut commands: Commands,
) {
    let Ok(mut editor) = editor.single_mut() else {
        return;
    };
    if let Some((id, rev)) = saved.bound
        && let Some(draft) = client.drafts.get(id)
    {
        editor.set(draft.text.clone());
        editor.set_cursor(saved.cursor);
        ui.bound = Some((id, rev));
    }
    commands.remove_resource::<Returning>();
}

#[cfg(test)]
mod tests;
