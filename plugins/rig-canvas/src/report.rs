//! Reports the user explicitly sends about this window to the development
//! agent they pinned (`:client:report-to`), with `:client:report [--no-shot]
//! <description>`.
//!
//! A report is the user's description, structured facts about the window
//! that concern only the pinned session, and, unless `--no-shot`, a PNG of
//! this window's own render target. Nothing is sent without the command,
//! nothing goes anywhere but the pinned local agent of the owner run it was
//! pinned on, and the image is never written to disk: it is captured,
//! scaled to fit one protocol line and encoded in memory.
//!
//! A screenshot is refused, and the report not sent, while the window shows
//! anything outside the pinned session: another session's pane, the session
//! overview beside other sessions, a picker that is secret or not the
//! pinned session's own, or an open prompt. The user can rearrange the
//! window or send `--no-shot`. An owner that predates [`Op::Report`] refuses
//! the request, so the image is never silently dropped.

use std::time::{Duration, Instant};

use base64::Engine as _;
use bevy::prelude::*;
use bevy::render::view::window::screenshot::{Screenshot, ScreenshotCaptured};
use bevy::tasks::{AsyncComputeTaskPool, Task, block_on, futures_lite::future};
use rig_session_protocol::{Op, PNG, ReportImage};

use crate::client::Client;
use crate::client::draft::Recipient;
use crate::client::keys::ClientUi;
use crate::client::link::Outcome;
use crate::client::panes::Buffer;
use crate::client::picker::PickSource;
use crate::client::plugin::NativeClient;

/// The most bytes of a report's text, facts included.
const TEXT_BYTES: usize = 16 * 1024;
/// The most bytes of the encoded PNG: its base64 and the text stay within
/// one client line.
pub(crate) const IMAGE_BYTES: usize = 640 * 1024;
/// How long a requested screenshot may take before the report is dropped.
const CAPTURE_PATIENCE: Duration = Duration::from_secs(5);
/// The flag that sends the report without a screenshot.
const NO_SHOT: &str = "--no-shot";
/// How the image is labelled for the agent.
const LABEL: &str = "canvas window screenshot";

/// Adds report handling to the Canvas app.
pub(crate) fn install(app: &mut App) {
    app.init_resource::<Pending>()
        .add_systems(
            Update,
            (start, encoded)
                .chain()
                .run_if(not(resource_exists::<rig_harness::prelude::ExitReason>)),
        )
        .add_systems(Last, watch);
}

/// The one report being prepared.
#[derive(Resource, Default)]
pub(crate) struct Pending(Option<Preparing>);

impl Pending {
    /// Whether a report is being captured or encoded, which a reload
    /// should wait for.
    pub(crate) fn busy(&self) -> bool {
        self.0.is_some()
    }
}

struct Preparing {
    to: Recipient,
    incarnation: String,
    text: String,
    stage: Stage,
    /// The status note shown while capturing: another note on screen may
    /// be about another session.
    note: String,
    /// Why some frame since the request may not be sent, once one was.
    tainted: Option<String>,
}

enum Stage {
    Capturing(Entity, Instant),
    Encoding(Task<Result<Encoded, String>>),
}

/// A PNG that fits a report.
#[derive(Debug)]
pub(crate) struct Encoded {
    pub(crate) png: Vec<u8>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) scaled: bool,
}

/// What `:client:report` asked for.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Ask {
    pub(crate) description: String,
    pub(crate) shot: bool,
}

/// Parses `[--no-shot] <description>`.
pub(crate) fn parse(args: &str) -> Result<Ask, String> {
    let args = args.trim();
    let (shot, rest) = match args.strip_prefix(NO_SHOT) {
        Some(rest) if rest.is_empty() || rest.starts_with(char::is_whitespace) => {
            (false, rest.trim())
        }
        _ => (true, args),
    };
    if rest.is_empty() {
        return Err(format!("usage: :client:report [{NO_SHOT}] <description>"));
    }
    Ok(Ask {
        description: rest.to_owned(),
        shot,
    })
}

/// The pinned agent and owner run, still attached, local and current.
pub(crate) fn target(client: &Client) -> Result<(Recipient, String), String> {
    let pin = "pin a local development agent first with :client:report-to";
    let to = client.dev_target.clone().ok_or(pin)?;
    let pinned = client.dev_incarnation.clone().ok_or(pin)?;
    let slot = client
        .slot(&to.session)
        .ok_or("the pinned development session is gone; pin it again")?;
    if slot.is_remote() {
        return Err("the pinned development agent is not local".to_owned());
    }
    if let Some(why) = &slot.stale {
        return Err(format!("the pinned development session is stale: {why}"));
    }
    if slot.incarnation.as_deref() != Some(pinned.as_str()) {
        return Err("the development owner restarted since it was pinned; pin it again".to_owned());
    }
    if slot.agent(&to.agent).is_none() {
        return Err("the pinned development agent is gone; pin it again".to_owned());
    }
    Ok((to, pinned))
}

/// Why the window may not be captured for `to`'s session, if it may not.
pub(crate) fn shot_refusal(client: &Client, ui: &ClientUi, to: &Recipient) -> Option<String> {
    if ui.prompt.is_some() {
        return Some("a prompt is open".to_owned());
    }
    if let Some((id, _)) = ui.bound
        && client
            .drafts
            .get(id)
            .is_none_or(|draft| draft.recipient.session != to.session)
    {
        return Some("the editor holds a draft to another session".to_owned());
    }
    if let Some(picker) = &ui.picker {
        let own = matches!(&picker.source,
            PickSource::Owner { session, .. } if *session == to.session);
        if picker.secret {
            return Some("a secret question is open".to_owned());
        }
        if !own {
            return Some("a picker outside the pinned session is open".to_owned());
        }
    }
    let alone = client.slots().iter().all(|slot| slot.info.id == to.session);
    let panes = client.panes.as_ref().map_or(&[][..], |panes| panes.panes());
    if panes.is_empty() {
        return Some("no active workspace".into());
    }
    for pane in panes {
        let related = match &pane.buffer {
            Buffer::Transcript { session, .. } | Buffer::Desktop { session, .. } => {
                *session == to.session
            }
            Buffer::Draft(id) => client
                .drafts
                .get(*id)
                .is_some_and(|draft| draft.recipient.session == to.session),
            Buffer::Sessions => alone,
        };
        if !related {
            return Some("a pane shows another session".to_owned());
        }
    }
    None
}

/// The report's text: the description and the window's facts about the
/// pinned session only, within [`TEXT_BYTES`].
pub(crate) fn compose(client: &Client, ui: &ClientUi, to: &Recipient, ask: &Ask) -> String {
    let mut lines = vec![
        "[canvas report, sent explicitly by the user]".to_owned(),
        format!("description: {}", ask.description),
        format!(
            "build: rig-canvas {}, executable {}, RIG_SOURCE {}",
            env!("CARGO_PKG_VERSION"),
            std::env::current_exe()
                .map_or_else(|_| "unknown".to_owned(), |path| path.display().to_string()),
            std::env::var("RIG_SOURCE").unwrap_or_else(|_| "unset".to_owned()),
        ),
        format!("keyboard mode: {:?}", client.mode),
    ];
    let panes = client.panes.as_ref().map_or(&[][..], |panes| panes.panes());
    let focus = client.panes.as_ref().and_then(|panes| panes.focused());
    let shown = |buffer: &Buffer| describe(client, buffer, to);
    lines.push(format!(
        "panes: {} ({})",
        panes.len(),
        panes
            .iter()
            .map(|pane| shown(&pane.buffer))
            .collect::<Vec<_>>()
            .join(", ")
    ));
    lines.push(format!(
        "focused: {}",
        focus.map_or_else(|| "nothing".to_owned(), |pane| shown(&pane.buffer))
    ));
    lines.push(format!(
        "prompt: {}",
        if ui.prompt.is_some() {
            "open"
        } else {
            "closed"
        }
    ));
    lines.push(format!("picker: {}", picker(ui, to)));
    let requests: Vec<String> = client
        .requests
        .iter()
        .rev()
        .filter(|request| request.session == to.session)
        .take(3)
        .map(|request| format!("{} -> {}", request.summary, outcome(&request.outcome)))
        .collect();
    lines.push(format!(
        "recent requests to this session, newest first: {}",
        if requests.is_empty() {
            "none".to_owned()
        } else {
            requests.join("; ")
        }
    ));
    lines.push(format!(
        "screenshot: {}",
        if ask.shot {
            "attached, this window only"
        } else {
            "not requested"
        }
    ));
    cut(lines.join("\n"), TEXT_BYTES - 80)
}

/// A pane's buffer, named only when it is in the pinned session.
fn describe(client: &Client, buffer: &Buffer, to: &Recipient) -> String {
    let agent = |session: &str, agent: &str| {
        if session != to.session {
            return "another session".to_owned();
        }
        let name = client
            .slot(session)
            .and_then(|slot| slot.agent(agent))
            .map_or(agent, |found| found.name.as_str());
        let pinned = if agent == to.agent { ", pinned" } else { "" };
        format!("{name}{pinned}")
    };
    match buffer {
        Buffer::Transcript { session, agent: id } => {
            format!("transcript of {}", agent(session, id))
        }
        Buffer::Desktop { session, agent: id } => format!("desktop of {}", agent(session, id)),
        Buffer::Draft(id) => match client.drafts.get(*id) {
            Some(draft) if draft.recipient.session == to.session => {
                format!("draft to {}", agent(&to.session, &draft.recipient.agent))
            }
            _ => "draft to another session".to_owned(),
        },
        Buffer::Sessions => "session overview".to_owned(),
    }
}

/// The open picker, described only when it is the pinned session's own.
fn picker(ui: &ClientUi, to: &Recipient) -> String {
    let Some(picker) = &ui.picker else {
        return "none".to_owned();
    };
    match &picker.source {
        PickSource::Owner {
            session, revision, ..
        } if *session == to.session && !picker.secret => {
            format!("{:?} at revision {revision}", picker.title)
        }
        PickSource::Owner { .. } if picker.secret => "a secret question".to_owned(),
        PickSource::Owner { .. } => "another session's question".to_owned(),
        PickSource::Client => "a window picker".to_owned(),
    }
}

/// An outcome, its detail cut short.
fn outcome(outcome: &Outcome) -> String {
    match outcome {
        Outcome::Refused(why) => format!("refused: {}", cut(why.clone(), 200)),
        Outcome::Failed(why) => format!("failed: {}", cut(why.clone(), 200)),
        Outcome::Returned(_) => "returned".to_owned(),
        other => format!("{other:?}").to_lowercase(),
    }
}

/// `text` within `bytes`, on a character boundary.
fn cut(mut text: String, bytes: usize) -> String {
    if text.len() > bytes {
        let mut end = bytes.saturating_sub(3);
        while !text.is_char_boundary(end) {
            end = end.saturating_sub(1);
        }
        text.truncate(end);
        text.push_str("...");
    }
    text
}

/// `image` as a PNG within [`IMAGE_BYTES`], halving its size until it fits.
pub(crate) fn encode(image: image::RgbImage) -> Result<Encoded, String> {
    let mut image = image;
    let mut scaled = false;
    loop {
        let (width, height) = image.dimensions();
        if width == 0 || height == 0 {
            return Err("the window has no pixels".to_owned());
        }
        let mut png = Vec::new();
        image::DynamicImage::ImageRgb8(image.clone())
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .map_err(|err| format!("could not encode the screenshot: {err}"))?;
        if png.len() <= IMAGE_BYTES {
            return Ok(Encoded {
                png,
                width,
                height,
                scaled,
            });
        }
        if width < 64 || height < 64 {
            return Err("the screenshot does not fit a report".to_owned());
        }
        image = image::imageops::resize(
            &image,
            width / 2,
            height / 2,
            image::imageops::FilterType::Triangle,
        );
        scaled = true;
    }
}

/// The op that carries a report.
pub(crate) fn op(to: &Recipient, text: String, png: Option<&Encoded>) -> Op {
    let images = png
        .map(|encoded| ReportImage {
            label: LABEL.to_owned(),
            media_type: PNG.to_owned(),
            base64: base64::engine::general_purpose::STANDARD.encode(&encoded.png),
        })
        .into_iter()
        .collect();
    Op::Report {
        agent: to.agent.clone(),
        text,
        images,
    }
}

/// Sends `op` to `to` if it is still the pinned target of the same run.
fn send(client: &mut Client, to: &Recipient, incarnation: &str, op: Op) {
    let note = match target(client) {
        Ok((now, run)) if now == *to && run == incarnation => {
            match client.request(to, op, "report to development agent".to_owned()) {
                Ok(_) => "report sent to the pinned development agent".to_owned(),
                Err(err) => format!("report not sent: {err}"),
            }
        }
        Ok(_) => "report not sent: the development pin changed meanwhile".to_owned(),
        Err(why) => format!("report not sent: {why}"),
    };
    client.notes.push(note);
}

/// Takes a `:client:report` and sends it, or starts its screenshot.
fn start(
    mut commands: Commands,
    mut client: ResMut<NativeClient>,
    ui: Res<ClientUi>,
    mut pending: ResMut<Pending>,
) {
    if let Some(Preparing {
        stage: Stage::Capturing(_, since),
        ..
    }) = &pending.0
        && since.elapsed() > CAPTURE_PATIENCE
    {
        pending.0 = None;
        client
            .notes
            .push("report not sent: the window was not captured".to_owned());
    }
    let Some(args) = client.report.take() else {
        return;
    };
    if pending.0.is_some() {
        client
            .notes
            .push("report not sent: another report is being prepared".to_owned());
        return;
    }
    let prepared = parse(&args).and_then(|ask| {
        let (to, incarnation) = target(&client)?;
        if ask.shot
            && let Some(why) = shot_refusal(&client, &ui, &to)
        {
            return Err(format!(
                "screenshot refused, {why}; rearrange the window or use :client:report {NO_SHOT}"
            ));
        }
        let text = compose(&client, &ui, &to, &ask);
        Ok((ask.shot, to, incarnation, text))
    });
    match prepared {
        Err(why) => client.notes.push(format!("report not sent: {why}")),
        Ok((false, to, incarnation, text)) => {
            let op = op(&to, text, None);
            send(&mut client, &to, &incarnation, op);
        }
        Ok((true, to, incarnation, text)) => {
            let note = CAPTURING.to_owned();
            client.notes.push(note.clone());
            pending.0 = Some(Preparing {
                to,
                incarnation,
                text,
                stage: Stage::Capturing(
                    commands
                        .spawn(Screenshot::primary_window())
                        .observe(captured)
                        .id(),
                    Instant::now(),
                ),
                note,
                tainted: None,
            });
        }
    }
}

/// The status note while the window is captured.
const CAPTURING: &str = "capturing the window for the report";

/// Why the window as it is now may not be in `preparing`'s screenshot.
fn unclean(client: &Client, ui: &ClientUi, preparing: &Preparing) -> Option<String> {
    if client.notes.last() != Some(&preparing.note) {
        return Some("another status note showed".to_owned());
    }
    shot_refusal(client, ui, &preparing.to)
}

/// Checks every frame drawn while a capture is pending, after all of the
/// frame's changes: the frame captured may be any of them.
fn watch(client: Res<NativeClient>, ui: Res<ClientUi>, mut pending: ResMut<Pending>) {
    let Some(preparing) = &mut pending.0 else {
        return;
    };
    if matches!(preparing.stage, Stage::Capturing(..)) && preparing.tainted.is_none() {
        preparing.tainted = unclean(&client, &ui, preparing);
    }
}

/// Encodes a captured window off the frame, once the window still shows
/// only what may be sent.
fn captured(
    shot: On<ScreenshotCaptured>,
    mut client: ResMut<NativeClient>,
    ui: Res<ClientUi>,
    mut pending: ResMut<Pending>,
) {
    let Some(preparing) = &mut pending.0 else {
        return;
    };
    if !matches!(preparing.stage, Stage::Capturing(entity, _) if entity == shot.entity) {
        return;
    }
    if let Some(why) = preparing
        .tainted
        .clone()
        .or_else(|| unclean(&client, &ui, preparing))
    {
        pending.0 = None;
        client
            .notes
            .push(format!("report not sent: screenshot refused, {why}"));
        return;
    }
    let image = shot.image.clone();
    let task = AsyncComputeTaskPool::get().spawn(async move {
        let rgb = image
            .try_into_dynamic()
            .map_err(|err| format!("could not read the screenshot: {err}"))?
            .to_rgb8();
        encode(rgb)
    });
    preparing.stage = Stage::Encoding(task);
}

/// Sends a report whose screenshot is encoded.
fn encoded(mut client: ResMut<NativeClient>, mut pending: ResMut<Pending>) {
    let Some(Preparing {
        stage: Stage::Encoding(task),
        ..
    }) = &mut pending.0
    else {
        return;
    };
    let Some(done) = block_on(future::poll_once(task)) else {
        return;
    };
    let Some(Preparing {
        to,
        incarnation,
        mut text,
        ..
    }) = pending.0.take()
    else {
        return;
    };
    match done {
        Ok(encoded) => {
            let scaled = if encoded.scaled {
                ", scaled down to fit"
            } else {
                ""
            };
            text.push_str(&format!(
                "\nscreenshot size: {}x{}{scaled}",
                encoded.width, encoded.height
            ));
            let op = op(&to, text, Some(&encoded));
            send(&mut client, &to, &incarnation, op);
        }
        Err(why) => client.notes.push(format!("report not sent: {why}")),
    }
}

#[cfg(test)]
mod tests;
