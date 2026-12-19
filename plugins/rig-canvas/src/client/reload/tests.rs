//! Contract tests for the window's handoff: what a workspace keeps across a
//! reload, what it refuses to hand over, and what a new build refuses to
//! take. No golden bytes: each test states a law of capture, the encoding's
//! round trip or validation.

#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::panic)]

use std::path::PathBuf;

use bevy::prelude::*;
use rig_basics::reload::{FrontReload, ReloadStatus};
use rig_harness::harness_protocol::RunDir;
use rig_harness::harness_protocol::handoff::{Keeper, receive_from, send_to};
use rig_harness::prelude::Notice;
use rig_session_protocol::{Agent, Block, Item, Role, State};
use rig_tui::{Editor, MainEditor};

use super::super::draft::Recipient;
use super::super::link::{Checkpoint, Event, FakeLink, Outcome, PendingRequest, SessionInfo};
use super::super::panes::Axis;
use super::super::plugin::{Attacher, ClientUi, NativeClient};
use super::super::{Client, Job, Mode, Request};
use super::{Returning, Workspace, control, cutover, restore_editor};
use crate::voice::VoiceBridge;

/// Text only a transcript holds; a handoff must never carry it.
const TRANSCRIPT_MARKER: &str = "transcript-marker-5f1c";

fn info(id: &str, host: &str) -> SessionInfo {
    SessionInfo {
        id: id.to_owned(),
        label: format!("{id}-label"),
        project: PathBuf::from("/p"),
        host: host.to_owned(),
        attachable: true,
    }
}

fn agent(id: &str, main: bool) -> Agent {
    Agent {
        id: id.to_owned(),
        name: format!("{id}-name"),
        parent: None,
        main,
        working: true,
        turn: Some(format!("{id}-turn")),
        model: None,
        queued: Vec::new(),
        items: vec![Item {
            id: format!("{id}-i1"),
            role: Role::Assistant,
            author: None,
            made: 0,
            blocks: vec![Block::Text {
                text: TRANSCRIPT_MARKER.to_owned(),
            }],
            stopped: false,
            truncated: false,
        }],
        earlier: 0,
        live: None,
    }
}

fn checkpoint(session: &str) -> Checkpoint {
    Checkpoint {
        session: session.to_owned(),
        client: format!("client-of-{session}"),
        pending: Vec::new(),
        outcomes: Vec::new(),
    }
}

/// A client attached, in order, to each `(session, host)`, welcomed by
/// owner run `inc1` with a main agent and a reviewer. Every link can hand
/// off unless the test takes that away.
fn attached(sessions: &[(&str, &str)]) -> (Client, Vec<FakeLink>) {
    let mut client = Client::default();
    let mut links = Vec::new();
    for (id, host) in sessions {
        let link = FakeLink::default();
        link.push(Event::Welcome {
            session: (*id).to_owned(),
            incarnation: "inc1".to_owned(),
        });
        link.push(Event::State {
            incarnation: "inc1".to_owned(),
            seq: 1,
            state: State {
                agents: vec![agent("main", true), agent("rev", false)],
                ..State::default()
            },
        });
        link.set_checkpoint(checkpoint(id));
        client.attach(info(id, host), Box::new(link.clone()));
        links.push(link);
    }
    assert!(client.poll() || sessions.is_empty());
    (client, links)
}

/// The editor as `sync_editor` leaves it: mirroring the focused agent's
/// draft, holding `text`.
fn typed(client: &mut Client, text: &str) -> (ClientUi, Editor, u64) {
    let id = client.draft_for_focus().expect("a focused agent");
    let revision = client.drafts.set_text(id, 0, text).expect("edit");
    let ui = ClientUi {
        bound: Some((id, revision)),
        ..ClientUi::default()
    };
    let mut editor = Editor::default();
    editor.set(text);
    (ui, editor, id)
}

fn capture(client: &Client, ui: &ClientUi, editor: &Editor) -> Result<Workspace, &'static str> {
    Workspace::capture(client, ui, editor, &VoiceBridge::default())
}

fn encode(saved: &Workspace) -> Vec<u8> {
    serde_json::to_vec(saved).expect("a workspace encodes")
}

fn decode(bytes: &[u8]) -> Option<Workspace> {
    serde_json::from_slice(bytes).ok()
}

fn json(saved: &Workspace) -> serde_json::Value {
    serde_json::to_value(saved).expect("a workspace encodes")
}

/// A captured two-session workspace with a bound draft, as bytes.
fn valid_bytes() -> Vec<u8> {
    let (mut client, _links) = attached(&[("a", "local"), ("b", "local")]);
    let (ui, editor, _) = typed(&mut client, "héllo");
    encode(&capture(&client, &ui, &editor).expect("captures"))
}

/// Whether the valid workspace is still accepted after `change`.
fn accepted_after(change: impl FnOnce(&mut Workspace)) -> bool {
    let mut saved = decode(&valid_bytes()).expect("decodes");
    change(&mut saved);
    // What a new build sees is the bytes, so judge those.
    decode(&encode(&saved)).is_some_and(|saved| saved.validate())
}

#[test]
fn round_trip_keeps_the_ordered_set_focus_panes_drafts_and_mode() {
    let (mut client, _links) = attached(&[("a", "local"), ("r", "peer"), ("c", "local")]);
    // Focus the middle session, so the active one is neither first nor last
    // attached: completion order must not decide it.
    assert!(client.switch_session("r"));
    client.panes.as_mut().expect("panes").split(Axis::Columns);
    client.mode = Mode::Normal;
    let (ui, mut editor, draft) = typed(&mut client, "unsent text");
    editor.set_cursor(3);

    let saved = capture(&client, &ui, &editor).expect("captures");
    assert!(saved.validate());
    let back = decode(&encode(&saved)).expect("decodes");
    assert!(back.validate());
    assert_eq!(json(&back), json(&saved), "decoding loses nothing");

    let ids: Vec<_> = back
        .attachments
        .iter()
        .map(|a| a.info.id.as_str())
        .collect();
    assert_eq!(ids, ["a", "r", "c"], "attach order is kept");
    assert_eq!(
        back.attachments
            .get(back.active)
            .map(|a| a.info.id.as_str()),
        Some("r"),
        "the active session is kept by position in that order"
    );
    assert_eq!(back.mode, Mode::Normal);
    assert_eq!(back.bound, ui.bound);
    assert_eq!(back.cursor, 3);
    assert_eq!(
        back.drafts
            .get(draft)
            .map(|d| (d.text.as_str(), &d.recipient)),
        Some((
            "unsent text",
            &Recipient {
                session: "r".to_owned(),
                agent: "main".to_owned()
            }
        )),
        "a draft keeps its text and its own recipient"
    );
    let (before, after) = (
        client.panes.as_ref().expect("panes"),
        back.panes.as_ref().expect("panes"),
    );
    assert_eq!(after.panes(), before.panes());
    assert_eq!(after.focus(), before.focus());
}

#[test]
fn local_and_remote_identity_survive_and_stay_distinct() {
    let (client, _links) = attached(&[("a", "local"), ("r", "peer")]);
    let saved = capture(&client, &ClientUi::default(), &Editor::default()).expect("captures");
    let back = decode(&encode(&saved)).expect("decodes");
    for (attachment, slot) in back.attachments.iter().zip(client.slots()) {
        assert_eq!(attachment.info, slot.info, "discovery's identity, whole");
        assert_eq!(attachment.incarnation, slot.incarnation);
        assert_eq!(attachment.link.session, slot.info.id);
        assert_eq!(attachment.link, checkpoint(&slot.info.id));
    }
    let hosts: Vec<_> = back
        .attachments
        .iter()
        .map(|a| a.info.host.as_str())
        .collect();
    assert_eq!(hosts, ["local", "peer"]);
    let clients: Vec<_> = back.attachments.iter().map(|a| &a.link.client).collect();
    assert_ne!(clients[0], clients[1], "each link keeps its own client id");
}

#[test]
fn the_handoff_carries_identities_not_transcripts_or_status_lines() {
    let (mut client, _links) = attached(&[("a", "local")]);
    client.notes.push("note-marker-9d2e".to_owned());
    let (ui, editor, _) = typed(&mut client, "draft-marker-77aa");
    let saved = capture(&client, &ui, &editor).expect("captures");
    let text = String::from_utf8(encode(&saved)).expect("json is text");
    assert!(text.contains("draft-marker-77aa"), "the draft is the point");
    assert!(!text.contains(TRANSCRIPT_MARKER), "no transcript text");
    assert!(!text.contains("note-marker-9d2e"), "no status lines");

    let roster = &saved.attachments[0].roster;
    let ids: Vec<_> = roster.iter().map(|a| (a.id.as_str(), a.main)).collect();
    assert_eq!(ids, [("main", true), ("rev", false)]);
    // Rows keep their identity only: nothing that claims to be current.
    assert!(
        roster.iter().all(|a| {
            !a.working && a.turn.is_none() && a.items.is_empty() && a.queued.is_empty()
        })
    );
}

#[test]
fn unresolved_requests_cross_with_their_owner_run_and_nothing_is_sent_again() {
    let (mut client, links) = attached(&[("a", "local")]);
    let id = client.draft_for_focus().expect("draft");
    let revision = client.drafts.set_text(id, 0, "do the work").expect("edit");
    let request = client.send_draft(id, revision).expect("sent");
    let mut link = checkpoint("a");
    link.pending = vec![PendingRequest {
        id: request.clone(),
        incarnation: "inc1".to_owned(),
    }];
    link.outcomes = vec![(request.clone(), Outcome::Delivered)];
    links[0].set_checkpoint(link.clone());

    let saved = capture(&client, &ClientUi::default(), &Editor::default()).expect("captures");
    let back = decode(&encode(&saved)).expect("decodes");
    assert!(back.validate());
    assert_eq!(
        back.attachments[0].link, link,
        "pending and undrained outcomes"
    );
    let known: Vec<_> = back
        .requests
        .iter()
        .map(|r| (r.id.as_str(), r.session.as_str(), r.incarnation.as_deref()))
        .collect();
    assert_eq!(known, [(request.as_str(), "a", Some("inc1"))]);
    assert_eq!(back.requests, client.requests);
    assert!(
        back.requests.iter().all(|r| !r.outcome.is_final()),
        "a request without a final outcome is not made final by a handoff"
    );
    assert_eq!(links[0].sent().len(), 1, "capturing sends nothing");
    assert!(
        back.drafts.get(id).is_none(),
        "the sent draft stays retired"
    );
}

#[test]
fn an_empty_workspace_is_a_valid_handoff() {
    let saved =
        capture(&Client::default(), &ClientUi::default(), &Editor::default()).expect("captures");
    let back = decode(&encode(&saved)).expect("decodes");
    assert!(
        back.validate(),
        "no sessions is a workspace, not a fresh start"
    );
    assert!(back.attachments.is_empty());
    assert!(back.panes.is_none());
    assert_eq!(back.bound, None);
}

#[test]
fn voice_stays_off_and_unchosen_unless_the_user_chose() {
    let (client, _links) = attached(&[("a", "local")]);
    let saved = capture(&client, &ClientUi::default(), &Editor::default()).expect("captures");
    assert!(!saved.listening, "a muted window hands over muted");
    assert_eq!(saved.provider, None);

    let mut voice = VoiceBridge::default();
    voice.desired_provider = Some(rig_native_voice::VoiceProviderKind::GeminiLive);
    let saved = Workspace::capture(&client, &ClientUi::default(), &Editor::default(), &voice)
        .expect("captures");
    let back = decode(&encode(&saved)).expect("decodes");
    assert_eq!(
        back.provider,
        Some(rig_native_voice::VoiceProviderKind::GeminiLive)
    );
    assert!(!back.listening, "choosing a provider is not listening");

    let mut client = client;
    let mut ui = ClientUi::default();
    voice.listening_requested = true;
    let saved = Workspace::capture(&client, &ui, &Editor::default(), &voice).expect("captures");
    assert!(
        saved.listening,
        "the open command can precede its acknowledgement"
    );
    voice.listening_requested = false;
    voice.apply_output_event(
        rig_native_voice::VoiceOutputEvent::StatusChanged(rig_native_voice::VoiceRuntimeStatus {
            mic_mode: rig_native_voice::MicMode::HandsFree,
            ..Default::default()
        }),
        &mut client,
        &mut ui,
    );
    let saved = Workspace::capture(&client, &ui, &Editor::default(), &voice).expect("captures");
    assert!(
        !saved.listening,
        "stale runtime status cannot reopen the mic"
    );
}

#[test]
fn the_developer_pin_crosses_only_with_the_owner_run_it_was_made_for() {
    let (mut client, _links) = attached(&[("a", "local")]);
    let to = Recipient {
        session: "a".to_owned(),
        agent: "main".to_owned(),
    };
    client.dev_target = Some(to.clone());
    client.dev_incarnation = None;
    let saved = capture(&client, &ClientUi::default(), &Editor::default()).expect("captures");
    assert_eq!(saved.developer, None, "half a pin is no pin");

    client.dev_incarnation = Some("inc1".to_owned());
    let saved = capture(&client, &ClientUi::default(), &Editor::default()).expect("captures");
    let back = decode(&encode(&saved)).expect("decodes");
    assert_eq!(back.developer, Some((to, "inc1".to_owned())));
}

#[test]
fn a_link_that_cannot_hand_off_refuses_the_whole_capture() {
    let (mut client, _links) = attached(&[("a", "local")]);
    // Attached after: one unsafe link among safe ones is enough.
    client.attach(info("b", "peer"), Box::new(FakeLink::default()));
    let refused = capture(&client, &ClientUi::default(), &Editor::default());
    assert_eq!(refused.err(), Some("this connection cannot be handed off"));
}

#[test]
fn text_the_drafts_do_not_hold_refuses_the_capture() {
    let (mut client, _links) = attached(&[("a", "local")]);
    let unsaved = Some("editor has unsaved changes");

    // Typed with no draft bound.
    let mut loose = Editor::default();
    loose.set("typed on the last frame");
    assert_eq!(
        capture(&client, &ClientUi::default(), &loose).err(),
        unsaved
    );

    // Typed past what the bound draft holds.
    let (ui, mut editor, id) = typed(&mut client, "saved");
    assert!(capture(&client, &ui, &editor).is_ok());
    editor.set("saved, then more");
    assert_eq!(capture(&client, &ui, &editor).err(), unsaved);

    // The draft moved on (voice) while the editor shows the older revision.
    editor.set("saved");
    let revision = ui.bound.map_or(0, |(_, revision)| revision);
    client
        .drafts
        .set_text(id, revision, "spoken over")
        .expect("edit");
    assert_eq!(capture(&client, &ui, &editor).err(), unsaved);
}

#[test]
fn validation_accepts_what_capture_made() {
    assert!(accepted_after(|_| {}));
}

#[test]
fn validation_refuses_another_version() {
    assert!(!accepted_after(|saved| saved.version = 2));
    assert!(!accepted_after(|saved| saved.version = 0));
}

#[test]
fn validation_refuses_an_active_session_outside_the_set() {
    assert!(accepted_after(
        |saved| saved.active = saved.attachments.len() - 1
    ));
    assert!(!accepted_after(
        |saved| saved.active = saved.attachments.len()
    ));
    // With no sessions only position 0 means "none".
    let mut empty =
        capture(&Client::default(), &ClientUi::default(), &Editor::default()).expect("captures");
    assert!(empty.validate());
    empty.active = 1;
    assert!(!empty.validate());
}

#[test]
fn validation_refuses_what_names_a_session_that_is_not_attached() {
    let to = |session: &str| Recipient {
        session: session.to_owned(),
        agent: "main".to_owned(),
    };
    let request = |session: &str| Request {
        id: "q1".to_owned(),
        session: session.to_owned(),
        incarnation: Some("inc1".to_owned()),
        summary: "asked".to_owned(),
        outcome: Outcome::Accepted,
    };
    // The developer pin: reports must never go to a session by name alone.
    assert!(accepted_after(|saved| {
        saved.developer = Some((to("a"), "inc1".to_owned()));
    }));
    assert!(!accepted_after(|saved| {
        saved.developer = Some((to("gone"), "inc1".to_owned()));
    }));
    assert!(accepted_after(|saved| saved.requests.push(request("a"))));
    assert!(!accepted_after(|saved| saved
        .requests
        .push(request("gone"))));
    // The valid workspace's draft and focused pane are for `b`, the last
    // attached: without `b` they have nowhere to go, and are not redirected.
    assert!(!accepted_after(|saved| {
        saved.attachments.pop();
        saved.active = 0;
    }));
}

#[test]
fn validation_refuses_ambiguous_or_mismatched_session_identity() {
    // One session attached twice would resume one client id on two links.
    assert!(!accepted_after(|saved| {
        let (info, link) = (
            saved.attachments[0].info.clone(),
            saved.attachments[0].link.clone(),
        );
        saved.attachments[1].info = info;
        saved.attachments[1].link = link;
    }));
    // A link checkpoint for another session than the slot shows would
    // answer one session's requests from another's owner.
    assert!(!accepted_after(|saved| {
        saved.attachments[0].link.session = "elsewhere".to_owned();
    }));
    assert!(!accepted_after(|saved| {
        saved.attachments[0].info.id = "renamed".to_owned();
    }));
}

#[test]
fn validation_refuses_an_editor_binding_the_drafts_cannot_back() {
    assert!(!accepted_after(|saved| {
        saved.bound = saved.bound.map(|(id, revision)| (id + 1000, revision));
    }));
    assert!(!accepted_after(|saved| {
        saved.bound = saved.bound.map(|(id, revision)| (id, revision + 1));
    }));
    // "héllo": byte 2 is inside the é, byte 7 past the end.
    assert!(accepted_after(|saved| saved.cursor = 3));
    assert!(accepted_after(|saved| saved.cursor = 6));
    assert!(!accepted_after(|saved| saved.cursor = 2));
    assert!(!accepted_after(|saved| saved.cursor = 7));
}

#[test]
fn damaged_bytes_are_refused_not_partly_restored() {
    let bytes = valid_bytes();
    assert!(decode(&bytes).is_some());
    assert!(decode(&[]).is_none());
    assert!(decode(b"{}").is_none());
    assert!(decode(&bytes[..bytes.len() / 2]).is_none(), "truncated");
    let mut value: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
    value
        .as_object_mut()
        .expect("an object")
        .retain(|key, _| key != "attachments");
    let without = serde_json::to_vec(&value).expect("encodes");
    assert!(
        decode(&without).is_none(),
        "a missing field is not defaulted"
    );
}

/// The bytes as the launcher's keeper moves them: offered only after the
/// reload, the same to a rolled-back trial's previous build, gone once a
/// build is ready.
#[test]
fn a_workspace_survives_the_launcher_and_a_rolled_back_trial() {
    let dir = tempfile::tempdir().expect("a directory");
    let run = RunDir::at(dir.path());
    let keeper = Keeper::listen(&run).expect("listens");
    let bytes = valid_bytes();

    keeper.starting();
    assert_eq!(receive_from(&run).expect("answers"), None, "nothing yet");
    send_to(&run, &bytes).expect("kept");
    assert!(keeper.sent());
    assert!(!keeper.offers(), "the sender is not offered its own bytes");
    keeper.restarting();

    // The trial takes them, sends a different workspace, and dies unready.
    keeper.starting();
    assert!(keeper.offers());
    let trial = receive_from(&run).expect("answers").expect("offered");
    assert_eq!(trial, bytes);
    send_to(&run, b"what a broken trial made of it").expect("kept");
    keeper.rolling_back();

    // The previous build is offered what the trial was, and can restore it.
    keeper.starting();
    assert!(keeper.offers());
    let again = receive_from(&run).expect("answers").expect("offered");
    assert_eq!(again, bytes);
    assert!(decode(&again).is_some_and(|saved| saved.validate()));

    keeper.accepted();
    assert!(!keeper.offers());
    assert_eq!(receive_from(&run).expect("answers"), None, "forgotten");
}

#[test]
fn a_reload_without_a_launcher_that_listens_keeps_the_workspace_here() {
    let dir = tempfile::tempdir().expect("a directory");
    let run = RunDir::at(dir.path());
    assert!(send_to(&run, &valid_bytes()).is_err(), "no keeper, no send");
    let keeper = Keeper::listen(&run).expect("listens");
    drop(keeper);
    assert!(send_to(&run, &valid_bytes()).is_err(), "a gone keeper too");
}

/// A window whose rebuild is in `status`, with `control` and `cutover` as
/// installed. No test lets a cutover reach the launcher.
fn reloading(client: Client, status: ReloadStatus, editor: &str) -> App {
    let mut app = App::new();
    app.add_message::<Notice>()
        .insert_resource(NativeClient(client))
        .insert_resource(FrontReload)
        .insert_resource(status)
        .init_resource::<ClientUi>()
        .init_resource::<Attacher>()
        .init_resource::<VoiceBridge>()
        .init_resource::<crate::report::Pending>()
        .add_systems(Update, (control, cutover).chain());
    let mut typed = Editor::default();
    typed.set(editor);
    app.world_mut().spawn((typed, MainEditor));
    app
}

fn notes(app: &App) -> Vec<String> {
    app.world().resource::<NativeClient>().notes.clone()
}

fn status(app: &App) -> ReloadStatus {
    app.world().resource::<ReloadStatus>().clone()
}

#[test]
fn a_staged_reload_that_waits_says_why_once_and_keeps_its_build() {
    let (mut client, _links) = attached(&[("a", "local")]);
    client.jobs.push(Job::Connect {
        address: "peer".to_owned(),
    });
    let mut app = reloading(client, ReloadStatus::Ready, "");
    app.update();
    app.update();
    assert_eq!(status(&app), ReloadStatus::Ready, "the build stays staged");
    let said: Vec<_> = notes(&app)
        .into_iter()
        .filter(|n| n.starts_with("Reload ready"))
        .collect();
    assert_eq!(said.len(), 1, "said once, not every frame: {said:?}");
    assert!(said[0].contains("attaching") && said[0].contains("cancel"));
}

#[test]
fn text_that_cannot_cross_holds_the_reload_instead_of_ending_it() {
    let (client, _links) = attached(&[("a", "local")]);
    let mut app = reloading(client, ReloadStatus::Ready, "typed, in no draft");
    app.update();
    assert_eq!(status(&app), ReloadStatus::Ready);
    assert!(
        notes(&app)
            .last()
            .is_some_and(|n| n.starts_with("Reload ready") && n.contains("unsaved"))
    );
    let (text, _) = editor_of(&mut app);
    assert_eq!(text, "typed, in no draft", "and the text stays");
}

#[test]
fn cancel_gives_up_a_staged_reload() {
    let (mut client, _links) = attached(&[("a", "local")]);
    client.reload = Some(false);
    let mut app = reloading(client, ReloadStatus::Ready, "");
    app.update();
    assert_eq!(status(&app), ReloadStatus::Idle);
    assert!(notes(&app).last().is_some_and(|n| n.contains("cancelled")));
    app.update();
    assert_eq!(status(&app), ReloadStatus::Idle, "and it stays given up");
}

#[test]
fn a_failed_build_is_explained_by_its_error_not_by_later_chatter() {
    let (client, _links) = attached(&[("a", "local")]);
    let mut app = reloading(client, ReloadStatus::Failed, "");
    let world = app.world_mut();
    world.write_message(Notice::error(None, "The rebuild failed: E0308"));
    world.write_message(Notice::info(None, "unrelated chatter"));
    app.update();
    assert_eq!(
        notes(&app).last().map(String::as_str),
        Some("The rebuild failed: E0308")
    );

    // With no error to quote it still says the build failed.
    let (client, _links) = attached(&[("a", "local")]);
    let mut app = reloading(client, ReloadStatus::Failed, "");
    app.world_mut()
        .write_message(Notice::info(None, "unrelated chatter"));
    app.update();
    assert_eq!(
        notes(&app).last().map(String::as_str),
        Some("Build failed; still running")
    );
}

fn restoring(client: Client, returning: Returning, editor: &str) -> App {
    let mut app = App::new();
    app.insert_resource(NativeClient(client))
        .init_resource::<ClientUi>()
        .insert_resource(returning)
        .add_systems(Update, restore_editor.run_if(resource_exists::<Returning>));
    let mut typed = Editor::default();
    typed.set(editor);
    app.world_mut().spawn((typed, MainEditor));
    app
}

fn editor_of(app: &mut App) -> (String, usize) {
    let world = app.world_mut();
    let mut query = world.query_filtered::<&Editor, With<MainEditor>>();
    let editor = query.single(world).expect("one main editor");
    (editor.text().to_owned(), editor.cursor())
}

#[test]
fn the_editor_comes_back_on_its_draft_at_its_cursor_once() {
    let (mut client, _links) = attached(&[("a", "local")]);
    let (ui, _, id) = typed(&mut client, "héllo wörld");
    let mut app = restoring(
        client,
        Returning {
            bound: ui.bound,
            cursor: 3,
        },
        "",
    );
    app.update();
    assert_eq!(editor_of(&mut app), ("héllo wörld".to_owned(), 3));
    assert_eq!(app.world().resource::<ClientUi>().bound, ui.bound);
    assert!(
        !app.world().contains_resource::<Returning>(),
        "restoring is done once"
    );

    // Later typing is the person's: a second frame must not put it back.
    let world = app.world_mut();
    let mut query = world.query_filtered::<&mut Editor, With<MainEditor>>();
    query
        .single_mut(world)
        .expect("one main editor")
        .set("typed after");
    app.update();
    assert_eq!(editor_of(&mut app).0, "typed after");
    assert_eq!(
        app.world()
            .resource::<NativeClient>()
            .drafts
            .get(id)
            .map(|d| d.text.as_str()),
        Some("héllo wörld"),
        "restoring edits no draft"
    );
}

#[test]
fn an_unbound_workspace_leaves_the_editor_alone() {
    let (client, _links) = attached(&[("a", "local")]);
    let mut app = restoring(
        client,
        Returning {
            bound: None,
            cursor: 0,
        },
        "",
    );
    app.update();
    assert_eq!(editor_of(&mut app), (String::new(), 0));
    assert_eq!(app.world().resource::<ClientUi>().bound, None);
    assert!(!app.world().contains_resource::<Returning>());
}

/// The restored editor must be what capture would hand over again: a second
/// reload straight after the first loses nothing and refuses nothing.
#[test]
fn a_restored_workspace_can_be_captured_again_unchanged() {
    let (mut client, _links) = attached(&[("a", "local"), ("r", "peer")]);
    let (ui, mut editor, _) = typed(&mut client, "twice over");
    editor.set_cursor(5);
    let first = capture(&client, &ui, &editor).expect("captures");
    let back = decode(&encode(&first)).expect("decodes");

    // What `restore` and `restore_editor` put back, without the links'
    // threads: the client fields and the editor.
    client.drafts = back.drafts.clone();
    client.panes = back.panes.clone();
    client.requests = back.requests.clone();
    client.mode = back.mode;
    let ui = ClientUi {
        bound: back.bound,
        history: back.history.clone(),
        ..ClientUi::default()
    };
    let mut editor = Editor::default();
    let text = back
        .bound
        .and_then(|(id, _)| client.drafts.get(id))
        .map(|d| d.text.clone())
        .expect("the bound draft");
    editor.set(text);
    editor.set_cursor(back.cursor);

    let second = capture(&client, &ui, &editor).expect("captures again");
    assert_eq!(json(&second), json(&first));
}
