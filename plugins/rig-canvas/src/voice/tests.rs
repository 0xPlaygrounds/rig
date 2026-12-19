use std::path::PathBuf;

use rig_native_voice::{
    ActionRecipient, ResolvedUtteranceQuote, UtteranceId, UtteranceProvenance, VirtualAudioBackend,
};
use rig_session_protocol::{Command, CommandArgs, Item, Op, PickerItem, Role, State};

use super::*;
use crate::client::link::{Event, FakeLink, SessionInfo};

fn make_session_info(id: &str, host: &str) -> SessionInfo {
    SessionInfo {
        id: id.to_owned(),
        label: format!("{id}-lbl"),
        project: PathBuf::from(format!("/proj/{id}")),
        host: host.to_owned(),
        attachable: true,
    }
}

fn make_agent(id: &str, name: &str, main: bool, working: bool) -> Agent {
    Agent {
        id: id.to_owned(),
        name: name.to_owned(),
        parent: None,
        main,
        working,
        turn: working.then(|| format!("turn-{id}")),
        model: Some("gpt-5".to_owned()),
        queued: Vec::new(),
        items: vec![Item {
            id: format!("item-{id}"),
            role: Role::Assistant,
            author: None,
            made: 1,
            blocks: vec![Block::Text {
                text: format!("status from {name}"),
            }],
            stopped: false,
            truncated: false,
        }],
        earlier: 0,
        live: None,
    }
}

fn make_state(agents: Vec<Agent>, pickers: Vec<Picker>) -> State {
    State {
        agents,
        agents_omitted: 0,
        operations: Vec::new(),
        commands: vec![Command {
            name: "model".to_owned(),
            help: "Switch model".to_owned(),
            args: CommandArgs::Text,
        }],
        pickers,
        notices: Vec::new(),
    }
}

fn setup_client_with_two_sessions() -> (Client, FakeLink, FakeLink) {
    let mut client = Client::default();
    let link_a = FakeLink::default();
    let link_b = FakeLink::default();

    client.attach(make_session_info("s1", "local"), Box::new(link_a.clone()));
    link_a.push(Event::State {
        incarnation: "inc-1".to_owned(),
        seq: 1,
        state: make_state(
            vec![
                make_agent("a-main", "main", true, false),
                make_agent("a-worker", "builder", false, true),
            ],
            vec![Picker {
                id: "pick-1".to_owned(),
                revision: 3,
                agent: Some("a-main".to_owned()),
                title: "Choose target".to_owned(),
                body: "Pick build mode".to_owned(),
                items: vec![
                    PickerItem {
                        label: "debug".to_owned(),
                        detail: None,
                        more: None,
                        checked: false,
                        parent: None,
                    },
                    PickerItem {
                        label: "release".to_owned(),
                        detail: None,
                        more: None,
                        checked: false,
                        parent: None,
                    },
                ],
                selected: 0,
                free_text: false,
                multiple: false,
                secret: false,
                truncated: false,
            }],
        ),
    });

    client.attach(make_session_info("s2", "box2"), Box::new(link_b.clone()));
    link_b.push(Event::State {
        incarnation: "inc-2".to_owned(),
        seq: 1,
        state: make_state(vec![make_agent("b-main", "builder", true, true)], vec![]),
    });

    let _ = client.poll();
    let _ = client.switch_session("s1");
    (client, link_a, link_b)
}

fn env_action(operation: &str, args: Value) -> UiCommandEnvelope {
    UiCommandEnvelope {
        request_id: 1,
        call_id: "call-1".to_owned(),
        reply_id: 1,
        provider: VoiceProviderKind::GptLive,
        tool_name: "rig_ui_action".to_owned(),
        operation: operation.to_owned(),
        args,
        recipient: None,
        snapshot: None,
        quoted_span_ids: Vec::new(),
        resolved_quotes: Vec::new(),
        combined_verbatim_text: None,
        contains_remote_or_mixed: false,
        raw_arguments: Value::Null,
    }
}

#[test]
#[ignore = "requires explicit opt-in, a disposable remote owner and live synthetic audio"]
fn live_spoken_remote_operation() {
    use rig_native_client::{Connection, remote_sessions};
    use std::time::{Duration, Instant};
    // Test-only transport setup. No model transcript or UI command is injected.
    let address = std::env::var("RIG_TEST_PEER").expect("disposable peer");
    let session = std::env::var("RIG_TEST_SESSION").expect("session");
    let pcm =
        std::fs::read(std::env::var("RIG_TEST_PCM").expect("synthetic PCM file")).expect("PCM");
    assert!((48000..=960000).contains(&pcm.len()) && pcm.len().is_multiple_of(2));
    let samples: Vec<_> = pcm
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect();
    let mut blocks = samples.chunks(480);
    let info = remote_sessions(&address)
        .expect("remote list")
        .into_iter()
        .find(|s| s.label == session)
        .expect("test session available");
    let conn = Connection::connect(&info.id, Arc::new(|| {})).expect("connect");
    let mut app = App::new();
    install(&mut app);
    app.world_mut()
        .resource_mut::<NativeClient>()
        .attach(info, Box::new(conn));
    let start = Instant::now();
    loop {
        let mut client = app.world_mut().resource_mut::<NativeClient>();
        client.poll();
        if client
            .focused_state()
            .is_some_and(|state| !state.operations.is_empty())
        {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(12),
            "no remote catalog"
        );
        std::thread::sleep(Duration::from_millis(30));
    }
    let backend = Arc::new(VirtualAudioBackend::new());
    backend.set_auto_play(true);
    let cfg = VoiceRuntimeConfig::from_env().with_env_initial_profile();
    assert!(
        cfg.initial_profile
            .as_ref()
            .is_some_and(|profile| cfg.credentials.has_key(profile.kind))
    );
    let handle = VoiceRuntime::spawn_virtual_detached(
        VoiceRuntimeConfig {
            initial_mic_mode: MicMode::HandsFree,
            ..cfg
        },
        backend.clone(),
    )
    .expect("audio actor");
    app.world_mut()
        .resource_mut::<VoiceBridge>()
        .attach_handle(handle);
    let start = Instant::now();
    let mut heard = false;
    let mut answer = None;
    while start.elapsed() < Duration::from_secs(38) {
        app.world_mut().resource_mut::<NativeClient>().poll();
        app.update();
        let bridge = app.world().resource::<VoiceBridge>();
        heard |= bridge.last_heard.is_some();
        if bridge.status().provider_ready && backend.is_input_open() {
            backend.push_mic_24k(blocks.next().unwrap_or(&[0; 480]));
        }
        let client = app.world().resource::<NativeClient>();
        if let Some(req) = client.requests.last()
            && req.outcome.is_final()
        {
            if let Outcome::Returned(value) = &req.outcome {
                answer = Some(value.clone());
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    app.world_mut()
        .resource_mut::<VoiceBridge>()
        .detach_and_shutdown();
    let client = app.world().resource::<NativeClient>();
    assert!(heard, "no provider captions");
    assert_eq!(
        client.requests.len(),
        1,
        "expected one dispatched operation"
    );
    let result = answer.expect("missing typed owner result");
    let prefix = std::env::var("RIG_TEST_EXPECT").expect("expected test label");
    assert!(
        result
            .get("fallback")
            .and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case(&prefix)),
        "unexpected remote response"
    );
}

#[test]
fn reported_show_agent_is_visible_to_voice_and_back_closes_it() {
    let (mut client, _, link) = setup_client_with_two_sessions();
    client.switch_session("s2");
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();
    let mut editor = rig_tui::Editor::default();
    ui.command("client:agent", &mut client, &mut editor);
    assert_eq!(ui.picker.as_ref().unwrap().title, "Show agent");
    let inspect = env_action("session.inspect", json!({}));
    let state = bridge.execute_ui_action(&inspect, &mut client, &mut ui);
    assert!(state.payload["focused"]["extra"]["open_picker_id"].is_string());
    let back = env_action("command.run", json!({"line":"client:back"}));
    assert!(bridge.execute_ui_action(&back, &mut client, &mut ui).ok);
    assert!(ui.picker.is_none());
    assert!(link.sent().is_empty());
}

#[test]
fn reported_picker_dismissal_is_local_and_rejects_replaced_instances() {
    let (mut client, link, _) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();
    let show = env_action("command.run", json!({"line":"client:agent"}));
    let first = bridge.execute_ui_action(&show, &mut client, &mut ui);
    let id = &first.payload["focused"]["extra"]["open_picker_id"];
    assert!(id.as_str().is_some_and(|s| s.starts_with("client:")));
    let close = env_action("picker.dismiss", json!({"picker_id":id}));
    assert!(bridge.execute_ui_action(&close, &mut client, &mut ui).ok);
    assert!(ui.picker.is_none());
    assert!(bridge.execute_ui_action(&show, &mut client, &mut ui).ok);
    assert!(!bridge.execute_ui_action(&close, &mut client, &mut ui).ok);
    assert!(ui.picker.is_some());
    assert!(link.sent().is_empty());
}

#[test]
fn reported_failed_or_background_send_preserves_the_visible_editor() {
    use rig_tui::{Editor, MainEditor};
    let (mut client, link, _) = setup_client_with_two_sessions();
    let mut bridge = VoiceBridge::default();
    let mut ui = ClientUi::default();
    let create = env_action("draft.create", json!({"text":"keep this"}));
    let draft = bridge.execute_ui_action(&create, &mut client, &mut ui);
    let mut app = App::new();
    let editor = app.world_mut().spawn((MainEditor, Editor::default())).id();
    app.add_systems(Update, crate::client::plugin::sync_editor);
    app.insert_resource(NativeClient(client))
        .insert_resource(ui);
    app.update();
    client = app.world_mut().remove_resource::<NativeClient>().unwrap().0;
    ui = app.world_mut().remove_resource::<ClientUi>().unwrap();
    let stale = env_action(
        "draft.send_literal",
        json!({"draft_id":draft.payload["draft_id"],"revision":999}),
    );
    assert!(!bridge.execute_ui_action(&stale, &mut client, &mut ui).ok);
    assert!(link.sent().is_empty());
    let other = env_action("draft.create", json!({"text":"background", "focus":false}));
    let bg = bridge.execute_ui_action(&other, &mut client, &mut ui);
    let send = env_action(
        "draft.send_literal",
        json!({"draft_id":bg.payload["draft_id"],"revision":bg.payload["revision"]}),
    );
    assert!(bridge.execute_ui_action(&send, &mut client, &mut ui).ok);
    app.insert_resource(NativeClient(client))
        .insert_resource(ui);
    app.update();
    assert_eq!(
        app.world().get::<Editor>(editor).unwrap().text(),
        "keep this"
    );
    assert_eq!(link.sent().len(), 1);
}

#[test]
fn reported_literal_send_clears_the_real_editor_after_each_send() {
    use rig_tui::{Editor, MainEditor};
    let (mut client, link, _) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();
    let mut app = App::new();
    let editor = app.world_mut().spawn((MainEditor, Editor::default())).id();
    app.add_systems(Update, crate::client::plugin::sync_editor);
    for text in ["first literal", "second literal"] {
        let create = env_action("draft.create", json!({"text":text}));
        let draft = bridge.execute_ui_action(&create, &mut client, &mut ui);
        assert!(draft.ok, "{draft:?}");
        app.insert_resource(NativeClient(client))
            .insert_resource(ui);
        app.update();
        assert_eq!(app.world().get::<Editor>(editor).unwrap().text(), text);
        client = app.world_mut().remove_resource::<NativeClient>().unwrap().0;
        ui = app.world_mut().remove_resource::<ClientUi>().unwrap();
        let send = env_action(
            "draft.send_literal",
            json!({
                "draft_id": draft.payload["draft_id"], "revision": draft.payload["revision"]
            }),
        );
        let result = bridge.execute_ui_action(&send, &mut client, &mut ui);
        assert!(result.ok, "{result:?}");
        app.insert_resource(NativeClient(client))
            .insert_resource(ui);
        app.update();
        app.update();
        assert!(app.world().get::<Editor>(editor).unwrap().text().is_empty());
        client = app.world_mut().remove_resource::<NativeClient>().unwrap().0;
        ui = app.world_mut().remove_resource::<ClientUi>().unwrap();
        assert!(client.drafts.iter().next().is_none());
        assert!(client.focused_agent().is_some());
    }
    assert_eq!(link.sent().len(), 2);
}

#[test]
fn explicit_listening_checks_the_provider_and_uses_the_actor_not_cached_mic_state() {
    let mut bridge = VoiceBridge::default();
    let mut client = Client::default();
    let audio = Arc::new(VirtualAudioBackend::new());
    let handle = VoiceRuntime::spawn_virtual_detached(VoiceRuntimeConfig::default(), audio.clone())
        .expect("virtual runtime");
    bridge.attach_handle(handle);
    bridge.status.active_provider = Some(VoiceProviderKind::GeminiLive);
    bridge.status.provider_ready = true;
    bridge.desired_provider = Some(VoiceProviderKind::GrokVoice);
    bridge.handle_voice_op(VoiceOp::Listen(true), &mut client, None);
    assert_eq!(bridge.status.mic_mode, MicMode::Off);

    bridge.status.active_provider = bridge.desired_provider;
    // A failed open can leave HandsFree reported without a stream.
    bridge.status.mic_mode = MicMode::HandsFree;
    bridge.handle_voice_op(VoiceOp::Listen(true), &mut client, None);
    bridge.handle_voice_op(VoiceOp::Listen(true), &mut client, None);
    // An older Off event can arrive before the open acknowledgement.
    bridge.status.mic_mode = MicMode::Off;
    bridge.handle_voice_op(VoiceOp::Listen(false), &mut client, None);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while audio.input_open_count() == 0 || audio.is_input_open() {
        assert!(
            std::time::Instant::now() < deadline,
            "mic did not open and close"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(audio.input_open_count(), 1);
    bridge.detach_and_shutdown();
}

#[test]
fn install_keeps_mic_off_and_runtime_unspawned_by_default() {
    let mut app = App::new();
    install(&mut app);
    app.update();

    let bridge = app.world().resource::<VoiceBridge>();
    assert!(!bridge.is_active());
    assert_eq!(bridge.status().mic_mode, MicMode::Off);
    assert!(!bridge.status().mic_stream_open);
}

#[test]
fn draft_create_uses_verbatim_quote_over_paraphrase_and_enforces_stale_revision_and_recipient() {
    let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();

    // Model passes paraphrased args.text, plus controller-resolved verbatim quote.
    let mut create = env_action(
        "draft.create",
        json!({ "text": "paraphrased text must be ignored" }),
    );
    create.recipient = Some(ActionRecipient {
        session: Some("s1".to_owned()),
        agent: Some("a-main".to_owned()),
        ..ActionRecipient::default()
    });
    create.quoted_span_ids = vec![UtteranceId(1)];
    create.resolved_quotes = vec![ResolvedUtteranceQuote {
        id: UtteranceId(1),
        text: "/not-a-command keep exact bytes".to_owned(),
        provider: VoiceProviderKind::GptLive,
        provenance: UtteranceProvenance::LocalSpeech,
        sealed_at_ms: 10,
    }];
    create.combined_verbatim_text = Some("/not-a-command keep exact bytes".to_owned());

    let resp = bridge.execute_ui_action(&create, &mut client, &mut ui);
    assert!(resp.ok, "{resp:?}");
    let draft_id = resp.payload["draft_id"].as_u64().unwrap();
    let rev = resp.payload["revision"].as_u64().unwrap();
    assert_eq!(resp.payload["text"], "/not-a-command keep exact bytes");
    assert_eq!(resp.payload["literal"], true);

    // Keyboard edits the draft, bumping its revision.
    let new_rev = client
        .drafts
        .set_text(draft_id, rev, "/not-a-command keyboard edit")
        .unwrap();
    assert_eq!(new_rev, rev + 1);

    // Stale voice append naming old revision must be refused!
    let mut stale_append = env_action(
        "draft.append",
        json!({ "draft_id": draft_id, "revision": rev, "text": "late speech" }),
    );
    stale_append.request_id = 2;
    let stale_resp = bridge.execute_ui_action(&stale_append, &mut client, &mut ui);
    assert!(!stale_resp.ok);
    assert_eq!(stale_resp.payload["error_kind"], "stale_draft");

    // Recipient mismatch on send must be refused!
    let mut bad_send = env_action(
        "draft.send_literal",
        json!({ "draft_id": draft_id, "revision": new_rev }),
    );
    bad_send.recipient = Some(ActionRecipient {
        session: Some("s1".to_owned()),
        agent: Some("a-worker".to_owned()),
        ..ActionRecipient::default()
    });
    let mismatch = bridge.execute_ui_action(&bad_send, &mut client, &mut ui);
    assert!(!mismatch.ok);
    assert_eq!(mismatch.payload["error_kind"], "recipient_mismatch");
    assert!(link_a.sent().is_empty());

    // Correct revision & recipient sends literally (`literal: true`)!
    let mut good_send = env_action(
        "draft.send_literal",
        json!({ "draft_id": draft_id, "revision": new_rev }),
    );
    good_send.recipient = Some(ActionRecipient {
        session: Some("s1".to_owned()),
        agent: Some("a-main".to_owned()),
        ..ActionRecipient::default()
    });
    let sent = bridge.execute_ui_action(&good_send, &mut client, &mut ui);
    assert!(sent.ok, "{sent:?}");
    assert_eq!(sent.payload["literal"], true);
    let ops = link_a.sent();
    assert_eq!(ops.len(), 1);
    assert!(matches!(
        &ops[0].1,
        Op::Message { agent, text, literal: true, .. }
        if agent == "a-main" && text == "/not-a-command keyboard edit"
    ));
}

#[test]
fn worker_stop_requires_explicit_unambiguous_target_and_restores_focus() {
    let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();

    // Bare stop without recipient must be refused (bare stop is hush!).
    let bare_stop = env_action("worker.stop_turn", json!({}));
    let bare_resp = bridge.execute_ui_action(&bare_stop, &mut client, &mut ui);
    assert!(!bare_resp.ok);
    assert_eq!(
        bare_resp.payload["error_kind"],
        "explicit_recipient_required"
    );

    // Ambiguous agent "builder" exists in both s1 and s2 -> must refuse!
    let mut ambig = env_action("worker.stop_turn", json!({ "agent": "builder" }));
    ambig.request_id = 2;
    let ambig_resp = bridge.execute_ui_action(&ambig, &mut client, &mut ui);
    assert!(!ambig_resp.ok);
    assert_eq!(ambig_resp.payload["error_kind"], "ambiguous_recipient");

    // Explicit session + agent succeeds and preserves focus on a-main!
    let mut targeted = env_action("worker.stop_turn", json!({}));
    targeted.recipient = Some(ActionRecipient {
        session: Some("s1".to_owned()),
        agent: Some("builder".to_owned()),
        ..ActionRecipient::default()
    });
    let ok_resp = bridge.execute_ui_action(&targeted, &mut client, &mut ui);
    assert!(ok_resp.ok, "{ok_resp:?}");
    assert_eq!(
        client.focused_agent().map(|r| r.agent),
        Some("a-main".to_owned())
    );
    assert!(matches!(
        &link_a.sent()[0].1,
        Op::Stop { agent, turn: Some(t) } if agent == "a-worker" && t == "turn-a-worker"
    ));
}

#[test]
fn picker_select_enforces_revision_onset_order_and_secret_privacy() {
    let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();

    // Stale onset picker order must refuse positional select!
    let mut reordered = env_action("picker.select", json!({ "ordinal": 2 }));
    reordered.snapshot = Some(OnsetContext {
        picker_order: vec!["release".to_owned(), "debug".to_owned()],
        extra: json!({ "open_picker_id": "pick-1", "open_picker_revision": 3 }),
        ..OnsetContext::default()
    });
    let resp = bridge.execute_ui_action(&reordered, &mut client, &mut ui);
    assert!(!resp.ok);
    assert_eq!(resp.payload["error_kind"], "stale_picker_order");

    // Valid label select dispatches Op::Pick!
    let valid = env_action(
        "picker.select",
        json!({ "label": "release", "revision": 3 }),
    );
    let ok = bridge.execute_ui_action(&valid, &mut client, &mut ui);
    assert!(ok.ok, "{ok:?}");
    assert!(matches!(
        &link_a.sent()[0].1,
        Op::Pick { picker, revision: 3, items, text: None }
        if picker == "pick-1" && items == &vec![1]
    ));
}

#[test]
fn grok_reads_the_current_local_login_before_the_environment() {
    let dir = tempfile::tempdir().expect("test home");
    let home = rig_harness::harness_protocol::Home::at(dir.path());
    let keys = home.auth().join("keys");
    std::fs::create_dir_all(&keys).expect("keys directory");
    let path = keys.join("xai.json");
    let fallback = || ProviderCredentials {
        xai_api_key: Some("fixture-environment".into()),
        ..Default::default()
    };
    let matches = |expected: &str| {
        credentials_at(&home, fallback())
            .xai_api_key
            .is_some_and(|key| key.expose() == expected)
    };
    assert!(matches("fixture-environment"));
    std::fs::write(&path, r#"{"key":"fixture-login"}"#).expect("saved key");
    assert!(matches("fixture-login"));
    std::fs::write(&path, "invalid").expect("corrupt key");
    assert!(!credentials_at(&home, fallback()).has_key(VoiceProviderKind::GrokVoice));
    std::fs::remove_file(path).expect("logout");
    assert!(matches("fixture-environment"));
}

#[test]
fn voice_window_reload_never_rebuilds_the_focused_remote_owner() {
    let (mut client, local, remote) = setup_client_with_two_sessions();
    assert!(client.switch_session("s2"));
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();
    let focused = client.focused_agent();
    for (line, start) in [("client:reload", true), ("client:reload cancel", false)] {
        let command = env_action("command.run", json!({ "line": line }));
        let result = bridge.execute_ui_action(&command, &mut client, &mut ui);
        assert!(result.ok, "{result:?}");
        assert_eq!(client.reload.take(), Some(start));
        assert_eq!(client.focused_agent(), focused);
        assert!(local.sent().is_empty() && remote.sent().is_empty());
    }
}

#[test]
fn view_desktop_command_run_and_voice_switch_work_and_hush_leaves_workers_running() {
    let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();

    // Focus desktop view for worker.
    let mut desk = env_action("view.focus", json!({ "kind": "desktop" }));
    desk.recipient = Some(ActionRecipient {
        session: Some("s1".to_owned()),
        agent: Some("a-worker".to_owned()),
        ..ActionRecipient::default()
    });
    let d_resp = bridge.execute_ui_action(&desk, &mut client, &mut ui);
    assert!(d_resp.ok, "{d_resp:?}");
    assert!(matches!(
        client.panes.as_ref().and_then(|p| p.focused()).map(|p| &p.buffer),
        Some(Buffer::Desktop { session, agent }) if session == "s1" && agent == "a-worker"
    ));

    // Bare `:stop` via command.run refused.
    let stop_cmd = env_action("command.run", json!({ "line": ":stop" }));
    let s_resp = bridge.execute_ui_action(&stop_cmd, &mut client, &mut ui);
    assert!(!s_resp.ok);
    assert_eq!(s_resp.payload["error_kind"], "explicit_recipient_required");

    // Owner slash command `/model gpt-5` works.
    let model_cmd = env_action("command.run", json!({ "line": "model gpt-5" }));
    let m_resp = bridge.execute_ui_action(&model_cmd, &mut client, &mut ui);
    assert!(m_resp.ok, "{m_resp:?}");
    assert!(matches!(
        &link_a.sent()[0].1,
        Op::Command { line, .. } if line == "model gpt-5"
    ));

    // `voice.switch` queues VoiceOp::Provider cleanly.
    let sw = env_action("voice.switch", json!({ "provider": "grok" }));
    let sw_resp = bridge.execute_ui_action(&sw, &mut client, &mut ui);
    assert!(sw_resp.ok, "{sw_resp:?}");
    assert_eq!(
        client.voice,
        vec![VoiceOp::Provider("grok_voice".to_owned())]
    );

    // VoiceOp::Hush never touches running workers.
    let sent_before = link_a.sent().len();
    let _ = bridge.handle_voice_op(VoiceOp::Hush, &mut client, None);
    assert_eq!(link_a.sent().len(), sent_before);
}

#[test]
fn reattaching_the_same_remote_between_updates_cannot_restore_old_voice_text() {
    let (mut client, _, _) = setup_client_with_two_sessions();
    let mut bridge = VoiceBridge::default();
    bridge.sync_remote_privacy_and_context(&client, &ClientUi::default());
    bridge.last_said = Some("old remote recap".into());
    bridge.pending_history = Some(7);
    client.detach("s2");
    client.attach(
        make_session_info("s2", "box2"),
        Box::new(FakeLink::default()),
    );
    bridge.sync_remote_privacy_and_context(&client, &ClientUi::default());
    assert!(bridge.last_said.is_none());
    assert!(bridge.pending_history.is_none());
}

#[test]
fn remote_detach_forgets_voice_text_even_without_an_active_runtime() {
    let (mut client, _, _) = setup_client_with_two_sessions();
    let mut bridge = VoiceBridge::default();
    bridge.sync_remote_privacy_and_context(&client, &ClientUi::default());
    bridge.last_heard = Some("remote draft".into());
    bridge.last_said = Some("remote recap".into());
    bridge.last_error = Some("remote diagnostic".into());
    client.detach("s2");
    bridge.sync_remote_privacy_and_context(&client, &ClientUi::default());
    assert!(bridge.last_heard.is_none());
    assert!(bridge.last_said.is_none());
    assert!(bridge.last_error.is_none());
}

#[test]
fn history_and_marks_use_the_actor_without_opening_audio_or_touching_workers() {
    let (mut client, a, b) = setup_client_with_two_sessions();
    let audio = Arc::new(VirtualAudioBackend::new());
    let handle = VoiceRuntime::spawn_virtual_detached(VoiceRuntimeConfig::default(), audio.clone())
        .expect("virtual runtime");
    client
        .voice
        .extend([VoiceOp::MarkSpeech, VoiceOp::RecentSpeech]);
    let mut app = App::new();
    install(&mut app);
    app.world_mut().resource_mut::<NativeClient>().0 = client;
    app.world_mut()
        .resource_mut::<VoiceBridge>()
        .attach_handle(handle);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        app.update();
        let notes = &app.world().resource::<NativeClient>().notes;
        if notes.iter().any(|n| n.starts_with("Speech mark #"))
            && notes.iter().any(|n| n.starts_with("Voice history:"))
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no mark or empty-ring response"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(audio.input_open_count(), 0);
    assert!(a.sent().is_empty() && b.sent().is_empty());
    app.world_mut()
        .resource_mut::<VoiceBridge>()
        .detach_and_shutdown();
}

#[test]
fn remote_detach_purges_ephemeral_snapshots_and_virtual_handle_stays_nonblocking() {
    let (client, _link_a, _link_b) = setup_client_with_two_sessions();
    let virtual_audio = Arc::new(VirtualAudioBackend::new());
    let handle = VoiceRuntime::spawn_virtual_detached(
        VoiceRuntimeConfig::default(),
        Arc::clone(&virtual_audio),
    )
    .expect("spawn virtual voice runtime");

    let mut app = App::new();
    install(&mut app);
    app.world_mut().resource_mut::<NativeClient>().0 = client;
    app.world_mut()
        .resource_mut::<VoiceBridge>()
        .attach_handle(handle);

    // Focus remote session s2 (`box2`) -> ephemeral snapshot recorded.
    let _ = app
        .world_mut()
        .resource_mut::<NativeClient>()
        .switch_session("s2");
    app.update();
    assert!(
        app.world()
            .resource::<VoiceBridge>()
            .snapshots
            .iter()
            .any(|s| s.context.ephemeral)
    );
    assert_eq!(virtual_audio.input_open_count(), 0);

    // Detach remote session s2 -> ephemeral snapshots purged immediately!
    let _ = app.world_mut().resource_mut::<NativeClient>().detach("s2");
    app.update();
    assert!(
        !app.world()
            .resource::<VoiceBridge>()
            .snapshots
            .iter()
            .any(|s| s.context.ephemeral)
    );

    app.world_mut()
        .resource_mut::<VoiceBridge>()
        .detach_and_shutdown();
}

#[test]
fn session_inspect_redacts_secret_picker_and_draft_replace_enforces_ambiguity() {
    let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();

    // Replace s1 picker with a secret picker.
    link_a.push(Event::State {
        incarnation: "inc-1".to_owned(),
        seq: 2,
        state: make_state(
            vec![make_agent("a-main", "main", true, false)],
            vec![Picker {
                id: "sec-1".to_owned(),
                revision: 1,
                agent: Some("a-main".to_owned()),
                title: "API token".to_owned(),
                body: "super-secret-value".to_owned(),
                items: vec![PickerItem {
                    label: "sk-secret-123".to_owned(),
                    detail: None,
                    more: None,
                    checked: false,
                    parent: None,
                }],
                selected: 0,
                free_text: true,
                multiple: false,
                secret: true,
                truncated: false,
            }],
        ),
    });
    let _ = client.poll();

    // session.inspect redacts secret picker body & item labels and exposes CATALOG ops.
    let inspect = env_action("session.inspect", json!({}));
    let insp_resp = bridge.execute_ui_action(&inspect, &mut client, &mut ui);
    assert!(insp_resp.ok, "{insp_resp:?}");
    let serialized = insp_resp.payload.to_string();
    assert!(!serialized.contains("sk-secret-123"));
    assert!(!serialized.contains("super-secret-value"));
    assert!(serialized.contains("<redacted>"));
    assert!(
        insp_resp.payload["client_operations"]
            .as_array()
            .is_some_and(|ops| !ops.is_empty())
    );

    // Voice free-text into a secret picker is forbidden!
    let sec_pick = env_action("picker.select", json!({ "text": "my-secret" }));
    let sec_resp = bridge.execute_ui_action(&sec_pick, &mut client, &mut ui);
    assert!(!sec_resp.ok);
    assert_eq!(
        sec_resp.payload["error_kind"],
        "secret_picker_voice_forbidden"
    );

    // Draft replace ambiguity check + read_back verification.
    let create = env_action("draft.create", json!({ "text": "foo bar foo" }));
    let created = bridge.execute_ui_action(&create, &mut client, &mut ui);
    assert!(created.ok);
    let draft_id = created.payload["draft_id"].as_u64().unwrap();

    let ambig_rep = env_action(
        "draft.replace",
        json!({ "draft_id": draft_id, "find": "foo", "replace_with": "baz" }),
    );
    let ambig_resp = bridge.execute_ui_action(&ambig_rep, &mut client, &mut ui);
    assert!(!ambig_resp.ok);
    assert_eq!(ambig_resp.payload["error_kind"], "ambiguous_replacement");

    let exact_rep = env_action(
        "draft.replace",
        json!({ "draft_id": draft_id, "find": "foo", "replace_with": "baz", "replace_all": true }),
    );
    let ok_rep = bridge.execute_ui_action(&exact_rep, &mut client, &mut ui);
    assert!(ok_rep.ok);
    assert_eq!(ok_rep.payload["text"], "baz bar baz");

    let read_back = env_action("draft.read_back", json!({ "draft_id": draft_id }));
    let rb_resp = bridge.execute_ui_action(&read_back, &mut client, &mut ui);
    assert!(rb_resp.ok);
    assert_eq!(rb_resp.payload["text"], "baz bar baz");
    assert_eq!(rb_resp.payload["literal"], true);
}

#[test]
fn voice_feedback_tracks_full_spoken_lifecycle_and_stays_bounded() {
    use rig_native_voice::{
        CutSupportKind, SealedUtterance, ToolCallSurvival, UtteranceCloseReason,
    };

    let (mut client, _link_a, _link_b) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();

    // Inactive with no error -> rail_line is None.
    assert_eq!(bridge.rail_line(), None);

    // Attach a headless virtual runtime (mic stays off until explicitly enabled).
    let virtual_audio = Arc::new(VirtualAudioBackend::new());
    let handle = VoiceRuntime::spawn_virtual_detached(
        VoiceRuntimeConfig {
            initial_mic_mode: MicMode::Off,
            initial_profile: None,
            ..VoiceRuntimeConfig::default()
        },
        virtual_audio,
    )
    .expect("spawn virtual voice runtime");
    bridge.attach_handle(handle);

    // 1. Connecting -> Ready.
    bridge.apply_output_event(
        VoiceOutputEvent::ProviderSwitched {
            from: None,
            to: VoiceProviderKind::GptLive,
            preserved_utterances: 0,
            preserved_marks: 0,
        },
        &mut client,
        &mut ui,
    );
    let connecting_rail = bridge.rail_line().expect("active rail line");
    assert!(
        connecting_rail.contains("gpt_live connecting"),
        "{connecting_rail}"
    );

    bridge.apply_output_event(
        VoiceOutputEvent::Ready {
            provider: VoiceProviderKind::GptLive,
            session_id: Some("sess-live".to_owned()),
            model: "gpt-realtime".to_owned(),
            cut_support: CutSupportKind::Provider,
            tool_call_survival: ToolCallSurvival::ClientRetiredBackendSurvivesCut,
        },
        &mut client,
        &mut ui,
    );
    assert!(bridge.status().provider_ready);
    assert!(bridge.last_error.is_none());
    assert!(client.notes.last().is_some_and(|n| n.contains("ready")));
    let ready_rail = bridge.rail_line().expect("ready rail line");
    assert!(ready_rail.contains("gpt_live ready"), "{ready_rail}");

    // 2. Local speech detected (SpeechStart -> SpeechEnd before captions).
    bridge.apply_output_event(
        VoiceOutputEvent::MicActivity {
            activity: VoiceActivity::SpeechStart,
            at_ms: 100,
        },
        &mut client,
        &mut ui,
    );
    assert!(bridge.status().local_speaking);
    assert!(bridge.rail_line().unwrap().starts_with("HEARING"));
    assert!(
        client
            .notes
            .last()
            .is_some_and(|n| n.contains("hearing speech"))
    );

    bridge.apply_output_event(
        VoiceOutputEvent::MicActivity {
            activity: VoiceActivity::SpeechEnd,
            at_ms: 450,
        },
        &mut client,
        &mut ui,
    );
    assert!(!bridge.status().local_speaking);
    assert!(
        client
            .notes
            .last()
            .is_some_and(|n| n.contains("processing speech"))
    );

    // 3. Live Heard deltas accumulate cleanly and update the note in place.
    bridge.apply_output_event(
        VoiceOutputEvent::MicActivity {
            activity: VoiceActivity::SpeechStart,
            at_ms: 600,
        },
        &mut client,
        &mut ui,
    );
    let notes_before_deltas = client.notes.len();
    for delta in ["what ", "are my ", "agents ", "doing?"] {
        bridge.apply_output_event(
            VoiceOutputEvent::Heard {
                text: delta.to_owned(),
                done: false,
            },
            &mut client,
            &mut ui,
        );
    }
    assert_eq!(
        bridge.last_heard.as_deref(),
        Some("what are my agents doing?")
    );
    assert_eq!(client.notes.len(), notes_before_deltas);
    assert!(
        client
            .notes
            .last()
            .is_some_and(|n| n.contains("what are my agents doing?"))
    );
    // SpeechEnd after caption must preserve the live caption note.
    bridge.apply_output_event(
        VoiceOutputEvent::MicActivity {
            activity: VoiceActivity::SpeechEnd,
            at_ms: 900,
        },
        &mut client,
        &mut ui,
    );
    assert!(
        client
            .notes
            .last()
            .is_some_and(|n| n.contains("what are my agents doing?"))
    );

    bridge.apply_output_event(
        VoiceOutputEvent::UtteranceSealed(SealedUtterance {
            id: UtteranceId(1),
            text: "what are my agents doing?".to_owned(),
            provider: VoiceProviderKind::GptLive,
            provenance: UtteranceProvenance::LocalSpeech,
            close_reason: UtteranceCloseReason::Quiet,
            onset_context: None,
            sealed_at_ms: 950,
        }),
        &mut client,
        &mut ui,
    );
    assert_eq!(
        bridge.last_heard.as_deref(),
        Some("what are my agents doing?")
    );

    // 4. Dispatched action & outcome note (both ok and err).
    let create = env_action("draft.create", json!({ "text": "check status" }));
    let create_resp = bridge.execute_ui_action(&create, &mut client, &mut ui);
    assert!(create_resp.ok);
    assert_eq!(
        client.notes.last().map(String::as_str),
        Some("voice → draft.create ok")
    );
    assert!(
        bridge
            .rail_line()
            .unwrap()
            .contains("voice → draft.create ok")
    );

    let bad_stop = env_action("worker.stop_turn", json!({}));
    let bad_resp = bridge.execute_ui_action(&bad_stop, &mut client, &mut ui);
    assert!(!bad_resp.ok);
    assert_eq!(
        client.notes.last().map(String::as_str),
        Some("voice → worker.stop_turn err (explicit_recipient_required)")
    );

    // 5. Assistant speaking -> Said deltas -> ReplyEnded.
    bridge.apply_output_event(
        VoiceOutputEvent::ReplyStarted { reply: 1 },
        &mut client,
        &mut ui,
    );
    assert!(bridge.status().assistant_speaking);
    assert!(bridge.rail_line().unwrap().starts_with("SPEAKING"));
    bridge.apply_output_event(
        VoiceOutputEvent::Said {
            reply: 1,
            text: "Builder is ".to_owned(),
            done: false,
        },
        &mut client,
        &mut ui,
    );
    bridge.apply_output_event(
        VoiceOutputEvent::Said {
            reply: 1,
            text: "running tests.".to_owned(),
            done: false,
        },
        &mut client,
        &mut ui,
    );
    assert_eq!(
        bridge.last_said.as_deref(),
        Some("Builder is running tests.")
    );
    assert!(
        client
            .notes
            .last()
            .is_some_and(|n| n.contains("Builder is running tests."))
    );
    bridge.apply_output_event(
        VoiceOutputEvent::ReplyEnded {
            reply: 1,
            status: "completed".to_owned(),
            reason: "done".to_owned(),
        },
        &mut client,
        &mut ui,
    );
    assert!(!bridge.status().assistant_speaking);

    // 6. Actionable errors (missing key, provider refused, mic unavailable).
    bridge.apply_output_event(
        VoiceOutputEvent::Error {
            message: "missing API credentials for provider `GptLive`".to_owned(),
        },
        &mut client,
        &mut ui,
    );
    assert!(
        bridge
            .last_error
            .as_deref()
            .unwrap()
            .contains("OPENAI_API_KEY")
    );
    assert!(bridge.rail_line().unwrap().contains("OPENAI_API_KEY"));

    bridge.apply_output_event(
        VoiceOutputEvent::Error {
            message: "HTTP 401 Unauthorized: invalid_api_key".to_owned(),
        },
        &mut client,
        &mut ui,
    );
    assert!(
        bridge
            .last_error
            .as_deref()
            .unwrap()
            .contains("provider refused")
    );

    bridge.apply_output_event(
        VoiceOutputEvent::Error {
            message: "audio device unavailable: no default microphone".to_owned(),
        },
        &mut client,
        &mut ui,
    );
    assert!(
        bridge
            .last_error
            .as_deref()
            .unwrap()
            .contains("mic unavailable")
    );

    // 7. Notes stay strictly bounded even under sustained event volume.
    for i in 0..40 {
        bridge.apply_output_event(
            VoiceOutputEvent::MarkSet(rig_native_voice::UtteranceMark {
                id: rig_native_voice::MarkId(i),
                name: None,
                after_utterance: None,
                created_at_ms: i,
            }),
            &mut client,
            &mut ui,
        );
    }
    assert!(client.notes.len() <= MAX_CLIENT_NOTES);

    bridge.detach_and_shutdown();
    assert_eq!(bridge.rail_line(), None);
}

#[test]
fn voice_feedback_never_leaks_secret_picker_content() {
    let (mut client, link_a, _link_b) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();

    link_a.push(Event::State {
        incarnation: "inc-1".to_owned(),
        seq: 2,
        state: make_state(
            vec![make_agent("a-main", "main", true, false)],
            vec![Picker {
                id: "sec-1".to_owned(),
                revision: 1,
                agent: Some("a-main".to_owned()),
                title: "API token".to_owned(),
                body: "secret-picker-body-xyz".to_owned(),
                items: vec![PickerItem {
                    label: "sk-secret-item-999".to_owned(),
                    detail: Some("secret-detail-888".to_owned()),
                    more: None,
                    checked: false,
                    parent: None,
                }],
                selected: 0,
                free_text: true,
                multiple: false,
                secret: true,
                truncated: false,
            }],
        ),
    });
    let _ = client.poll();

    bridge.apply_output_event(
        VoiceOutputEvent::Heard {
            text: "my-secret-passphrase".to_owned(),
            done: true,
        },
        &mut client,
        &mut ui,
    );
    assert!(bridge.last_heard.is_none());
    let all_notes = client.notes.join("\n");
    assert!(!all_notes.contains("my-secret-passphrase"), "{all_notes}");
    assert!(all_notes.contains("<redacted>"), "{all_notes}");

    let bad_pick = env_action("picker.select", json!({ "text": "spoken-token-secret" }));
    let resp = bridge.execute_ui_action(&bad_pick, &mut client, &mut ui);
    assert!(!resp.ok);
    assert_eq!(resp.payload["error_kind"], "secret_picker_voice_forbidden");
    let all_notes = client.notes.join("\n");
    assert!(!all_notes.contains("spoken-token-secret"), "{all_notes}");
    assert!(!all_notes.contains("sk-secret-item-999"), "{all_notes}");

    let overview = env_action("agents.overview", json!({}));
    let ov_resp = bridge.execute_ui_action(&overview, &mut client, &mut ui);
    assert!(ov_resp.ok, "{ov_resp:?}");
    let serialized = ov_resp.payload.to_string();
    assert!(!serialized.contains("secret-picker-body-xyz"));
    assert!(!serialized.contains("sk-secret-item-999"));
    assert!(!serialized.contains("secret-detail-888"));
    assert!(serialized.contains("<redacted>"));
}

#[test]
fn agents_overview_and_session_inspect_summarize_activity_pickers_requests_desktops_and_bounds() {
    use rig_session_protocol::{Live, LiveCall};

    let (mut client, link_a, link_b) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();

    // Enrich s1 with a live running tool call on `builder` and a long multi-line
    // text reply on `main`, plus an extra agent with a committed tool call.
    let mut main_agent = make_agent("a-main", "main", true, false);
    main_agent.items[0].blocks = vec![Block::Text {
        text: format!("first line\n{}", "x".repeat(260)),
    }];

    let mut builder_agent = make_agent("a-worker", "builder", false, true);
    builder_agent.live = Some(Live {
        blocks: Vec::new(),
        calls: vec![LiveCall {
            id: "call-1".to_owned(),
            name: "shell".to_owned(),
            status: CallStatus::Running,
            progress: Some("cargo test -p rig-canvas".to_owned()),
        }],
        truncated: false,
    });

    let mut reviewer_agent = make_agent("a-rev", "reviewer", false, false);
    reviewer_agent.model = Some("claude-sonnet".to_owned());
    reviewer_agent.items[0].blocks = vec![Block::ToolCall {
        id: "tc-1".to_owned(),
        name: "edit".to_owned(),
        arguments: "{}".to_owned(),
        status: CallStatus::Done,
        output: Some("ok".to_owned()),
    }];

    link_a.push(Event::State {
        incarnation: "inc-1".to_owned(),
        seq: 2,
        state: make_state(
            vec![main_agent, builder_agent, reviewer_agent],
            vec![Picker {
                id: "pick-1".to_owned(),
                revision: 4,
                agent: Some("a-main".to_owned()),
                title: "Choose mode".to_owned(),
                body: "Pick build mode".to_owned(),
                items: (0..40)
                    .map(|i| PickerItem {
                        label: format!("opt-{i}"),
                        detail: None,
                        more: None,
                        checked: false,
                        parent: None,
                    })
                    .collect(),
                selected: 0,
                free_text: false,
                multiple: false,
                secret: false,
                truncated: false,
            }],
        ),
    });
    let _ = client.poll();

    // Create a pending request on s1 and open a split desktop pane for builder.
    let cmd = env_action("command.run", json!({ "line": "owner:model gpt-5" }));
    assert!(bridge.execute_ui_action(&cmd, &mut client, &mut ui).ok);

    let mut desk = env_action("view.desktop", json!({ "split": "right" }));
    desk.recipient = Some(ActionRecipient {
        session: Some("s1".to_owned()),
        agent: Some("a-worker".to_owned()),
        ..ActionRecipient::default()
    });
    assert!(bridge.execute_ui_action(&desk, &mut client, &mut ui).ok);

    let ov = env_action("agents.overview", json!({}));
    let resp = bridge.execute_ui_action(&ov, &mut client, &mut ui);
    assert!(resp.ok, "{resp:?}");

    assert_eq!(resp.payload["counts"]["sessions"], 2);
    assert_eq!(resp.payload["counts"]["agents"], 4);
    assert_eq!(resp.payload["counts"]["working"], 2);
    assert_eq!(resp.payload["counts"]["idle"], 2);
    assert_eq!(resp.payload["counts"]["open_pickers"], 1);
    assert_eq!(resp.payload["counts"]["pending_requests"], 1);

    let sessions = resp.payload["sessions"].as_array().unwrap();
    let s1 = sessions.iter().find(|s| s["id"] == "s1").unwrap();
    let s2 = sessions.iter().find(|s| s["id"] == "s2").unwrap();
    assert_eq!(s1["ephemeral"], false);
    assert_eq!(s2["ephemeral"], true);
    assert_eq!(s1["pending_requests"].as_array().unwrap().len(), 1);
    assert_eq!(s1["open_pickers"][0]["items"].as_array().unwrap().len(), 32);
    assert_eq!(s1["open_pickers"][0]["items_omitted"], 8);

    let s1_agents = s1["agents"].as_array().unwrap();
    let a_main = s1_agents.iter().find(|a| a["id"] == "a-main").unwrap();
    let a_builder = s1_agents.iter().find(|a| a["id"] == "a-worker").unwrap();
    let a_rev = s1_agents.iter().find(|a| a["id"] == "a-rev").unwrap();

    assert_eq!(a_main["state"], "idle");
    let main_activity = a_main["last_activity"].as_str().unwrap();
    assert!(
        main_activity.chars().count() <= MAX_ACTIVITY_SUMMARY_CHARS,
        "activity exceeded 160 chars: {}",
        main_activity.chars().count()
    );
    assert!(main_activity.ends_with('…'));

    assert_eq!(a_builder["state"], "working");
    assert_eq!(a_builder["turn"], "turn-a-worker");
    assert_eq!(a_builder["model"], "gpt-5");
    assert!(
        a_builder["last_activity"]
            .as_str()
            .unwrap()
            .starts_with("tool shell (running)")
    );
    assert_eq!(a_builder["desktop"]["pane_open"], true);
    assert!(a_builder["desktop"]["exists"].is_null());

    assert_eq!(a_rev["model"], "claude-sonnet");
    assert_eq!(a_rev["last_activity"], "tool edit (done)");
    assert_eq!(a_rev["desktop"]["pane_open"], false);

    // session.inspect also exposes the enriched agent summary and pending requests.
    let insp = env_action("session.inspect", json!({}));
    let insp_resp = bridge.execute_ui_action(&insp, &mut client, &mut ui);
    assert!(insp_resp.ok, "{insp_resp:?}");
    let insp_s1 = insp_resp.payload["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["id"] == "s1")
        .unwrap();
    assert_eq!(insp_s1["pending_requests"].as_array().unwrap().len(), 1);
    assert!(insp_s1["agents"].as_array().unwrap().iter().all(|a| {
        a["last_activity"]
            .as_str()
            .is_some_and(|s| s.chars().count() <= 160)
    }));

    // Bounding law: > MAX_OVERVIEW_AGENTS_PER_SESSION agents on s2 are capped and reported.
    let many_agents: Vec<Agent> = (0..30)
        .map(|i| {
            make_agent(
                &format!("b-{i}"),
                &format!("worker-{i}"),
                i == 0,
                i % 2 == 0,
            )
        })
        .collect();
    link_b.push(Event::State {
        incarnation: "inc-2".to_owned(),
        seq: 2,
        state: make_state(many_agents, Vec::new()),
    });
    let _ = client.poll();

    let bounded = bridge.execute_ui_action(
        &env_action("agents.overview", json!({ "session": "s2" })),
        &mut client,
        &mut ui,
    );
    assert!(bounded.ok);
    let s2_bounded = &bounded.payload["sessions"][0];
    assert_eq!(
        s2_bounded["agents"].as_array().unwrap().len(),
        MAX_OVERVIEW_AGENTS_PER_SESSION
    );
    assert_eq!(s2_bounded["agents_omitted"], 6);
    assert_eq!(s2_bounded["ephemeral"], true);
}

#[test]
fn voice_coverage_reaches_panes_desktop_sessions_connect_detach_model_pickers_stop_switch_hush() {
    use crate::client::Job;

    let (mut client, link_a, link_b) = setup_client_with_two_sessions();
    let mut ui = ClientUi::default();
    let mut bridge = VoiceBridge::default();

    // 1. Show an agent & cross-session ambiguity / focus.
    let show_builder = env_action("command.run", json!({ "line": "client:agent builder" }));
    assert!(
        bridge
            .execute_ui_action(&show_builder, &mut client, &mut ui)
            .ok
    );
    assert_eq!(
        client.focused_agent().map(|r| r.agent),
        Some("a-worker".to_owned())
    );

    let show_main = env_action("view.focus", json!({ "session": "s1", "agent": "main" }));
    assert!(
        bridge
            .execute_ui_action(&show_main, &mut client, &mut ui)
            .ok
    );
    assert_eq!(
        client.focused_agent().map(|r| r.agent),
        Some("a-main".to_owned())
    );

    // 2. Split, focus direction, scroll, search, and close panes immediately.
    assert!(
        bridge
            .execute_ui_action(
                &env_action("view.focus", json!({ "split": "right" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        bridge
            .execute_ui_action(
                &env_action("view.focus", json!({ "direction": "left" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        bridge
            .execute_ui_action(
                &env_action("view.focus", json!({ "scroll": "top" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        bridge
            .execute_ui_action(
                &env_action("view.focus", json!({ "scroll": "half_down" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        bridge
            .execute_ui_action(
                &env_action("command.run", json!({ "line": "client:search status" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        bridge
            .execute_ui_action(
                &env_action("command.run", json!({ "line": "client:search-next" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        bridge
            .execute_ui_action(
                &env_action("view.focus", json!({ "close": true })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        ui.deferred.is_empty(),
        "scroll/search/pane ops must run immediately"
    );

    // 3. Open an agent's desktop in a split pane.
    let mut open_desk = env_action("view.desktop", json!({ "split": "below" }));
    open_desk.recipient = Some(ActionRecipient {
        session: Some("s1".to_owned()),
        agent: Some("a-worker".to_owned()),
        ..ActionRecipient::default()
    });
    assert!(
        bridge
            .execute_ui_action(&open_desk, &mut client, &mut ui)
            .ok
    );
    assert!(matches!(
        client.panes.as_ref().and_then(|p| p.focused()).map(|p| &p.buffer),
        Some(Buffer::Desktop { session, agent }) if session == "s1" && agent == "a-worker"
    ));

    // 4. New session & connect to a host by alias.
    assert!(
        bridge
            .execute_ui_action(
                &env_action("command.run", json!({ "line": "client:new /tmp/proj" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        bridge
            .execute_ui_action(
                &env_action("command.run", json!({ "line": "client:connect box2" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        client
            .jobs
            .iter()
            .any(|j| matches!(j, Job::Spawn { host: None, .. }))
    );
    assert!(
        client
            .jobs
            .iter()
            .any(|j| matches!(j, Job::Connect { address } if address == "box2"))
    );

    let empty_connect = bridge.execute_ui_action(
        &env_action("command.run", json!({ "line": "client:connect" })),
        &mut client,
        &mut ui,
    );
    assert!(!empty_connect.ok);
    assert_eq!(empty_connect.payload["error_kind"], "invalid_arguments");

    // 5. Worker model picker targeting background session preserves focus!
    let mut model_pick = env_action("command.run", json!({ "line": "client:worker-model" }));
    model_pick.recipient = Some(ActionRecipient {
        session: Some("s2".to_owned()),
        agent: Some("b-main".to_owned()),
        ..ActionRecipient::default()
    });
    let model_resp = bridge.execute_ui_action(&model_pick, &mut client, &mut ui);
    assert!(model_resp.ok, "{model_resp:?}");
    assert!(matches!(
        &link_b.sent()[0].1,
        Op::Command { agent, line } if agent == "b-main" && line == "model"
    ));
    assert_eq!(
        client.focused_agent().map(|r| r.session),
        Some("s1".to_owned())
    );

    // 6. Reopen and dismiss owner picker via `Op::ClosePicker` without conflating client pickers.
    assert!(
        bridge
            .execute_ui_action(
                &env_action("command.run", json!({ "line": "client:owner-picker" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(ui.picker.is_some());

    // A stale `client:` picker_id must never touch the owner picker.
    let wrong_client_dismiss = bridge.execute_ui_action(
        &env_action("picker.dismiss", json!({ "picker_id": "client:99" })),
        &mut client,
        &mut ui,
    );
    assert!(!wrong_client_dismiss.ok);
    assert_eq!(wrong_client_dismiss.payload["error_kind"], "stale_picker");
    assert!(link_a.sent().is_empty());

    // Dismissing with the owner picker id + revision sends Op::ClosePicker.
    let owner_dismiss = bridge.execute_ui_action(
        &env_action(
            "picker.dismiss",
            json!({ "picker_id": "pick-1", "revision": 3 }),
        ),
        &mut client,
        &mut ui,
    );
    assert!(owner_dismiss.ok, "{owner_dismiss:?}");
    assert_eq!(owner_dismiss.payload["scope"], "owner");
    assert!(ui.picker.is_none());
    assert!(matches!(
        &link_a.sent()[0].1,
        Op::ClosePicker { picker, revision: 3 } if picker == "pick-1"
    ));

    // 7. Stop named turn via `worker.stop_turn`.
    let mut stop = env_action("worker.stop_turn", json!({ "turn": "turn-a-worker" }));
    stop.recipient = Some(ActionRecipient {
        session: Some("s1".to_owned()),
        agent: Some("a-worker".to_owned()),
        ..ActionRecipient::default()
    });
    assert!(bridge.execute_ui_action(&stop, &mut client, &mut ui).ok);
    assert!(matches!(
        &link_a.sent()[1].1,
        Op::Stop { agent, turn: Some(t) } if agent == "a-worker" && t == "turn-a-worker"
    ));

    // 8. Switch voice provider & hush.
    assert!(
        bridge
            .execute_ui_action(
                &env_action("voice.switch", json!({ "provider": "gemini_live" })),
                &mut client,
                &mut ui
            )
            .ok
    );
    assert!(
        bridge
            .execute_ui_action(&env_action("voice.hush", json!({})), &mut client, &mut ui)
            .ok
    );
    assert!(
        client
            .voice
            .contains(&VoiceOp::Provider("gemini_live".to_owned()))
    );
    assert!(client.voice.contains(&VoiceOp::Hush));

    // 9. Detach refuses when unsent drafts exist unless `discard` is passed,
    //    and detaching a background session preserves current focus.
    let mut s2_draft = env_action(
        "draft.create",
        json!({ "text": "unsent remote note", "focus": false }),
    );
    s2_draft.recipient = Some(ActionRecipient {
        session: Some("s2".to_owned()),
        agent: Some("b-main".to_owned()),
        ..ActionRecipient::default()
    });
    assert!(bridge.execute_ui_action(&s2_draft, &mut client, &mut ui).ok);

    let mut detach_blocked = env_action("command.run", json!({ "line": "client:detach" }));
    detach_blocked.recipient = Some(ActionRecipient {
        session: Some("s2".to_owned()),
        ..ActionRecipient::default()
    });
    let blocked_resp = bridge.execute_ui_action(&detach_blocked, &mut client, &mut ui);
    assert!(!blocked_resp.ok);
    assert_eq!(blocked_resp.payload["error_kind"], "unsent_drafts");
    assert!(client.slot("s2").is_some());

    let detach_epoch_before = client.remote_detach_epoch;
    let mut detach_ok = env_action("command.run", json!({ "line": "client:detach discard" }));
    detach_ok.recipient = Some(ActionRecipient {
        session: Some("s2".to_owned()),
        ..ActionRecipient::default()
    });
    let detached = bridge.execute_ui_action(&detach_ok, &mut client, &mut ui);
    assert!(detached.ok, "{detached:?}");
    assert!(client.slot("s2").is_none());
    assert_ne!(client.remote_detach_epoch, detach_epoch_before);
    assert_eq!(
        client.focused_agent().map(|r| r.session),
        Some("s1".to_owned())
    );

    // 10. Default voice instructions and tool schema advertise `agents.overview` and `view.desktop`.
    assert!(rig_native_voice::DEFAULT_VOICE_INSTRUCTIONS.contains("agents.overview"));
    assert!(rig_native_voice::DEFAULT_VOICE_INSTRUCTIONS.contains("view.desktop"));
    let ui_tool = rig_native_voice::default_voice_tools()
        .into_iter()
        .find(|t| t.name.as_str() == rig_native_voice::TOOL_RIG_UI_ACTION)
        .expect("rig_ui_action tool definition");
    assert!(ui_tool.description.contains("agents.overview"));
    assert!(ui_tool.description.contains("view.desktop"));
}
