#![allow(clippy::expect_used)]

use super::*;
use crate::client::{VoiceOp, picker::Picker};

#[test]
fn control_uses_canvas_actions_and_never_falls_through_to_an_owner() {
    let mut client = NativeClient::default();
    let mut ui = ClientUi::default();
    let bridge = VoiceBridge::default();
    for line in [
        ":owner:reload",
        "/reload",
        ":invoke foo",
        ":voice maybe",
        ":voice on",
        ":voice-provider bad",
    ] {
        assert!(!execute(line, &mut client, &mut ui, &bridge).starts_with("ok "));
    }
    assert!(client.voice.is_empty());
    assert!(client.reload.is_none());
    for line in [":voice-provider grok", ":voice off", ":client:reload"] {
        assert!(execute(line, &mut client, &mut ui, &bridge).starts_with("ok "));
    }
    assert_eq!(
        client.voice,
        [VoiceOp::Provider("grok".into()), VoiceOp::Listen(false)]
    );
    assert_eq!(client.reload, Some(true));
    ui.picker = Some(Picker::client("private", Vec::new()));
    assert!(!execute(":reload cancel", &mut client, &mut ui, &bridge).starts_with("ok "));
    assert_eq!(client.reload, Some(true));
    assert!(execute(":voice off", &mut client, &mut ui, &bridge).starts_with("ok "));
    assert!(ui.picker.is_some());
    let status = status(&bridge, &ReloadStatus::Failed);
    assert!(status.contains("reload=failed"));
    assert!(status.contains("mic_open=false"));
    assert!(!status.contains("private"));
}

#[test]
fn socket_round_trip_targets_one_launcher_and_drops_with_the_window() {
    let root = tempfile::tempdir().expect("private home");
    let home = Home::at(root.path());
    let run = home.run(12);
    fs::create_dir_all(run.path()).expect("launcher directory");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let mut control = listen(
        &run,
        &TokioRuntime(runtime.handle().clone()),
        Wake::default(),
    )
    .expect("listen");
    let path = run.path().join(SOCKET);
    assert_eq!(fs::metadata(&path).expect("socket").mode() & 0o777, 0o600);
    assert_eq!(request(&home, &["--list".into()]).expect("list"), "12");
    assert!(request(&home, &["13".into(), "status".into()]).is_err());
    runtime.block_on(async {
        let caller = tokio::task::spawn_blocking(move || {
            request(&home, &["12".into(), ":voice".into(), "on".into()])
        });
        let req = tokio::time::timeout(TIMEOUT, control.inbox.recv())
            .await
            .expect("deadline")
            .expect("request");
        assert_eq!(req.line, ":voice on");
        req.reply.send("ok dispatched".into()).expect("reply");
        assert_eq!(
            caller.await.expect("caller").expect("response"),
            "dispatched"
        );
    });
    drop(control);
    assert!(!path.exists());
}
