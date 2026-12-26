use rig_harness::rig_memory::{DirFiles, MemoryStore};
use serde_json::json;

use super::*;

#[test]
fn an_answer_keeps_the_answers_another_rig_gave_since() {
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.with_file_name(format!("rig-mcp-approvals-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    let data = PluginData {
        session: Arc::new(MemoryStore::default()),
        project: Arc::new(DirFiles::new(dir.join("project"))),
        user: Arc::new(DirFiles::new(dir.join("user"))),
    };
    let open = || Approvals::read(Some(&data), Path::new("/repo"), dir.join("mcp.lock"));
    let (a, b) = (json!({ "command": "a" }), json!({ "command": "b" }));
    let mut first = open();
    assert_eq!(first.set("a", a.clone(), true), Ok(()));
    let (mut one, mut other) = (open(), open());
    assert_eq!(one.set("a", a.clone(), false), Ok(()));
    assert_eq!(other.set("b", b.clone(), true), Ok(()));
    let now = open();
    assert_eq!(
        (now.answer("a", &a), now.answer("b", &b)),
        (Some(false), Some(true))
    );
    // Another project's file, or a changed server, is no answer.
    let elsewhere = Approvals::read(Some(&data), Path::new("/other"), dir.join("mcp.lock"));
    assert_eq!(elsewhere.answer("b", &b), None);
    assert_eq!(
        now.answer("b", &json!({ "command": "b", "args": ["x"] })),
        None
    );
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn without_mcp_servers_it_adds_nothing() {
    let mut app = App::new();
    app.add_plugins(McpApprovalPlugin);
    app.finish();
    assert!(!app.is_plugin_added::<crate::mcp_client::McpCorePlugin>());
    let world = app.world_mut();
    let mut names = world.query::<&Name>();
    assert!(
        names
            .iter(world)
            .all(|name| name.as_str() != "/mcp-approve"),
        "/mcp-approve is a command"
    );
}

#[test]
fn corrupt_approvals_file_is_not_overwritten_on_set() {
    let exe = std::env::current_exe().unwrap_or_default();
    let dir = exe.with_file_name(format!("rig-mcp-approvals-corrupt-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    let project_files = Arc::new(DirFiles::new(dir.join("project")));
    let corrupt = b"{ not valid json";
    assert!(project_files.write_file(FILE, corrupt).is_ok());
    let data = PluginData {
        session: Arc::new(MemoryStore::default()),
        project: project_files.clone(),
        user: Arc::new(DirFiles::new(dir.join("user"))),
    };
    let server = json!({ "command": "a" });
    let mut approvals = Approvals::read(Some(&data), Path::new("/repo"), dir.join("mcp.lock"));
    let result = approvals.set("a", server.clone(), true);
    assert!(result.is_err(), "corrupt approvals file must fail set()");
    assert_eq!(
        project_files.read_file(FILE).ok().as_deref(),
        Some(corrupt.as_slice()),
        "corrupt approvals file must stay byte-for-byte intact"
    );
    assert_eq!(
        approvals.answer("a", &server),
        None,
        "in-memory approvals must not be mutated after failed set()"
    );
    std::fs::remove_dir_all(dir).ok();
}
