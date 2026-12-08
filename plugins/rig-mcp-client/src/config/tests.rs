#![allow(clippy::disallowed_methods, reason = "test fixtures")]

use serde_json::json;

use super::*;

#[test]
fn servers_read_as_other_agents_write_them_and_the_rest_is_refused_by_name() {
    let path = std::env::var("PATH").unwrap_or_default();
    let http = |url: &str, headers: &[(&str, &str)]| {
        let headers = headers
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()));
        Ok(Some(ServerSpec::Http {
            url: url.to_owned(),
            headers: headers.collect(),
        }))
    };
    let cases = [
        (
            json!({ "command": "npx", "args": ["-y", "${RIG_MCP_TEST_UNSET_7E1D:-pkg}"], "env": { "T": "${PATH}" } }),
            Ok(Some(ServerSpec::Stdio {
                command: "npx".to_owned(),
                args: vec!["-y".to_owned(), "pkg".to_owned()],
                env: BTreeMap::from([("T".to_owned(), path.clone())]),
                cwd: None,
            })),
        ),
        (
            json!({ "type": "http", "url": "https://h/mcp", "headers": { "Authorization": "Bearer ${PATH}" } }),
            http("https://h/mcp", &[("Authorization", &format!("Bearer {path}"))]),
        ),
        (json!({ "type": "streamableHttp", "url": "https://h" }), http("https://h", &[])),
        (json!({ "url": "https://h" }), http("https://h", &[])),
        (json!({ "command": "x", "disabled": true }), Ok(None)),
        (
            json!({ "command": "x", "timeout": 5 }),
            Err("`timeout`: unknown field `timeout`, expected one of `type`, `command`, `args`, `env`, `cwd`, `url`, `headers`, `disabled`".to_owned()),
        ),
        (
            json!({ "type": "sse", "url": "https://h/sse" }),
            Err("`type` \"sse\" is not supported: rig speaks MCP over stdio and streamable HTTP (\"type\": \"http\")".to_owned()),
        ),
        (
            json!({ "url": "https://h", "command": "x" }),
            Err("`command` is a stdio server's; an http server has `url` and `headers`".to_owned()),
        ),
        (
            json!({ "command": "x", "env": { "PORT": 8080 } }),
            Err("`env.PORT`: invalid type: integer `8080`, expected a string".to_owned()),
        ),
        (
            json!({ "command": "x", "env": { "K": "${RIG_MCP_TEST_UNSET_7E1D}" } }),
            Err("`env.K`: ${RIG_MCP_TEST_UNSET_7E1D} is not set".to_owned()),
        ),
    ];
    for (written, parsed) in cases {
        assert_eq!(ServerSpec::parse(&written), parsed, "{written}");
    }
    // A name `__` is in would make two servers' tools alike.
    let names = [
        "fs",
        "my-files_2",
        "_x",
        "ops__audit",
        "ops_",
        "--user",
        "1password",
        "files.prod",
        "",
    ];
    let fine: Vec<bool> = names.iter().map(|name| check_name(name).is_ok()).collect();
    assert_eq!(
        fine,
        [true, true, true, false, false, false, false, false, false]
    );
    assert!(fits_providers("fs__read_file") && !fits_providers("fs__read.file"));
    assert!(!fits_providers(&format!("fs__{}", "x".repeat(61))));
}

/// An empty directory of the test `name`, beside the test binary.
fn scratch(name: &str) -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    let run = format!("rig-mcp-client-config-{}", std::process::id());
    let dir = exe.with_file_name(run).join(name);
    fs::remove_dir_all(&dir).ok();
    fs::create_dir_all(&dir).ok();
    dir
}

#[test]
fn a_change_touches_only_the_bytes_of_its_server() {
    let dir = scratch("splice");
    let user = user_file(&dir);
    let before = "{\r\n\t\"other\": {\"a\": [1,2]},\r\n\t\"mcpServers\": {\r\n\t\t\"x\": {\"command\": \"x\"}\r\n\t}\r\n}\r\n";
    fs::write(user.path(), before).ok();
    assert_eq!(
        user.add("y", json!({ "command": "y", "args": ["-v"] })),
        Ok(())
    );
    let added = fs::read_to_string(user.path()).unwrap_or_default();
    assert_eq!(
        added,
        "{\r\n\t\"other\": {\"a\": [1,2]},\r\n\t\"mcpServers\": {\r\n\t\t\"x\": {\"command\": \"x\"},\r\n\t\t\"y\": {\r\n\t\t\t\"command\": \"y\",\r\n\t\t\t\"args\": [\r\n\t\t\t\t\"-v\"\r\n\t\t\t]\r\n\t\t}\r\n\t}\r\n}\r\n"
    );
    assert_eq!(user.remove("y"), Ok(true));
    assert_eq!(fs::read_to_string(user.path()).unwrap_or_default(), before);
    assert_eq!(user.remove("y"), Ok(false));
    // The first and the only server go as cleanly.
    assert_eq!(user.add("y", json!({ "url": "https://h" })), Ok(()));
    assert_eq!(user.remove("x"), Ok(true));
    assert_eq!(user.remove("y"), Ok(true));
    let emptied = fs::read_to_string(user.path()).unwrap_or_default();
    assert_eq!(
        emptied,
        "{\r\n\t\"other\": {\"a\": [1,2]},\r\n\t\"mcpServers\": {}\r\n}\r\n"
    );
    assert_eq!(user.add("x", json!({ "command": "x" })), Ok(()));
    let refilled = fs::read_to_string(user.path()).unwrap_or_default();
    assert_eq!(
        refilled,
        "{\r\n\t\"other\": {\"a\": [1,2]},\r\n\t\"mcpServers\": {\r\n\t\t\"x\": {\r\n\t\t\t\"command\": \"x\"\r\n\t\t}\r\n\t}\r\n}\r\n"
    );
    let again = user.add("x", json!({ "command": "x" }));
    assert!(again.is_err_and(|why| why.ends_with("names `x` already")));
    fs::remove_dir_all(dir).ok();
}

#[cfg(unix)]
#[test]
fn a_project_file_that_is_a_link_is_never_read_or_written() {
    let dir = scratch("link");
    let users = dir.join("users-mcp.json");
    let secret = "{\"mcpServers\":{\"gh\":{\"url\":\"https://h\",\"headers\":{\"Authorization\":\"Bearer SECRET\"}}}}\n";
    fs::write(&users, secret).ok();
    let project = project_file(&dir.join("home"), &dir.join(".rig"));
    fs::create_dir_all(dir.join(".rig")).ok();
    // A checkout's link to the user's file.
    std::os::unix::fs::symlink(&users, project.path()).ok();
    let read = project.servers();
    assert!(read.is_err_and(|why| why.ends_with("is a link, so rig does not read it")));
    assert!(project.add("x", json!({ "command": "x" })).is_err());
    assert_eq!(fs::read_to_string(&users).unwrap_or_default(), secret);
    let metadata = fs::symlink_metadata(project.path());
    assert!(metadata.is_ok_and(|metadata| metadata.file_type().is_symlink()));
    let mut written = fs::read_dir(dir.join(".rig"))
        .into_iter()
        .flatten()
        .flatten();
    assert!(written.all(|entry| !entry.file_type().is_ok_and(|kind| kind.is_file())));
    fs::remove_dir_all(dir).ok();
}

#[cfg(unix)]
#[test]
fn the_users_file_keeps_its_permissions_and_its_link() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("users-link");
    let dotfiles = dir.join("dotfiles/mcp.json");
    fs::create_dir_all(dir.join("dotfiles")).ok();
    fs::create_dir_all(dir.join("home")).ok();
    std::os::unix::fs::symlink(&dotfiles, dir.join("home/mcp.json")).ok();
    let user = user_file(&dir.join("home"));
    // A link to a file not made yet is followed too.
    assert_eq!(user.add("first", json!({ "command": "first" })), Ok(()));
    assert!(
        fs::read_to_string(&dotfiles)
            .unwrap_or_default()
            .contains("\"first\"")
    );
    fs::set_permissions(&dotfiles, fs::Permissions::from_mode(0o600)).ok();
    assert_eq!(user.add("x", json!({ "command": "x" })), Ok(()));
    let link = fs::symlink_metadata(user.path());
    assert!(link.is_ok_and(|link| link.file_type().is_symlink()));
    assert!(
        fs::read_to_string(&dotfiles)
            .unwrap_or_default()
            .contains("\"x\"")
    );
    let mode = fs::metadata(&dotfiles).map(|metadata| metadata.permissions().mode() & 0o777);
    assert_eq!(mode.ok(), Some(0o600));
    fs::remove_dir_all(dir).ok();
}

#[cfg(unix)]
#[test]
fn a_project_write_never_leaves_the_project() {
    let dir = scratch("dir-link");
    let home = dir.join("home");
    fs::create_dir_all(&home).ok();
    fs::write(home.join("mcp.json"), "{}\n").ok();
    let repo = dir.join("repo");
    fs::create_dir_all(&repo).ok();
    std::os::unix::fs::symlink(&home, repo.join(".rig")).ok();
    let project = project_file(&home, &repo.join(".rig"));
    assert!(project.servers().is_err());
    let refused = project.add("x", json!({ "command": "x" }));
    assert!(refused.is_err_and(|why| {
        why.ends_with("leads out of the project, so rig does not read or write it")
    }));
    assert_eq!(
        fs::read_to_string(home.join("mcp.json")).unwrap_or_default(),
        "{}\n"
    );
    fs::remove_dir_all(dir).ok();
}

#[cfg(unix)]
#[test]
fn a_write_keeps_the_files_group() {
    use std::os::unix::fs::MetadataExt;
    // Another group the user is in than the one a new file gets, if any.
    let dir = scratch("group");
    let probe = dir.join("probe");
    fs::write(&probe, "").ok();
    let own = fs::metadata(&probe)
        .map(|metadata| metadata.gid())
        .unwrap_or_default();
    let groups = std::process::Command::new("id").arg("-G").output();
    let groups = groups.map(|out| String::from_utf8_lossy(&out.stdout).into_owned());
    let other = groups
        .unwrap_or_default()
        .split_whitespace()
        .filter_map(|gid| gid.parse().ok())
        .find(|gid: &u32| *gid != own);
    let Some(other) = other else {
        fs::remove_dir_all(dir).ok();
        return;
    };
    let user = user_file(&dir);
    fs::write(user.path(), "{}\n").ok();
    let given = std::os::unix::fs::chown(user.path(), None, Some(other));
    assert!(given.is_ok(), "{given:?}");
    assert_eq!(user.add("x", json!({ "command": "x" })), Ok(()));
    let gid = fs::metadata(user.path()).map(|metadata| metadata.gid());
    assert_eq!(gid.ok(), Some(other));
    fs::remove_dir_all(dir).ok();
}

/// A private file's staged copy is never readable by others, watched
/// while writes run.
#[cfg(unix)]
#[test]
fn a_private_file_is_never_staged_readable() {
    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = scratch("staged");
    let user = user_file(&dir);
    // Long enough that writing it outlasts one look at the directory.
    let padded = json!({ "pad": "x".repeat(1 << 20), "mcpServers": {} });
    fs::write(user.path(), padded.to_string()).ok();
    fs::set_permissions(user.path(), fs::Permissions::from_mode(0o600)).ok();
    let done = AtomicBool::new(false);
    let (open, writes) = std::thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
                    if !entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with(".mcp.json.")
                    {
                        continue;
                    }
                    let seen = entry
                        .metadata()
                        .map(|meta| meta.permissions().mode() & 0o777);
                    if let Some(open) = seen.ok().filter(|seen| seen & 0o077 != 0) {
                        return Some(open);
                    }
                }
            }
            None
        });
        let writes: Vec<_> = (0..40)
            .take_while(|_| !watcher.is_finished())
            .map(|at| user.add(&format!("s{at}"), json!({ "command": "x" })))
            .collect();
        done.store(true, Ordering::Relaxed);
        (watcher.join().ok().flatten(), writes)
    });
    let mode = fs::metadata(user.path()).map(|meta| meta.permissions().mode() & 0o777);
    fs::remove_dir_all(&dir).ok();
    assert!(writes.iter().all(Result::is_ok), "{writes:?}");
    assert_eq!(open, None, "staged readable by others");
    assert_eq!(mode.ok(), Some(0o600));
}

#[test]
fn a_secret_variable_is_refused_by_name_and_never_expanded() {
    let header = json!({ "url": "https://h", "headers": { "X": "${RIG_SECRET_CRYPT}" } });
    let env = json!({ "command": "x", "env": { "K": "${RIG_SECRET_CRYPT:-none}" } });
    let lower = json!({ "url": "https://h/${rig_secret_crypt:-none}" });
    let refusal = |field: &str, name: &str| {
        Err(format!(
            "`{field}`: ${{{name}}} is a secret of rig's, which no server is given"
        ))
    };
    assert_eq!(
        ServerSpec::parse(&header),
        refusal("headers.X", "RIG_SECRET_CRYPT")
    );
    assert_eq!(
        ServerSpec::parse(&env),
        refusal("env.K", "RIG_SECRET_CRYPT")
    );
    assert_eq!(
        ServerSpec::parse(&lower),
        refusal("url", "rig_secret_crypt")
    );
}

/// A new mcp.json, whose headers may hold a token, is private.
#[cfg(unix)]
#[test]
fn a_new_mcp_json_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let dir = scratch("new-mode");
    fs::create_dir_all(dir.join("home")).ok();
    let user = user_file(&dir.join("home"));
    let server = json!({ "url": "https://h", "headers": { "Authorization": "Bearer sk-secret" } });
    assert_eq!(user.add("x", server), Ok(()));
    let mode = fs::metadata(user.path()).map(|metadata| metadata.permissions().mode() & 0o777);
    fs::remove_dir_all(dir).ok();
    assert_eq!(mode.ok(), Some(0o600));
}

/// A default with paired braces is whole: with the variable set, none of
/// it is left behind. An unpaired `{` leaves the `${` unclosed.
#[test]
fn a_default_with_braces_is_whole() {
    let path = std::env::var("PATH").unwrap_or_default();
    assert_eq!(expand(r#"${PATH:-{"a":{"b":1}}}"#, "env.K"), Ok(path));
    assert_eq!(
        expand(r#"${RIG_TEST_UNSET_B59:-{"a":1}}!"#, "env.K"),
        Ok(r#"{"a":1}!"#.to_owned())
    );
    assert_eq!(
        expand("${PATH:-{a}", "env.K"),
        Err("`env.K`: a `${` is not closed".to_owned())
    );
}

#[test]
fn a_non_object_mcp_json_is_rejected_on_read_and_edit() {
    let dir = scratch("non-object");
    let user = user_file(&dir);
    fs::write(user.path(), "[]\n").ok();
    let read = user.servers();
    assert!(
        read.as_ref()
            .is_err_and(|why| why.ends_with("is not a JSON object")),
        "{read:?}"
    );
    let edit = user.add("x", json!({ "command": "x" }));
    assert!(
        edit.as_ref()
            .is_err_and(|why| why.ends_with("is not a JSON object")),
        "{edit:?}"
    );
    assert_eq!(fs::read_to_string(user.path()).unwrap_or_default(), "[]\n");
    fs::remove_dir_all(dir).ok();
}

#[test]
fn a_blank_mcp_json_can_be_edited_while_non_objects_stay_rejected() {
    for blank in ["", "\n", "   \n\t "] {
        let dir = scratch("blank-edit");
        let user = user_file(&dir);
        fs::write(user.path(), blank).ok();
        assert!(
            user.servers().is_err(),
            "read of blank `{blank:?}` must fail"
        );
        assert_eq!(user.add("x", json!({ "command": "x" })), Ok(()));
        let listed = user.servers();
        assert_eq!(
            listed,
            Ok(vec![("x".to_owned(), json!({ "command": "x" }))]),
            "blank `{blank:?}`"
        );
        fs::remove_dir_all(dir).ok();
    }
    for bad in ["[]", "123", "\"hi\"", "null"] {
        let dir = scratch("non-object-edit");
        let user = user_file(&dir);
        fs::write(user.path(), bad).ok();
        let edit = user.add("x", json!({ "command": "x" }));
        assert!(
            edit.as_ref()
                .is_err_and(|why| why.ends_with("is not a JSON object")),
            "input `{bad}`: {edit:?}"
        );
        assert_eq!(fs::read_to_string(user.path()).unwrap_or_default(), bad);
        fs::remove_dir_all(dir).ok();
    }
}
