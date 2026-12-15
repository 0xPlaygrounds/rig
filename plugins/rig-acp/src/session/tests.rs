use super::*;

#[test]
fn a_clients_mcp_servers_go_to_rig_as_written_and_an_sse_one_holds_its_name_refused() {
    let stdio = acp::McpServerStdio::new("files", "/bin/files-mcp")
        .args(vec!["${HOME}".to_owned()])
        .env(vec![
            acp::EnvVariable::new("TOKEN", "first"),
            acp::EnvVariable::new("TOKEN", "${SECRET}"),
        ]);
    // Header names are alike in any case: the last one stands.
    let http = acp::McpServerHttp::new("web", "https://example.com/mcp?k=${KEY}").headers(vec![
        acp::HttpHeader::new("authorization", "Bearer old"),
        acp::HttpHeader::new("Authorization", "Bearer ${TOKEN}"),
    ]);
    let sse = acp::McpServerSse::new("old", "https://example.com/sse");
    let servers = [
        acp::McpServer::Stdio(stdio),
        acp::McpServer::Http(http),
        acp::McpServer::Sse(sse),
    ];
    let added: Vec<_> = servers
        .iter()
        .filter_map(mcp_server)
        .map(|(_, server)| server)
        .collect();
    let named: Vec<_> = added.iter().map(|server| server.name.as_str()).collect();
    assert_eq!(named, ["files", "web", "old"]);
    let specs: Vec<_> = added.into_iter().map(|server| server.spec).collect();
    let expected_stdio = ServerSpec::Stdio {
        command: "/bin/files-mcp".to_owned(),
        args: vec!["${HOME}".to_owned()],
        // A later entry of a name wins, as in an environment.
        env: BTreeMap::from([("TOKEN".to_owned(), "${SECRET}".to_owned())]),
        cwd: None,
    };
    let expected_http = ServerSpec::Http {
        url: "https://example.com/mcp?k=${KEY}".to_owned(),
        // Lowercase, as it goes out.
        headers: BTreeMap::from([("authorization".to_owned(), "Bearer ${TOKEN}".to_owned())]),
    };
    assert_eq!(specs.first(), Some(&Ok(expected_stdio)));
    assert_eq!(specs.get(1), Some(&Ok(expected_http)));
    assert!(
        specs
            .get(2)
            .is_some_and(|spec| spec.as_ref().is_err_and(|why| why.contains("SSE")))
    );
}

#[test]
fn lists_that_start_the_same_servers_run_alike() {
    let stdio = |args: &[&str], env: &[(&str, &str)]| {
        let args = args.iter().map(|arg| (*arg).to_owned()).collect();
        let env = env
            .iter()
            .map(|(name, value)| acp::EnvVariable::new(*name, *value));
        let stdio = acp::McpServerStdio::new("files", "/bin/files-mcp").args(args);
        acp::McpServer::Stdio(stdio.env(env.collect()))
    };
    let http = |headers: &[(&str, &str)]| {
        let headers = headers
            .iter()
            .map(|(name, value)| acp::HttpHeader::new(*name, *value));
        let http = acp::McpServerHttp::new("web", "https://example.com/mcp");
        acp::McpServer::Http(http.headers(headers.collect()))
    };
    let (key, auth, lower) = (
        ("X-Key", "1"),
        ("Authorization", "Bearer t"),
        ("authorization", "Bearer t"),
    );
    let first = running(&[
        stdio(&["a", "b"], &[("X", "1"), ("Y", "2")]),
        http(&[key, auth, lower]),
    ]);
    // Another order of servers, variables and headers, a header's name in
    // another case, and one given twice: the same servers.
    let turned = [
        http(&[lower, auth, ("x-key", "1")]),
        stdio(&["a", "b"], &[("Y", "2"), ("X", "1")]),
    ];
    assert_eq!(running(&turned), first);
    // Arguments in another order, or another value, are other servers.
    let swapped = [
        stdio(&["b", "a"], &[("X", "1"), ("Y", "2")]),
        http(&[key, auth]),
    ];
    assert_ne!(running(&swapped), first);
    let changed = [
        stdio(&["a", "b"], &[("X", "1"), ("Y", "3")]),
        http(&[key, auth]),
    ];
    assert_ne!(running(&changed), first);
}

#[test]
fn a_server_name_for_people_becomes_one_for_tools() {
    for (given, name) in [
        ("files", "files"),
        ("GitHub MCP", "GitHub-MCP"),
        ("files.local", "files-local"),
        ("a__b_", "a_b"),
        ("2fa", "_2fa"),
        ("", "server"),
    ] {
        assert_eq!(server_name(given), name, "{given}");
    }
}

#[test]
fn a_prompt_ends_as_its_last_turn_did_and_a_plugins_stop_is_no_cancel() {
    use rig_harness::rig_core::completion::message::{AssistantMessage, StopReason};

    let answered = |stop| {
        let mut reply = AssistantMessage::new(Vec::new());
        reply.stop = stop;
        TurnOutcome::Answered(Said::Assistant(reply))
    };
    let mut progress = Progress::Following(None);
    progress.ended(&answered(None));
    assert_eq!(
        progress.finish(acp::StopReason::Cancelled).0.ok(),
        Some(acp::StopReason::EndTurn)
    );
    let mut progress = Progress::Following(None);
    progress.ended(&TurnOutcome::Failed(TurnFailure::final_failure("why")));
    progress.ended(&answered(Some(StopReason::Length)));
    assert_eq!(
        progress.finish(acp::StopReason::EndTurn).0.ok(),
        Some(acp::StopReason::MaxTokens)
    );
    let mut progress = Progress::Following(None);
    progress.ended(&answered(Some(StopReason::Length)));
    progress.cancel(None);
    assert_eq!(
        progress.finish(acp::StopReason::EndTurn).0.ok(),
        Some(acp::StopReason::Cancelled)
    );
    let compacted = StopCause::Plugin {
        by: "compaction".to_owned(),
        why: "compacted".to_owned(),
    };
    assert_eq!(stopped(&compacted), acp::StopReason::EndTurn);
    assert_eq!(stopped(&StopCause::User), acp::StopReason::Cancelled);
    let exit = StopCause::Exit("the run ended".to_owned());
    assert_eq!(stopped(&exit), acp::StopReason::Cancelled);
}

#[test]
fn cancellation_overrides_a_failure_before_or_after_it_but_exit_alone_does_not() {
    use acp::StopReason::{Cancelled, EndTurn};
    let failure = TurnOutcome::Failed(TurnFailure::final_failure("why"));
    let mut failed = Progress::Following(None);
    failed.ended(&failure);
    assert!(failed.finish(Cancelled).0.is_err());
    for before in [false, true] {
        let mut prompt = Progress::Following(None);
        if before {
            prompt.cancel(None);
        }
        prompt.ended(&failure);
        if !before {
            prompt.cancel(None);
        }
        assert_eq!(prompt.finish(EndTurn).0.ok(), Some(Cancelled));
    }
    assert_eq!(
        Progress::Following(None).finish(EndTurn).0.ok(),
        Some(EndTurn)
    );
    assert_eq!(
        Progress::Following(None).finish(Cancelled).0.ok(),
        Some(Cancelled)
    );
}

#[test]
fn a_reasoning_budget_set_by_hand_is_shown_as_itself() {
    use bevy_ecs::system::RunSystemOnce;
    use rig_harness::rig_core::catalog::{Catalog, Connector};
    use rig_harness::rig_core::completion::Reasoning;

    let mut world = World::new();
    world.insert_resource(Models(Connector::new(Catalog::builtin().clone())));
    // The current value of the reasoning option, and the values offered.
    let mut shown = |tokens| {
        let agent = world
            .spawn((
                ModelChoice("anthropic/claude-haiku-4-5".to_owned()),
                ReasoningSetting(Some(Reasoning::Budget { tokens })),
            ))
            .id();
        let options = world.run_system_once(move |options: options::Options| options.of(agent));
        let options = serde_json::to_value(options.unwrap_or_default()).unwrap_or_default();
        let reasoning = options.get(1).cloned().unwrap_or_default();
        let current = reasoning.get("currentValue").cloned().unwrap_or_default();
        let offered = reasoning
            .get("options")
            .and_then(|offered| offered.as_array());
        let values = offered.into_iter().flatten();
        let values = values.filter_map(|offered| offered.get("value")?.as_str());
        (current, values.map(str::to_owned).collect::<Vec<_>>())
    };
    let (current, values) = shown(4096);
    assert_eq!(current, "4096 tokens", "{values:?}");
    assert_eq!(values.last().map(String::as_str), Some("4096 tokens"));
    let (current, values) = shown(16384);
    assert_eq!(current, "high");
    assert_eq!(values, ["default", "off", "low", "medium", "high"]);
}

#[test]
fn startup_wait_returns_signal_exit_reason_when_interrupted() {
    let (_sender, requests) = async_channel::bounded::<Request>(4);
    let deadline = Instant::now() + Duration::from_secs(5);
    let signalled = wait_for_open(&requests, &|| true, deadline);
    assert!(matches!(signalled, Err(ExitReason::Signal)));

    let (sender, requests) = async_channel::bounded::<Request>(4);
    drop(sender);
    let closed = wait_for_open(&requests, &|| false, deadline);
    assert!(matches!(closed, Err(ExitReason::Quit)));
}
