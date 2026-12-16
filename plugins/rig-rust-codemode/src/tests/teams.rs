use super::*;
use rig_basics::subagents::{Awaiting, SubagentsPlugin, Subtask};
use rig_core::completion::{CompletionResponse, Usage};
use rig_core::message::{Origin, Text};
use rig_harness::prelude::AgentTitle;
use rig_harness_test_support::{ToolOutputs, log_tool_outputs, reply};

#[derive(Resource, Default)]
struct Briefs(Vec<(String, String)>);

fn remember(
    sent: On<Add<Incoming>>,
    incoming: Query<(&Incoming, &ForAgent)>,
    workers: Query<&AgentTitle, (With<Subtask>, With<NoProgramTools>)>,
    mut briefs: ResMut<Briefs>,
) {
    if let Ok((message, of)) = incoming.get(sent.entity)
        && let Ok(title) = workers.get(of.0)
    {
        briefs.0.push((title.0.clone(), message.text().to_owned()));
    }
}

fn answer(
    mut calls: Query<(&ForAgent, &mut Decision), (ReadyToStart, With<TurnCall>)>,
    workers: Query<&AgentTitle, With<Subtask>>,
) {
    for (of, mut decision) in &mut calls {
        if let Ok(title) = workers.get(of.0) {
            let content = vec![AssistantContent::Text(Text::new(format!(
                "{} verdict",
                title.0
            )))];
            let response = CompletionResponse::new(
                content,
                Usage::default(),
                Origin::new("plugin", "test", "review"),
                json!(null),
            );
            decision.decide(
                Decider::plugin("review"),
                Outcome(Ok(rig_core::effect::Answered::Completion(response.into()))),
            );
        }
    }
}

fn review(root: &Path, plan: &str, blind: bool) {
    let code = format!("{plan}\n{}", include_str!("../../examples/teams/run.rs"));
    let request = utility(root, &code);
    let model = Model::from_stream_turns([calls("rust", CARGO, request), reply("Reviewed.")]);
    let (mut app, wake, parent) = app(root, &model);
    rig_harness::load::<SubagentsPlugin>(&mut app, "rig-basics", "path plugins/rig-basics");
    app.init_resource::<Briefs>()
        .init_resource::<ToolOutputs>()
        .add_observer(remember)
        .add_observer(log_tool_outputs)
        .add_systems(AgentPass, answer.in_set(Stage::Gate));
    app.finish();
    app.update();
    app.world_mut()
        .trigger(Deliver::new(parent, "Review.", DeliveryMode::Queue));
    run_until(&mut app, &wake, |world| {
        world.resource::<ToolOutputs>().0.contains_key("rust")
    });
    use rig_basics::agent_picker::{Evidence, TeamFact};
    let world = app.world_mut();
    let mut facts = world.query::<&TeamFact>();
    let mut declared = Vec::new();
    for fact in facts.iter(world) {
        assert_eq!(fact.evidence, Evidence::Declared);
        assert_eq!(fact.relation, "declared input");
        assert_eq!(
            world.get::<AgentTitle>(fact.to).map(|t| t.0.as_str()),
            Some("shared")
        );
        declared.push(world.get::<AgentTitle>(fact.from).map(|t| t.0.as_str()));
    }
    declared.sort();
    let mut expected = vec![Some("left")];
    if !blind {
        expected.push(Some("right"));
    }
    assert_eq!(declared, expected);
    let text = world
        .resource::<ToolOutputs>()
        .0
        .get("rust")
        .map(String::as_str)
        .unwrap_or_default();
    assert!(
        text.contains("left: left verdict\nright: right verdict") && text.contains("exit code 0"),
        "{text}"
    );
    let briefs = &world.resource::<Briefs>().0;
    assert_eq!(briefs.len(), 3, "{briefs:?}");
    for (role, brief) in briefs {
        assert_eq!(brief.contains("LEFT_ONLY"), role == "left");
        assert_eq!(brief.contains("RIGHT_ONLY"), role == "right");
        assert_eq!(
            brief.contains("shared verdict"),
            role == "left" || (role == "right" && !blind)
        );
    }
    assert!(
        world
            .get::<Awaiting>(parent)
            .is_some_and(|a| a.0.is_empty())
    );
}

#[test]
fn a_program_collects_native_reports_by_role() {
    let root = scratch_dir("rust-codemode-team");
    let plan = include_str!("../../examples/teams/typed.rs");
    review(&root, plan, false);
    let blind = plan.replace("\"right\", Input::Shared", "\"right\", Input::Blind");
    review(&root, &blind, true);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
#[ignore = "builds the Bevy scene example twice with Cargo"]
fn scene_references_control_which_workers_see_the_baseline() {
    let root = scratch_dir("rust-codemode-scene");
    let plan = include_str!("../../examples/teams/bsn.rs");
    let workspace = root.join("rust");
    assert!(project::initialize(&workspace).is_ok());
    let path = workspace.join("Cargo.toml");
    let mut manifest = std::fs::read_to_string(&path).unwrap_or_default();
    for name in ["bevy_app", "bevy_asset", "bevy_ecs", "bevy_scene"] {
        manifest.push_str(&format!("{name} = '=0.20.1'\n"));
    }
    assert!(std::fs::write(path, manifest).is_ok());
    review(&root, plan, false);
    let blind = plan.replace("\"right\", #Shared", "\"right\", #Blind");
    review(&root, &blind, true);
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn guest_delegates_to_different_providers_and_only_the_exhausted_worker_switches() {
    let root = scratch_dir("rust-codemode-routes");
    check_routes(&root, None, &["echo"]);
    check_routes(&root, Some(RunTools::new([CARGO, "task"])), &[]);
    let _ = std::fs::remove_dir_all(root);
}

fn check_routes(root: &Path, run: Option<RunTools>, sibling_tools: &[&str]) {
    use rig_core::test_utils::{MockError, MockStreamEvent};
    use rig_harness::prelude::Settings;
    use rig_harness_test_support::scripted_models;

    let code = r#"fn main() -> Result<(), Box<dyn std::error::Error>> {
        use rig_host::Worker;
        let blind = Worker { model: Some("claude-code/primary"), tools: Some(&[]), ..Worker::default() };
        let normal = Worker { model: Some("muse/other"), ..Worker::default() };
        for denied in ["not_a_registered_tool", "withheld"] {
            let tools = [denied];
            let invalid = Worker { tools: Some(&tools), ..normal };
            assert!(matches!(invalid.delegate("Invalid grant", "Do not run."), Err(rig_host::ToolError::Failed(_))));
        }
        let [left, right] = rig_host::parallel([
            (blind, "left", "Compare."),
            (normal, "right", "Review."),
        ], |(worker, role, prompt)| worker.report(role, prompt, &[]));
        println!("{} / {}", left?.text, right?.text);
        Ok(())
    }"#;
    let parent =
        Model::from_stream_turns([calls("rust", CARGO, utility(root, code)), reply("Done.")]);
    let quota = rig_core::ProviderResponseError::without_status("spent")
        .with_code(Some("quota_exceeded".into()));
    let primary = Model::from_stream_turns([vec![MockStreamEvent::Error(
        MockError::ProviderResponse(quota),
    )]]);
    let fallback = Model::from_stream_turns([reply("replacement")]);
    let other = Model::from_stream_turns([reply("original")]);
    let (mut app, wake) = app_on(&MemoryStore::default());
    if let Some(run) = run {
        app.insert_resource(run);
    }
    app.insert_resource(RigHome(Home::at(root)))
        .insert_resource(scripted_models([
            ("codex/parent", &parent),
            ("claude-code/primary", &primary),
            ("grok-build/next", &fallback),
            ("muse/other", &other),
        ]))
        .insert_resource(Settings::from_toml(
            "[subagents]\ntools = [\"echo\", \"cargo\"]\n[subagent_fallback]\n\"claude-code/primary\" = [\"grok-build/next\"]",
        ))
        .add_plugins((AgentPlugin, SessionLogPlugin, RustCodeModePlugin))
        .add_open_tool("echo", "Echo text.", ToolOptions::default(), echo)
        .add_open_tool("withheld", "Unavailable to this parent.", ToolOptions::default(), echo)
        .init_resource::<ToolOutputs>()
        .add_observer(log_tool_outputs);
    rig_harness::load::<SubagentsPlugin>(&mut app, "rig-basics", "path plugins/rig-basics");
    let access = ToolAccess::only([CARGO, "task", "echo"]);
    let agent = spawn_root(
        app.world_mut(),
        (ModelChoice("codex/parent".into()), access),
    )
    .id();
    app.finish();
    app.update();
    app.world_mut()
        .trigger(Deliver::new(agent, "Review.", DeliveryMode::Queue));
    run_until(&mut app, &wake, |w| {
        w.resource::<ToolOutputs>().0.contains_key("rust")
    });
    let text = app.world().resource::<ToolOutputs>().0.get("rust");
    assert!(
        text.is_some_and(|t| t.contains("replacement / original") && t.contains("exit code 0")),
        "{text:?}"
    );
    let mut parent_tools = vec![CARGO, "task"];
    parent_tools.extend_from_slice(sibling_tools);
    parent_tools.sort_unstable();
    assert_eq!(first_tools(&parent), parent_tools);
    // No worker can inherit cargo from the program. Explicit empty tools
    // survive fallback. The sibling's default echo is subject to the run grant.
    for worker in [&primary, &fallback, &other] {
        assert_eq!(worker.request_count(), 1);
    }
    assert!(first_tools(&primary).is_empty());
    assert!(first_tools(&fallback).is_empty());
    assert_eq!(first_tools(&other), sibling_tools);
}

fn first_tools(model: &Model<MockScript, MockRuntime>) -> Vec<String> {
    let mut tools: Vec<_> = model
        .requests()
        .first()
        .into_iter()
        .flat_map(|request| &request.tools)
        .map(|tool| tool.name.to_string())
        .collect();
    tools.sort_unstable();
    tools
}
