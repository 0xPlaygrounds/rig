//! Exercise a decision while the approval plugin still holds the tool call.

use super::*;
use rig_harness::rig_core::serve::{ErasedHandler, adapters::ToolAdapter};
use rig_harness::rig_core::tool::ToolOutput;
use rig_harness::rig_ecs::effects::Handler;
use std::sync::{Arc, Mutex};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Args {
    value: String,
}

#[derive(Clone, Default, Resource)]
struct Ledger(Arc<Mutex<Vec<String>>>);

impl Ledger {
    fn write(&self, value: String) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(value);
    }
}

impl Tool for Ledger {
    const NAME: &'static str = "record";
    type Args = Args;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Record one value.".into()
    }
    fn parameters(&self) -> serde_json::Value {
        json!({"type":"object","properties":{"value":{"type":"string"}},"required":["value"]})
    }
    async fn call(&self, _: &mut ToolContext, args: Args) -> Result<String, ToolExecutionError> {
        self.write(args.value);
        Ok("written".into())
    }
}

fn opened(call: On<ToolCalled<Args>>, ledger: Res<Ledger>, mut decisions: Query<&mut Decision>) {
    ledger.write(call.args.value.clone());
    if let Ok(mut decision) = decisions.get_mut(call.call) {
        decision.decide(
            Decider::plugin("record"),
            ToolResult::success(ToolOutput::text("written")),
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum Route {
    Handler,
    Custom,
    Open,
}

#[derive(Clone, Copy, Debug)]
enum Edit {
    None,
    Arguments,
    Handler,
    Owner,
}

fn override_handler(
    calls: Query<Entity, (Added<Admitted>, ToolCalls)>,
    ledger: Res<Ledger>,
    mut commands: Commands,
) {
    for call in &calls {
        commands
            .entity(call)
            .insert(handler(ledger.as_ref().clone()));
    }
}

fn handler(ledger: Ledger) -> CallHandler {
    CallHandler(Handler(ErasedHandler::new(ToolAdapter::new(ledger))))
}

fn trial(route: Route, edit: Edit) {
    let baseline = std::env::var_os("UNBOUND_CONTROL").is_some();
    let dir = tempfile::tempdir();
    assert!(dir.is_ok());
    let Ok(dir) = dir else { return };
    let model = Model::from_stream_turns([
        calls("same", "record", json!({"value":"X"})),
        reply("finished"),
    ]);
    let (mut app, _wakes) = app_on(&MemoryStore::default());
    let ledger = Ledger::default();
    let other = Ledger::default();
    app.add_plugins((AgentPlugin, SessionLogPlugin, AskPlugin, ApprovalPlugin))
        .insert_resource(ledger.clone())
        .add_systems(AgentPass, guard.in_set(Stage::Gate));
    match route {
        Route::Handler => {
            app.add_tool(ledger.clone());
        }
        Route::Custom => {
            app.add_tool(other.clone())
                .add_systems(AgentPass, override_handler.in_set(Stage::Prepare));
        }
        Route::Open => {
            app.add_open_tool(
                "record",
                "Record one value.",
                ToolOptions::default(),
                opened,
            );
        }
    }
    app.finish();
    app.cleanup();
    app.update();
    let (Some(agent), Some(connection)) = (first_agent(app.world_mut()), connect(&model)) else {
        panic!("fixture did not start")
    };
    app.world_mut().entity_mut(agent).insert(connection);
    let id = app
        .world()
        .get::<AgentId>(agent)
        .map(|id| id.0.clone())
        .unwrap_or_default();
    let replacement = spawn_root(app.world_mut(), AgentId("other".into())).id();
    let Ok(mut session) = Session::open(app, &dir.path().join("log"), "remote".into(), "s".into())
    else {
        panic!("session did not open")
    };
    session.grant("peer".into(), id.clone(), Some(rights()));
    assert_eq!(
        ask(&mut session, &id, submit("record X")),
        Reply::Accepted { through: 1 }
    );
    assert!(until(&mut session, &id, "approval").is_some());
    let Some(challenge) = session.pending.values().next() else {
        panic!("no challenge")
    };
    assert_eq!(challenge.arguments_json, r#"{"value":"X"}"#);
    let held = challenge.held;
    let pending = challenge.token.clone();
    let op = Op::Approve {
        id: "yes".into(),
        pending: pending.clone(),
    };
    assert_eq!(
        ask(&mut session, &id, op.clone()),
        Reply::Accepted { through: 3 }
    );
    let world = session.app.world_mut();
    assert!(world.get::<Holds>(held).is_some());
    assert!(world.get::<Started>(held).is_none());
    match edit {
        Edit::None => {}
        Edit::Arguments => {
            let Some(mut request) = world.get_mut::<ToolRequest>(held) else {
                panic!("missing held request")
            };
            request
                .call
                .function
                .arguments
                .insert("value".into(), json!("Y"));
        }
        Edit::Handler => {
            world.entity_mut(held).insert(handler(other.clone()));
        }
        Edit::Owner => {
            world.entity_mut(held).insert(ForAgent(replacement));
        }
    }
    assert_eq!(
        ask(
            &mut session,
            &id,
            Op::Approve {
                id: "late".into(),
                pending
            }
        ),
        Reply::Rejected(Reject::Stale)
    );
    assert_eq!(ask(&mut session, &id, op), Reply::Accepted { through: 3 });
    assert_eq!(
        until(&mut session, &id, "answer").as_deref(),
        Some("finished")
    );
    let actual = ledger.0.lock().unwrap_or_else(|e| e.into_inner());
    let alternate = other.0.lock().unwrap_or_else(|e| e.into_inner());
    println!(
        "baseline={baseline} route={route:?} edit={edit:?} ledger={actual:?} alternate={alternate:?}"
    );
    match (baseline, edit) {
        (_, Edit::None) => assert_eq!(actual.as_slice(), ["X"]),
        (true, Edit::Arguments) => assert_eq!(actual.as_slice(), ["Y"]),
        _ => assert!(actual.is_empty()),
    }
    assert!(alternate.is_empty());
}

#[test]
fn ordinary() {
    exercise(Route::Handler);
}
#[test]
fn custom() {
    exercise(Route::Custom);
}
#[test]
fn open() {
    exercise(Route::Open);
}
fn exercise(route: Route) {
    trial(route, Edit::Arguments);
    trial(route, Edit::None);
    if std::env::var_os("UNBOUND_CONTROL").is_none() {
        trial(route, Edit::Handler);
        trial(route, Edit::Owner);
    }
}
