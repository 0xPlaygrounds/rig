//! Operations: what a plugin offers clients to invoke with typed
//! parameters and a typed result. An operation is an entity: its
//! [`Operation`] says what it is and what it takes and gives, and it is
//! the one-shot system that runs it, so despawning it unregisters it. A
//! plugin adds one with [`AppOperationsExt::add_operation`]; the owner
//! lists them all in its state and runs one for [`Op::Invoke`], once per
//! request, like every other request.
//!
//! A client names an operation by scope, name and the revision it saw.
//! The revision is the registration's: it stays while the operation does,
//! and one registered again, as after a reload, has another, so what a
//! client saw before is refused and not run as something else.
//!
//! ```
//! # #[cfg(unix)] {
//! use rig_harness::prelude::*;
//! use rig_owner::operations::{AppOperationsExt, Call, Refused};
//!
//! #[derive(serde::Deserialize, schemars::JsonSchema)]
//! struct Greet {
//!     name: String,
//! }
//!
//! fn greet(In(call): In<Call<Greet>>) -> Result<String, Refused> {
//!     if call.params.name.is_empty() {
//!         return Err(Refused::new("nobody to greet"));
//!     }
//!     Ok(format!("Hello, {}.", call.params.name))
//! }
//!
//! App::new().add_operation("greeter", "greet", "Greet someone", greet);
//! # }
//! ```
//!
//! [`Op::Invoke`]: crate::wire::Op::Invoke

use bevy_ecs::system::SystemId;
use bevy_log::warn;
use rig_harness::prelude::*;
use schemars::{JsonSchema, SchemaGenerator};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::project::cut;
use crate::wire;

/// The most operations listed, and bytes of one's help and of one schema.
/// A longer schema is left out, as null: the operation still runs.
const OPERATIONS: usize = 256;
const HELP: usize = 300;
const SCHEMA: usize = 16 * 1024;
/// The most bytes of all schemas listed; past it the rest are left out.
const SCHEMAS: usize = 256 * 1024;

/// What an operation's system receives: the agent it runs for and its
/// parameters.
#[derive(Clone, Debug)]
pub struct Call<P> {
    pub agent: Entity,
    pub params: P,
}

/// Why an operation did not do what was asked. Nothing was done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused(pub String);

impl Refused {
    pub fn new(why: impl Into<String>) -> Self {
        Self(why.into())
    }
}

/// An operation, on the entity of the one-shot system it runs.
#[derive(Component, Clone, Debug)]
pub struct Operation {
    scope: String,
    name: String,
    help: String,
    /// The JSON Schemas of its parameters and its result.
    params: Value,
    result: Value,
    revision: u64,
}

impl Operation {
    /// Whose it is, such as the plugin's name: names are told apart by it.
    pub fn scope(&self) -> &str {
        &self.scope
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// This registration's revision, unlike that of any other in this
    /// owner.
    pub fn revision(&self) -> u64 {
        self.revision
    }
}

/// On an operation that cannot run now, with why: it stays listed, and is
/// refused with the reason.
#[derive(Component, Clone, Debug)]
pub struct Unavailable(pub String);

/// The revision of the last operation registered.
#[derive(Resource, Default)]
struct Revisions(u64);

/// Runs the entity's system for an agent with JSON parameters, as the
/// types it was registered with.
#[derive(Component, Clone, Copy)]
struct Invoker(fn(&mut World, Entity, Entity, Value) -> Result<Value, Failure>);

/// Why an invocation gave no result.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Failure {
    /// Nothing was done.
    Refused(String),
    /// The system could not run, or its result could not be told.
    Failed(String),
}

fn run<P: DeserializeOwned + 'static, R: Serialize + 'static>(
    world: &mut World,
    system: Entity,
    agent: Entity,
    params: Value,
) -> Result<Value, Failure> {
    let params: P = serde_json::from_value(params)
        .map_err(|error| Failure::Refused(format!("the parameters do not fit: {error}")))?;
    let system = SystemId::<In<Call<P>>, Result<R, Refused>>::from_entity(system);
    let done = world
        .run_system_with(system, Call { agent, params })
        .map_err(|error| Failure::Failed(error.to_string()))?
        .map_err(|refused| Failure::Refused(refused.0))?;
    serde_json::to_value(done).map_err(|error| Failure::Failed(error.to_string()))
}

/// The JSON Schema of `T`.
fn schema<T: JsonSchema>() -> Value {
    SchemaGenerator::default()
        .into_root_schema_for::<T>()
        .to_value()
}

/// Registers operations on an [`App`].
pub trait AppOperationsExt {
    /// Register the operation `name` of `scope`, described by `help`, that
    /// runs `system` with the [`Call`] of each use. Its parameters and
    /// result are described to clients from their types. Refused with a
    /// warning, and `None`, when the scope has an operation of that name:
    /// despawn that one first to replace it.
    fn add_operation<P, R, M>(
        &mut self,
        scope: &str,
        name: &str,
        help: &str,
        system: impl IntoSystem<In<Call<P>>, Result<R, Refused>, M> + 'static,
    ) -> Option<Entity>
    where
        P: DeserializeOwned + JsonSchema + 'static,
        R: Serialize + JsonSchema + 'static;
}

impl AppOperationsExt for App {
    fn add_operation<P, R, M>(
        &mut self,
        scope: &str,
        name: &str,
        help: &str,
        system: impl IntoSystem<In<Call<P>>, Result<R, Refused>, M> + 'static,
    ) -> Option<Entity>
    where
        P: DeserializeOwned + JsonSchema + 'static,
        R: Serialize + JsonSchema + 'static,
    {
        let world = self.world_mut();
        if find(world, scope, name).is_some() {
            warn!("operation not registered: {scope} already has {name}; despawn it to replace it");
            return None;
        }
        let mut revisions = world.get_resource_or_init::<Revisions>();
        revisions.0 += 1;
        let operation = Operation {
            scope: scope.to_owned(),
            name: name.to_owned(),
            help: help.to_owned(),
            params: schema::<P>(),
            result: schema::<R>(),
            revision: revisions.0,
        };
        let entity = world.register_system(system).entity();
        world
            .entity_mut(entity)
            .insert((operation, Invoker(run::<P, R>)));
        Some(entity)
    }
}

/// The operation `name` of `scope`: how to run it, its revision, and why
/// it cannot run now.
fn find(
    world: &mut World,
    scope: &str,
    name: &str,
) -> Option<(Entity, Invoker, u64, Option<String>)> {
    world
        .query::<(Entity, &Operation, &Invoker, Option<&Unavailable>)>()
        .iter(world)
        .find(|(_, operation, ..)| operation.scope == scope && operation.name == name)
        .map(|(entity, operation, invoker, unavailable)| {
            let why = unavailable.map(|unavailable| unavailable.0.clone());
            (entity, *invoker, operation.revision, why)
        })
}

/// Runs the operation `name` of `scope` for `agent`, if it is still the
/// one the caller saw at `revision`.
pub(crate) fn invoke(
    world: &mut World,
    agent: Entity,
    (scope, name, revision): (&str, &str, u64),
    params: Value,
) -> Result<Value, Failure> {
    let Some((system, invoker, current, unavailable)) = find(world, scope, name) else {
        return Err(Failure::Refused(format!(
            "{scope} has no operation {name}"
        )));
    };
    if revision != current {
        return Err(Failure::Refused(format!(
            "{scope} {name} changed since it was shown"
        )));
    }
    if let Some(why) = unavailable {
        return Err(Failure::Refused(why));
    }
    (invoker.0)(world, system, agent, params)
}

/// The operations as clients see them, by scope and name.
pub(crate) fn listed(world: &mut World) -> Vec<wire::Operation> {
    // Schemas are sent while they fit the state's share of a line.
    let mut room = SCHEMAS;
    let mut fit = |schema: &Value| {
        let size = schema.to_string().len();
        if size > SCHEMA.min(room) {
            return Value::Null;
        }
        room -= size;
        schema.clone()
    };
    let mut all: Vec<_> = world
        .query::<(&Operation, Option<&Unavailable>)>()
        .iter(world)
        .map(|(operation, unavailable)| wire::Operation {
            scope: operation.scope.clone(),
            name: operation.name.clone(),
            help: cut(&operation.help, HELP).0,
            revision: operation.revision,
            params: fit(&operation.params),
            result: fit(&operation.result),
            unavailable: unavailable.map(|unavailable| cut(&unavailable.0, HELP).0),
        })
        .collect();
    all.sort_unstable_by(|a, b| (&a.scope, &a.name).cmp(&(&b.scope, &b.name)));
    all.truncate(OPERATIONS);
    all
}
