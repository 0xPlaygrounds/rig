//! An agent's title, saved where a library program reads it.

use bevy_ecs::prelude::*;
use bevy_reflect::prelude::*;
use rig_ecs::session_log::ReflectSaved;

/// An agent's title, such as a subagent's task, which names it in views.
/// Saved with the session as a string under rig-memory's `TITLE` (its type
/// path, `rig::title`), so a library program reads it with
/// `SavedAgent::title`.
#[derive(Component, Reflect, Clone, Debug, Default, PartialEq, Eq)]
#[reflect(Component, Saved, Default, Clone, Debug)]
#[type_path = "rig"]
#[type_name = "title"]
pub struct AgentTitle(pub String);

/// Why a new name cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum RenameError {
    #[error("Give the new name.")]
    Empty,
    #[error("`{0}` would read as an agent number. Use a name with a letter in it.")]
    Number(String),
    #[error("A name is at most {NAME_MAX} characters.")]
    Long,
    #[error("That agent is gone.")]
    Gone,
}

/// The longest name an agent can be given.
const NAME_MAX: usize = 40;

/// Normalize the name of an agent before creating or renaming it.
///
/// # Errors
/// Refuses empty, numeric or overly long names.
pub fn checked(name: &str) -> Result<String, RenameError> {
    let name: String = name.chars().filter(|c| !c.is_control()).collect();
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    if name.is_empty() {
        return Err(RenameError::Empty);
    }
    if name.chars().all(|c| c.is_ascii_digit()) {
        return Err(RenameError::Number(name));
    }
    if name.chars().count() > NAME_MAX {
        return Err(RenameError::Long);
    }
    Ok(name)
}

/// Rename a live agent, top-level or a sub-agent, and return the new
/// name. Its number and id stay, so nothing addressed to it moves. The
/// saved title is the name's one owner; `Name` follows it here too, for an
/// app without the subagents plugin.
///
/// # Errors
/// Returns the name validation error or [`RenameError::Gone`] for a retired agent.
pub fn rename(world: &mut World, agent: Entity, name: &str) -> Result<String, RenameError> {
    let name = checked(name)?;
    if world.get::<rig_ecs::agent::Agent>(agent).is_none() {
        return Err(RenameError::Gone);
    }
    world
        .entity_mut(agent)
        .insert((AgentTitle(name.clone()), Name::new(name.clone())));
    Ok(name)
}
