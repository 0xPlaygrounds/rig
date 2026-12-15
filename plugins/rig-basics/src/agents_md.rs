//! The project's instructions ([`AgentsMdPlugin`]): the `AGENTS.md` files
//! of the working directory and each directory above it up to the
//! project's root ([`Project`]), and the user's own `RIG_HOME/AGENTS.md`,
//! as one section of every agent's system prompt.
//!
//! The files are read once, when the agent starts, so the prompt stays the
//! same for the whole session and the provider's prompt cache keeps it. An
//! edit takes effect on `/reload` or `/new`. Without this plugin the system
//! prompt names no instruction file.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use bevy_app::prelude::*;
use bevy_ecs::prelude::*;
use bevy_log::warn;
use rig_ecs::prompt::PromptSection;
use rig_harness::services::{Project, ProjectRoot, RigHome};

/// The file name read in each directory.
pub const FILE_NAME: &str = "AGENTS.md";

/// Adds the `AGENTS.md` files to every agent's system prompt.
#[derive(Default)]
pub struct AgentsMdPlugin;

impl Plugin for AgentsMdPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ProjectRoot>();
    }

    fn finish(&self, app: &mut App) {
        let world = app.world_mut();
        let text = section(&project_paths(world, instruction_files));
        world.spawn((
            Name::new("prompt:project_instructions"),
            PromptSection::new(PromptSection::ORDER_PROJECT, "project_instructions", text),
        ));
    }
}

/// Resolve instructions and skills against the same project at plugin finish.
pub(crate) fn project_paths(
    world: &mut World,
    paths: fn(&Project, &Path, &Path) -> Vec<PathBuf>,
) -> Vec<PathBuf> {
    world.init_resource::<Project>();
    paths(
        world.resource::<Project>(),
        &world.resource::<ProjectRoot>().0,
        RigHome::of(world).root(),
    )
}

/// The `AGENTS.md` files that apply in `dir`, in the order the model reads
/// them: the user's in `home` first, then from the root of `project` down
/// to `dir`, so the nearest comes last. A file reached twice, such as
/// through a symlink, is listed once.
pub fn instruction_files(project: &Project, dir: &Path, home: &Path) -> Vec<PathBuf> {
    let mut places = project.levels(dir);
    places.push(home.to_owned());
    places.reverse();
    let mut files: Vec<PathBuf> = Vec::new();
    let mut seen: Vec<PathBuf> = Vec::new();
    for file in places.into_iter().map(|place| place.join(FILE_NAME)) {
        let Ok(real) = file.canonicalize() else {
            continue;
        };
        if real.is_file() && !seen.contains(&real) {
            seen.push(real);
            files.push(file);
        }
    }
    files
}

/// The prompt section's text: each readable file, with its path. Empty,
/// which leaves the section out, when there is none.
fn section(files: &[PathBuf]) -> String {
    let mut section = String::new();
    for file in files {
        let text = match std::fs::read_to_string(file) {
            Ok(text) if text.trim().is_empty() => continue,
            Ok(text) => text,
            Err(error) => {
                warn!("{} not read: {error}", file.display());
                continue;
            }
        };
        if section.is_empty() {
            section.push_str(
                "Instructions from the user and the project, in AGENTS.md files: the user's own \
                 first, then from the project's root down to the working directory. Follow them. \
                 Where two disagree, the later file wins. The user's explicit request overrides \
                 them all.",
            );
        }
        let _ = write!(
            section,
            "\n\n<file path=\"{}\">\n{}\n</file>",
            file.display(),
            text.trim()
        );
    }
    section
}

#[cfg(test)]
mod tests;
