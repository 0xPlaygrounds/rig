//! The `delete` tool.

use std::path::Path;

use rig_core::completion::ToolAnnotations;
use rig_core::tool::{
    FilesChanged, Scope, Tool, ToolContext, ToolExecutionError, Touches, args_schema,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::fs::{Previous, io_error};
use crate::workspace::{Root, Stat};

/// Deletes a file; a directory is refused. Publishes the file it deleted
/// ([`FilesChanged`]): its [resolved](Root::resolve) path, and how many
/// lines it had.
#[derive(Clone, Debug, Default)]
pub struct Delete {
    /// Where the files are, and the directory a relative path is taken from.
    pub root: Root,
}

/// Arguments of [`Delete`].
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeleteArgs {
    /// The file to delete.
    pub path: String,
}

impl DeleteArgs {
    /// Delete `path`.
    pub fn new(path: impl Into<String>) -> Self {
        Self { path: path.into() }
    }
}

impl Tool for Delete {
    const NAME: &'static str = "delete";
    type Args = DeleteArgs;
    type Output = String;
    type Error = ToolExecutionError;

    fn description(&self) -> String {
        "Delete a file, not with `rm` in `shell`. Directories are refused. A link is deleted \
         itself, not the file it leads to."
            .to_owned()
    }

    fn parameters(&self) -> serde_json::Value {
        args_schema::<DeleteArgs>()
    }

    fn annotations(&self) -> ToolAnnotations {
        crate::changing(false)
    }

    fn footprint(&self, args: &DeleteArgs) -> Touches {
        Touches::Writes(Scope::Paths(vec![self.root.resolve(&args.path)]))
    }

    async fn call(
        &self,
        context: &mut ToolContext,
        args: DeleteArgs,
    ) -> Result<String, ToolExecutionError> {
        let (workspace, resolved) = self.root.plan(&args.path)?;
        // `resolved` is the file a link leads to. What is deleted is the
        // name that was given, in the directory it really is in. A name that
        // does not split there, such as `host:file`, is no link here.
        let given = Path::new(&args.path);
        let named = match (given.parent(), given.file_name()) {
            (Some(dir), Some(name)) => {
                let dir = dir.to_string_lossy();
                let dir = self.root.place(if dir.is_empty() { "." } else { &dir })?;
                Some(dir.join(name)).filter(|named| workspace.canonical(named) == resolved)
            }
            _ => None,
        };
        let named = named.unwrap_or_else(|| resolved.clone());
        let (change, target) = crate::blocking(move || {
            let path = named.to_string_lossy();
            let failed = |error| io_error(&path, error);
            match workspace.stat(&resolved).map_err(failed)? {
                Stat::File { .. } => {}
                Stat::Missing => {
                    return Err(ToolExecutionError::not_found(format!(
                        "{path}: no such file"
                    )));
                }
                Stat::Dir | Stat::Other => {
                    return Err(ToolExecutionError::invalid_args(format!(
                        "{path} is not a regular file; `delete` removes files only"
                    )));
                }
            }
            let previous = workspace.previous(&resolved).unwrap_or_default();
            workspace.remove(&named).map_err(failed)?;
            let change = Previous::change(Some(previous), &path, None);
            let left = matches!(workspace.stat(&resolved), Ok(Stat::File { .. }));
            Ok((change, left.then_some(resolved)))
        })
        .await?;
        let output = match target {
            Some(target) => format!(
                "Deleted the link {}. The file it leads to, {}, is still there.",
                args.path,
                target.display()
            ),
            None => format!("Deleted {}.", args.path),
        };
        crate::publish(context, output, FilesChanged(vec![change]), None)
    }
}

#[cfg(test)]
mod tests;
