//! Finding a file of a project by a part of its name, as `@` completion does.

use std::collections::HashSet;
use std::path::Path;

use crate::workspace::{Listing, Workspace};

/// The files under `root` in `workspace` and the directories that hold
/// them, relative to it, directories ending in `/`, skipping what
/// `.gitignore` and hidden names leave out. A root it could not look into
/// fails.
pub fn paths(workspace: &dyn Workspace, root: &Path) -> std::io::Result<Vec<String>> {
    let listed = workspace.files(root, None, Listing::Visible)?;
    let mut failed = listed.failed.into_iter();
    if let Some((_, failure)) = failed.find(|(path, _)| root.starts_with(path)) {
        return Err(failure);
    }
    let files = listed.files;
    // `/` between directories; on Unix a `\` is part of a name. A first
    // name `~` or one with a `:` goes after `./`, so it is not read as the
    // home directory or as `HOST:PATH`.
    let text = |path: &Path| {
        let text = match cfg!(windows) {
            true => path.to_string_lossy().replace('\\', "/"),
            false => path.to_string_lossy().into_owned(),
        };
        let first = text.split('/').next().unwrap_or_default();
        match first == "~" || first.contains(':') {
            true => format!("./{text}"),
            false => text,
        }
    };
    let mut paths = Vec::new();
    let mut directories = HashSet::new();
    for file in &files {
        let Ok(relative) = file.strip_prefix(root) else {
            continue;
        };
        // A known directory already brought all its ancestors into the index.
        let start = paths.len();
        for directory in relative.ancestors().skip(1) {
            if directory.as_os_str().is_empty() || !directories.insert(directory) {
                break;
            }
            paths.push(format!("{}/", text(directory)));
        }
        if let Some(added) = paths.get_mut(start..) {
            added.reverse();
        }
        paths.push(text(relative));
    }
    Ok(paths)
}

/// The best paths for `query`, which is in lower case, and `most` of them at most: those whose file name matches
/// before those where only a directory does, then by where it matches,
/// shallower paths first.
pub fn best<'a>(paths: &'a [String], query: &str, most: usize) -> Vec<&'a String> {
    let mut ranked: Vec<((bool, usize, usize), &String)> = paths
        .iter()
        .filter_map(|path| {
            let trimmed = path.trim_end_matches('/');
            let name = trimmed.rsplit('/').next().unwrap_or(trimmed);
            let (in_directory, at) = match match_at(query, name) {
                Some(at) => (false, at),
                None => (true, match_at(query, path)?),
            };
            Some(((in_directory, at, trimmed.matches('/').count()), path))
        })
        .collect();
    // Equal keys include the entire path, so ties produce identical candidates.
    if ranked.len() > most {
        ranked.select_nth_unstable(most);
        ranked.truncate(most);
    }
    ranked.sort_unstable();
    ranked.into_iter().map(|(_, path)| path).collect()
}

/// Where the lowercased query first appears in lowercased `text`.
pub fn match_at(lower: &str, text: &str) -> Option<usize> {
    text.to_lowercase().find(lower)
}

#[cfg(test)]
mod tests;
