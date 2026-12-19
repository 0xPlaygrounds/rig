//! How the terminal view (rig-tui) draws the tools' calls: each shows its
//! arguments and its whole result. `read` shows the file's lines in the
//! colors of its language, numbered from what the call published
//! ([`FilesRead`]); `write` the new file the same way; `edit` its reply and
//! the whole change it published ([`FilesChanged`]) as a diff; and `shell`
//! the command, as bash, and its output.

use crate::highlight::{Code, Language, code_rows};
use crate::ratatui::style::{Style, Stylize};
use crate::ratatui::text::{Line, Span};
use crate::{LookLine, OUTPUT_INDENT, ToolRender, text_rows};
use rig_harness::rig_core::tool::{FilesChanged, FilesRead, LinesShown};

use crate::{RenderBatch, RenderSystems, TranscriptRender};
use bevy_app::App;
use bevy_ecs::prelude::*;
use rig_harness::prelude::Tool;
use rig_tools::{Edit, Read, Shell, Write};

/// The systems that draw the coding tools' calls. A plugin that draws them
/// its own way runs after this set in [`RenderSystems::Render`].
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CodingToolLooks;

/// A standard tool renderer, independent of the tool's execution plugin.
#[derive(Clone, Copy)]
pub enum CodingTool {
    Read,
    Edit,
    Write,
    Shell,
}

impl CodingTool {
    /// Installs the renderer for this tool without registering a tool.
    pub fn install(self, app: &mut App) {
        let (tool, look): (_, fn(&ToolRender) -> Vec<LookLine>) = match self {
            Self::Read => (Read::NAME, read),
            Self::Edit => (Edit::NAME, edit),
            Self::Write => (Write::NAME, write),
            Self::Shell => (Shell::NAME, shell),
        };
        let draw = move |mut batch: ResMut<RenderBatch>| {
            for (call, output) in batch.tools_mut(tool) {
                output.lines = look(call);
            }
        };
        app.add_systems(
            TranscriptRender,
            draw.in_set(CodingToolLooks).in_set(RenderSystems::Render),
        );
    }
}

fn read(view: &ToolRender) -> Vec<LookLine> {
    let path = view.argument("path").unwrap_or_default();
    let shown = view.facts.as_ref().and_then(|facts| {
        let FilesRead(files) = facts.get().ok().flatten()?;
        files.first()?.lines
    });
    let requested = || {
        let number =
            |key: &str| usize::try_from(view.call.function.arguments.get(key)?.as_u64()?).ok();
        match (number("offset"), number("limit")) {
            (Some(offset), Some(limit)) => {
                format!("lines {offset}..{}", offset.saturating_add(limit))
            }
            (Some(offset), None) => format!("from line {offset}"),
            (None, Some(limit)) => format!("first {}", lines(limit)),
            (None, None) => String::new(),
        }
    };
    let detail = shown.map_or_else(requested, span);
    let mut rows = vec![view.header(format!("read {path}"), detail).into()];
    if !view.failed()
        && let Some(text) = view.result_text()
    {
        rows.extend(read_rows(&text, path, shown));
    } else {
        rows.extend(view.result_lines());
    }
    rows
}

/// A read's lines in the colors of `path`'s language. With the lines it
/// published it showed, those are numbered from the first, the numbers
/// dim, and any line after them, such as a note of the lines left, is dim;
/// without, every line is code, unnumbered.
fn read_rows(text: &str, path: &str, shown: Option<LinesShown>) -> Vec<LookLine> {
    let lines: Vec<&str> = text.lines().collect();
    let count = shown.map_or(lines.len(), |shown| shown.count);
    let (code, notes) = lines.split_at_checked(count).unwrap_or((&lines, &[]));
    let joined = code.join("\n");
    let colored = Code::new(&joined, Language::File(path));
    let code = (0..code.len()).map(|index| {
        let mut prefix = vec![Span::from(OUTPUT_INDENT)];
        if let Some(shown) = shown {
            prefix.push(Span::from(format!("{:>6}  ", shown.first + index)).dim());
        }
        colored.line(index, prefix)
    });
    let notes = notes
        .iter()
        .map(|line| Line::from(format!("{OUTPUT_INDENT}{line}")).dim().into());
    code.chain(notes).collect()
}

/// The lines a read showed: "12 lines" for a whole file, else which of
/// them, "lines 3–4 of 12".
fn span(shown: LinesShown) -> String {
    let last = shown.first.saturating_add(shown.count).saturating_sub(1);
    match (shown.whole(), shown.count) {
        (true, _) => lines(shown.total),
        (false, 0) => format!("no lines of {}", shown.total),
        (false, _) => format!("lines {}–{last} of {}", shown.first, shown.total),
    }
}

/// The reply without the file's lines it shows, then the hunks of each
/// change the call published, as a diff under the header that names the
/// file; just the reply when it published no hunks, such as for a change
/// too large for the session to keep or one with a secret across lines.
fn edit(view: &ToolRender) -> Vec<LookLine> {
    let path = view.argument("path").unwrap_or_default();
    let mut lines = vec![view.header(format!("edit {path}"), "").into()];
    if !view.failed()
        && let Some(facts) = &view.facts
        && let Ok(Some(FilesChanged(changes))) = facts.get()
        && changes.iter().any(|change| !change.hunks.is_empty())
        && let Some(reply) = view.result_text()
    {
        // The file's lines the reply shows the model are in the diff.
        let said = reply.split("\n[lines ").next().unwrap_or_default();
        lines.extend(
            text_rows(said, Style::new().dim())
                .into_iter()
                .map(LookLine::from),
        );
        for change in &changes {
            lines.extend(crate::diff::change_lines(change, &view.theme));
        }
    } else {
        lines.extend(view.result_lines());
    }
    lines
}

fn write(view: &ToolRender) -> Vec<LookLine> {
    let path = view.argument("path").unwrap_or_default();
    let content = view.argument("content").unwrap_or_default();
    let header = view.header(format!("write {path}"), lines(content.lines().count()));
    let mut rows = vec![header.into()];
    if view.failed() {
        rows.extend(view.result_lines());
    } else {
        rows.extend(code_rows(content, Language::File(path)));
    }
    rows
}

fn shell(view: &ToolRender) -> Vec<LookLine> {
    let command = view.argument("command").unwrap_or_default();
    let code = Code::new(command, Language::Named("bash"));
    let mut lines = Vec::new();
    for index in 0..code.len() {
        lines.push(if index == 0 {
            view.header_code("$", &code, index)
        } else {
            code.line(index, vec![Span::from("    ")])
        });
    }
    if lines.is_empty() {
        lines.push(view.header("$", "").into());
    }
    lines.extend(view.command_lines(None));
    lines
}

/// `n` lines, said as a count: "1 line", "3 lines".
fn lines(n: usize) -> String {
    match n {
        1 => "1 line".to_owned(),
        n => format!("{n} lines"),
    }
}

#[cfg(test)]
mod tests;
