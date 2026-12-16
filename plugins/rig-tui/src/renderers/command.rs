//! Classify captured command output without consulting the filesystem.

use ratatui::style::Stylize;
use ratatui::text::Span;
use serde_json::Value;

use super::{LookLine, OUTPUT_INDENT, result_style, text_rows};
use crate::highlight::{Code, Language, code_rows};

/// Keep JSON keys, numbers and escapes verbatim. Only expand small, compact
/// documents that round-trip exactly, never logs or a stream of records.
fn json(text: &str) -> Option<Vec<LookLine>> {
    let body = text.trim();
    if !body.starts_with(['{', '[']) || !body.ends_with(['}', ']']) {
        return None;
    }
    let value = serde_json::from_str::<Value>(body).ok()?;
    if (81..4096).contains(&body.len())
        && text.strip_suffix('\n').unwrap_or(text) == body
        && !body.contains('\n')
        && serde_json::to_string(&value).ok()? == body
        && let Ok(pretty) = serde_json::to_string_pretty(&value)
        && pretty.lines().count() <= 40
    {
        return Some(code_rows(&pretty, Language::Named("json")));
    }
    Some(code_rows(text, Language::Named("json")))
}

fn numbered(line: &str) -> Option<(&str, &str)> {
    let digits = line.trim_start_matches(' ');
    let pos = digits.find(|c: char| !c.is_ascii_digit())?;
    digits.get(..pos)?.parse::<usize>().ok()?;
    let tail = digits.get(pos..)?;
    let body = tail
        .strip_prefix('\t')
        .or_else(|| tail.strip_prefix("  "))?;
    Some((line.get(..line.len() - body.len())?, body))
}

fn plain(text: &str) -> Vec<LookLine> {
    text_rows(text, result_style(false))
        .into_iter()
        .map(Into::into)
        .collect()
}

pub(super) fn render(text: &str, path: Option<&str>) -> Option<Vec<LookLine>> {
    if text.len() > 64 * 1024 {
        return None;
    }
    let (printed, status) = rig_tools::split_status(text);
    let mut body = printed;
    let mut prefix = String::new();
    // A command may print a short preamble before the data. Keep every line.
    for _ in 0..=8 {
        let mut rows = if let Some(json) = json(body) {
            json
        } else if let Some(language) = body.lines().next().and_then(|s| s.strip_prefix("```"))
            && !language.is_empty()
            && body.lines().count() >= 3
            && body.lines().last() == Some("```")
        {
            let (start, block) = body.split_once('\n')?;
            let code = block.trim_end_matches('\n').strip_suffix("```")?;
            if code
                .lines()
                .any(|line| line.trim_start().starts_with("```"))
            {
                return None;
            }
            let mut lines = plain(start);
            lines.extend(code_rows(code, Language::Named(language)));
            lines.extend(plain("```"));
            lines
        } else if let Some(path) = path
            && body.lines().next().and_then(numbered).is_some()
        {
            let (numbers, lines): (Vec<_>, Vec<_>) = body
                .lines()
                .map(numbered)
                .collect::<Option<Vec<_>>>()?
                .into_iter()
                .unzip();
            let code = Code::new(&lines.join("\n"), Language::File(path));
            if !code.has_grammar() {
                return None;
            }
            numbers
                .iter()
                .enumerate()
                .map(|(i, n)| {
                    code.line(
                        i,
                        vec![
                            Span::from(OUTPUT_INDENT),
                            Span::from(n.replace('\t', "  ")).dim(),
                        ],
                    )
                })
                .collect()
        } else {
            let (line, rest) = body.split_once('\n')?;
            // A JSON record is data, not a preamble to the last record.
            if serde_json::from_str::<Value>(line).is_ok() {
                return None;
            }
            prefix.push_str(line);
            prefix.push('\n');
            body = rest;
            continue;
        };
        let mut out = plain(&prefix);
        out.append(&mut rows);
        if let Some(status) = status {
            out.extend(plain(status));
        }
        return Some(out);
    }
    None
}

#[cfg(test)]
mod tests;
