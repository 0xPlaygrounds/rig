use proc_macro2::{Delimiter, Spacing, TokenStream, TokenTree};

const MAX_SOURCE_BYTES: usize = 64 * 1024;

#[derive(Debug, thiserror::Error)]
pub(crate) enum CompileGuardError {
    #[error("Rust source exceeds {MAX_SOURCE_BYTES} bytes (got {0})")]
    Size(usize),
    #[error("Invalid Rust source: {0}")]
    Syntax(String),
    #[error("Rust source uses a blocked construct: {0}")]
    Blocked(String),
}

/// Source whose tokens and item structure have passed the compiler gate.
pub(crate) struct CheckedSource<'a> {
    text: &'a str,
    has_main: bool,
}

impl<'a> CheckedSource<'a> {
    pub(crate) fn into_parts(self) -> (&'a str, bool) {
        (self.text, self.has_main)
    }
}

struct Frame {
    tokens: std::iter::Peekable<proc_macro2::token_stream::IntoIter>,
    in_attr: bool,
    in_use: bool,
}

pub(crate) fn check(text: &str) -> Result<CheckedSource<'_>, CompileGuardError> {
    if text.len() > MAX_SOURCE_BYTES {
        return Err(CompileGuardError::Size(text.len()));
    }
    let tokens: TokenStream = text
        .parse()
        .map_err(|error: proc_macro2::LexError| CompileGuardError::Syntax(error.to_string()))?;
    let has_main = check_tokens(tokens)?;
    Ok(CheckedSource { text, has_main })
}

fn check_tokens(tokens: TokenStream) -> Result<bool, CompileGuardError> {
    // Track lexical context (attribute brackets, `use` trees, and macro `!`) so
    // ordinary bindings like `let path = ...` and `if env != ...` remain valid.
    let mut stack = vec![Frame {
        tokens: tokens.into_iter().peekable(),
        in_attr: false,
        in_use: false,
    }];
    let mut has_main = false;
    loop {
        let top_level = stack.len() == 1;
        let Some(frame) = stack.last_mut() else {
            break;
        };
        let (in_attr, in_use) = (frame.in_attr, frame.in_use);
        match frame.tokens.next() {
            Some(TokenTree::Ident(ident)) => {
                let name = ident.to_string();
                let is_macro_call = matches!(
                    frame.tokens.peek(),
                    Some(TokenTree::Punct(p))
                        if p.as_char() == '!' && p.spacing() == Spacing::Alone
                );
                check_ident(&name, in_attr, in_use, is_macro_call)?;
                if name == "use"
                    && !in_attr
                    && !matches!(frame.tokens.peek(), Some(TokenTree::Punct(p)) if p.as_char() == '<')
                {
                    frame.in_use = true;
                }
                if name == "mod"
                    && let Some(TokenTree::Ident(module)) = frame
                        .tokens
                        .next_if(|token| matches!(token, TokenTree::Ident(_)))
                {
                    let mod_name = module.to_string();
                    check_ident(&mod_name, in_attr, in_use, false)?;
                    if matches!(frame.tokens.peek(), Some(TokenTree::Punct(semi)) if semi.as_char() == ';')
                    {
                        return Err(CompileGuardError::Blocked(format!("mod {module};")));
                    }
                }
                if top_level
                    && !in_attr
                    && !in_use
                    && name == "fn"
                    && matches!(frame.tokens.peek(), Some(TokenTree::Ident(next)) if next == "main" || next == "r#main")
                {
                    has_main = true;
                }
            }
            Some(TokenTree::Punct(punct)) => {
                if punct.as_char() == '#' {
                    if matches!(frame.tokens.peek(), Some(TokenTree::Punct(next)) if next.as_char() == '!')
                    {
                        return Err(CompileGuardError::Blocked("inner attribute".into()));
                    }
                    if let Some(TokenTree::Group(group)) = frame.tokens.next_if(|token| {
                        matches!(token, TokenTree::Group(g) if g.delimiter() == Delimiter::Bracket)
                    }) {
                        push_frame(&mut stack, group.stream(), true, false)?;
                    }
                } else if punct.as_char() == ';' && frame.in_use {
                    frame.in_use = false;
                }
            }
            Some(TokenTree::Group(group)) => {
                let child_use = in_use && group.delimiter() == Delimiter::Brace;
                push_frame(&mut stack, group.stream(), in_attr, child_use)?;
            }
            None => {
                stack.pop();
            }
            _ => {}
        }
    }
    Ok(has_main)
}

fn push_frame(
    stack: &mut Vec<Frame>,
    stream: TokenStream,
    in_attr: bool,
    in_use: bool,
) -> Result<(), CompileGuardError> {
    stack.push(Frame {
        tokens: stream.into_iter().peekable(),
        in_attr,
        in_use,
    });
    if stack.len() > 128 {
        return Err(CompileGuardError::Blocked(
            "token nesting deeper than 128".into(),
        ));
    }
    Ok(())
}

fn check_ident(
    name: &str,
    in_attr: bool,
    in_use: bool,
    is_macro_call: bool,
) -> Result<(), CompileGuardError> {
    let bare = name.strip_prefix("r#").unwrap_or(name);
    let blocked = matches!(bare, "unsafe" | "extern" | "macro_rules" | "macro")
        || bare.starts_with("rustc_")
        || (in_attr
            && matches!(
                bare,
                "path"
                    | "link"
                    | "link_name"
                    | "link_section"
                    | "export_name"
                    | "no_mangle"
                    | "cfg_attr"
                    | "debugger_visualizer"
                    | "global_allocator"
                    | "panic_handler"
                    | "feature"
                    | "register_tool"
                    | "rustc_builtin_macro"
            ))
        || ((is_macro_call || in_use)
            && matches!(
                bare,
                "include_str"
                    | "include_bytes"
                    | "include"
                    | "env"
                    | "option_env"
                    | "asm"
                    | "global_asm"
                    | "naked_asm"
            ));
    if blocked {
        return Err(CompileGuardError::Blocked(name.into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
