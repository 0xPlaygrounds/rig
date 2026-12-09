use proc_macro2::{TokenStream, TokenTree};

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
    // Inspect identifiers even when they name an import rather than an invocation.
    let mut stack = vec![tokens.into_iter().peekable()];
    let mut has_main = false;
    let mut top_level = true;
    while let Some(tokens) = stack.last_mut() {
        match tokens.next() {
            Some(TokenTree::Ident(ident)) => {
                let name = ident.to_string();
                let bare = name.strip_prefix("r#").unwrap_or(&name);
                if bare == "mod"
                    && let Some(TokenTree::Ident(module)) =
                        tokens.next_if(|token| matches!(token, TokenTree::Ident(_)))
                    && matches!(tokens.peek(), Some(TokenTree::Punct(semi)) if semi.as_char() == ';')
                {
                    return Err(CompileGuardError::Blocked(format!("mod {module};")));
                }
                if top_level
                    && bare == "fn"
                    && matches!(tokens.peek(), Some(TokenTree::Ident(next)) if next == "main" || next == "r#main")
                {
                    has_main = true;
                }

                if matches!(
                    bare,
                    "include_str"
                        | "include_bytes"
                        | "include"
                        | "env"
                        | "option_env"
                        | "path"
                        | "link"
                        | "link_name"
                        | "link_section"
                        | "export_name"
                        | "no_mangle"
                        | "unsafe"
                        | "extern"
                        | "asm"
                        | "global_asm"
                        | "naked_asm"
                        | "macro_rules"
                        | "cfg_attr"
                        | "global_allocator"
                        | "panic_handler"
                        | "feature"
                        | "rustc_builtin_macro"
                        | "register_tool"
                ) || bare.starts_with("rustc_")
                {
                    return Err(CompileGuardError::Blocked(name));
                }
            }
            Some(TokenTree::Punct(punct))
                if punct.as_char() == '#'
                    && matches!(tokens.peek(), Some(TokenTree::Punct(next)) if next.as_char() == '!') =>
            {
                return Err(CompileGuardError::Blocked("inner attribute".into()));
            }
            Some(TokenTree::Group(group)) => stack.push(group.stream().into_iter().peekable()),
            None => {
                stack.pop();
            }
            _ => {}
        }
        top_level = stack.len() == 1;
        if stack.len() > 128 {
            return Err(CompileGuardError::Blocked(
                "token nesting deeper than 128".into(),
            ));
        }
    }
    Ok(has_main)
}

#[cfg(test)]
mod tests;
