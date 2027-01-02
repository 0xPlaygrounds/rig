//! Compiles the snippets of the `building-with-rig` skill as doctests.
//!
//! The skill under `skills/` is Markdown for coding agents. Each file below is
//! included as documentation while doctests are collected, so
//! `cargo test --doc -p agent_skill` fails when a snippet no longer builds.

macro_rules! check_snippets {
    ($($name:ident: $file:literal),+ $(,)?) => {
        $(
            #[cfg(doctest)]
            #[doc = include_str!(concat!("../skills/building-with-rig/", $file))]
            pub struct $name;
        )+
    };
}

check_snippets! {
    Skill: "SKILL.md",
    Models: "references/models.md",
    Tools: "references/tools.md",
    Hooks: "references/hooks.md",
    StructuredOutput: "references/structured-output.md",
    Streaming: "references/streaming.md",
    Memory: "references/memory.md",
    Rag: "references/rag.md",
    ErrorsAndTests: "references/errors-and-tests.md",
    OldNames: "references/old-names.md",
}

#[cfg(test)]
mod tests;
