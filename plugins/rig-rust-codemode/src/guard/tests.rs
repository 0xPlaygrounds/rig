use super::*;

#[test]
fn blocks_host_access_and_compiler_controls() {
    for (source, blocked) in [
        (r#"include_str!("sample.txt");"#, "include_str"),
        (r#"include_bytes!("sample.bin");"#, "include_bytes"),
        (r#"include!("sample.rs");"#, "include"),
        (r#"env!("SECRET");"#, "env"),
        (r#"option_env!("SECRET");"#, "option_env"),
        (r#"#[path = "sample.rs"] mod sample;"#, "path"),
        (r#"#[link(name = "sample")] fn sample() {}"#, "link"),
        ("#[unsafe(no_mangle)] fn sample() {}", "unsafe"),
        (
            "#[link_section = \"name\"] static SAMPLE: u8 = 0;",
            "link_section",
        ),
        ("#[export_name = \"name\"] fn sample() {}", "export_name"),
        ("#[no_mangle] fn sample() {}", "no_mangle"),
        ("unsafe {}", "unsafe"),
        (r#"extern "C" {}"#, "extern"),
        (r#"core::arch::asm!("");"#, "asm"),
        (r#"core::arch::global_asm!("");"#, "global_asm"),
        ("macro_rules! sample { () => {} }", "macro_rules"),
        ("#![allow(dead_code)]", "inner attribute"),
        ("mod sample;", "mod sample;"),
        ("use core::r#include_str as read;", "r#include_str"),
    ] {
        assert!(
            matches!(check(source), Err(CompileGuardError::Blocked(name)) if name == blocked),
            "{source}"
        );
    }
    assert!(matches!(
        check(&" ".repeat(MAX_SOURCE_BYTES + 1)),
        Err(CompileGuardError::Size(_))
    ));
}

#[test]
fn allows_body_and_main_with_safe_tokens_and_literal_text() {
    let body = r##"
        use std::collections::HashMap;
        use std::path::PathBuf;
        let path = PathBuf::from("Cargo.toml");
        let env = "prod";
        let link = 1;
        let feature = true;
        if env != "dev" && feature {
            let mut values = HashMap::new();
            /* unsafe /* include! */ */
            for key in 0..5 { values.insert(key, r#"macro_rules!"#); }
            println!("unsafe {path:?} {link} {values:?}");
            let _ = call_tool("echo", "{}");
        }
    "##;
    assert!(matches!(check(body), Ok(source) if !source.has_main));
    assert!(matches!(check("fn main() {}"), Ok(source) if source.has_main));
    assert!(matches!(
        check(r#"let r#use = true; if r#use {} fn main() { println!("ran"); }"#),
        Ok(source) if source.has_main
    ));
    assert!(matches!(
        check(r#"fn helper() -> impl std::fmt::Display + use<> { 1u8 } fn main() { let env = helper(); println!("{env}"); }"#),
        Ok(source) if source.has_main
    ));
    assert!(check(r#"let r#use = true; let env = "prod"; let _ = (r#use, env);"#).is_ok());
    assert!(check(r#"let _ = std::env::var("X");"#).is_ok());
}

#[test]
fn checks_inline_module_names_nested_uses_and_attributes() {
    let missed = [
        ("mod r#extern {}", "r#extern"),
        ("mod r#unsafe {}", "r#unsafe"),
        ("use core::{include_str as read};", "include_str"),
        ("use std::{self, env as e};", "env"),
        (
            "use core::{prelude::v1::{include_str as r}};",
            "include_str",
        ),
        (
            r#"mod m { pub use core::include_bytes as b; } fn f() { m::b!("/etc/passwd"); }"#,
            "include_bytes",
        ),
        (
            r#"#[doc = include_str!("wrapper.rs")] fn f() {}"#,
            "include_str",
        ),
        (
            r#"#[doc = core::include_str!("/etc/passwd")] fn f() {}"#,
            "include_str",
        ),
        (
            r#"std::thread_local! { #[link_section = "x"] static A: u8 = 0; }"#,
            "link_section",
        ),
        (r#"#[cfg_attr(all(), path = "wrapper.rs")] mod m {}"#, "cfg_attr"),
        (r#"#[r#path = "wrapper.rs"] mod m {}"#, "r#path"),
        (r#"#[debugger_visualizer(natvis_file = "x")]"#, "debugger_visualizer"),
        ("macro sample() {}", "macro"),
    ]
    .into_iter()
    .filter(|(source, blocked)| {
        !matches!(check(source), Err(CompileGuardError::Blocked(name)) if name == *blocked)
    })
    .collect::<Vec<_>>();
    assert!(missed.is_empty(), "not rejected by the guard: {missed:?}");
}
