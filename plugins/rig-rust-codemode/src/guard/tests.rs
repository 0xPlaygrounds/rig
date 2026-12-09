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
        let mut values = HashMap::new();
        /* unsafe /* include! */ */
        for key in 0..5 { values.insert(key, r#"macro_rules!"#); }
        println!("unsafe {values:?}");
        let _ = call_tool("echo", "{}");
    "##;
    assert!(matches!(check(body), Ok(source) if !source.has_main));
    assert!(matches!(check("fn main() {}"), Ok(source) if source.has_main));
}

#[test]
fn checks_inline_module_names_and_debugger_attributes() {
    let missed = [
        ("mod include_str {}", "include_str"),
        ("mod r#unsafe {}", "r#unsafe"),
        (r#"#[debugger_visualizer(natvis_file = "x")]"#, "debugger_visualizer"),
    ]
    .into_iter()
    .filter(|(source, blocked)| {
        !matches!(check(source), Err(CompileGuardError::Blocked(name)) if name == *blocked)
    })
    .collect::<Vec<_>>();
    assert!(missed.is_empty(), "not rejected by the guard: {missed:?}");
}
