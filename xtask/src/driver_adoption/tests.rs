use super::*;

fn source(path: &str, text: &str) -> Source {
    let tokens = text.parse::<TokenStream>();
    assert!(tokens.is_ok(), "bad fixture: {text}");
    Source::new(path.to_owned(), text.to_owned(), tokens.unwrap_or_default())
}

fn target(path: &str, text: &str) -> bool {
    is_serde_wall_target(&source(path, text))
}

fn warn(text: &str) -> Result<(), String> {
    let mut sources: Vec<_> = (0..5)
        .map(|i| source(&format!("{i}/streaming.rs"), ""))
        .collect();
    sources.push(source("streaming.rs", text));
    streaming_modules_never_debug_print_wire_payloads_in_warn_logs(&sources)
}

#[test]
fn the_committed_allowlist_parses() {
    assert!(!parse_allowlist(SERDE_POLICY_ALLOWLIST).unwrap().is_empty());
    assert!(parse_allowlist("providers/x.rs | snippet").is_err());
}

#[test]
fn the_triage_guard_flags_a_restated_policy_table() {
    let home = source(
        "crates/rig-core/src/driver.rs",
        "match event { WireEvent::Unknown(_) => {} }",
    );
    let provider = source(
        "crates/rig-core/src/providers/x/streaming.rs",
        "fn f() {\n    if let WireEvent::Corrupt(_) = event {}\n}\n",
    );
    let error = every_triage_site_runs_on_the_single_policy_driver(&[home, provider]).unwrap_err();
    assert!(
        error.contains("crates/rig-core/src/providers/x/streaming.rs:2:"),
        "{error}"
    );
    // A tree whose homes never name the variants is a vacuous scan.
    assert!(
        every_triage_site_runs_on_the_single_policy_driver(&[source("a.rs", "")])
            .unwrap_err()
            .contains("vacuous")
    );
}

#[test]
fn the_warn_scan_catches_every_capture_spelling() {
    // Positional, named, format-string, and rustfmt-wrapped multi-line
    // captures are all flagged...
    for leaking in [
        r##"outer!(tracing::warn!(r#"// )"#, nested!(')'), ?frame));"##,
        r#"warn!("// )", format!("{frame:?}"));"#,
        "use tracing::{warn as log};",
        "use {tracing::warn as log};",
        "use tracing::event as log;",
        "tracing::warn!(?frame, \"skipping\");",
        "tracing::warn!(payload = ?frame, \"skipping\");",
        "tracing::warn!(\"bad frame: {:?}\", frame);",
        "tracing::warn!(\n    ?frame,\n    \"skipping\"\n);",
        "tracing::warn!(\n    payload =\n        ?frame,\n    \"skipping\"\n);",
        // Inline format captures Debug-print just as loudly.
        "tracing::warn!(\"bad frame: {frame:?}\");",
        "tracing::warn!(\"bad frame: {frame:#?}\");",
        // Hex, width and precision specs still Debug-print the payload.
        "tracing::warn!(\"bad frame: {frame:x?}\");",
        "tracing::warn!(\"bad frame: {frame:X?}\");",
        "tracing::warn!(\"bad frame: {frame:>10?}\");",
        "tracing::warn!(\"bad frame: {frame:.3?}\");",
        // A stray `)` in a comment must not truncate the scanned body
        // ahead of the capture.
        "tracing::warn!(\n    // see step 3)\n    ?frame,\n    \"skipping\"\n);",
        "tracing::warn!(\n    /* note (a) */\n    ?frame,\n    \"skipping\"\n);",
        // `event!` at WARN level is the same macro.
        "tracing::event!(tracing::Level::WARN, ?frame, \"skipping\");",
    ] {
        assert!(warn(leaking).is_err(), "must flag: {leaking}");
    }
    // ...while structural logging, discriminant captures, and prose
    // question marks are not.
    for clean in [
        "#[cfg(test)] fn test() { warn!(?secret); }",
        "tracing::event!(Level::DEBUG, ?frame);",
        r#"warn!("// )"); let x = "warn!(?frame)";"#,
        "tracing::warn!(kind, payload_bytes = size, \"skipping unmodeled wire payload\");",
        "tracing::warn!(step_index, \"arguments_delta for an unopened step?\");",
        "tracing::warn!(\n    kind,\n    payload_bytes = bytes,\n    \"skipping\"\n);",
        "tracing::warn!(\n    delta = ?std::mem::discriminant(&unknown),\n    \"skipping\"\n);",
        // Display captures and string forms that could desync a naive
        // parser stay clean.
        "tracing::warn!(\"dropped {count} frames\");",
        "tracing::warn!(r#\"marker \"quoted\" text\"#, count);",
    ] {
        assert!(warn(clean).is_ok(), "must not flag: {clean}");
    }
}

/// A synthetic streaming module with an unlisted `serde_json::from_str` and
/// a `#[serde(other)]` fails, and the allowlist covers exactly what it names.
#[test]
fn serde_policy_scanner_catches_raw_parses() {
    let bad_source = r#"
        fn sneak_a_policy_site(data: &str) {
            let value = serde_json::from_str::<serde_json::Value>(data);
        }
        #[serde(other)]
        struct Marker;
    "#;

    let violations = scan_streaming_source(
        &source(
            "crates/rig-core/src/providers/fake/streaming.rs",
            bad_source,
        ),
        &mut [],
    );
    assert_eq!(
        violations.len(),
        2,
        "the scanner must flag both the raw parse and the serde(other) fallback: {violations:?}"
    );

    // An allowlist entry covers its named line and nothing else.
    let mut allowlist = parse_allowlist(
        "providers/fake/streaming.rs | serde_json::from_str::<serde_json::Value>(data) | synthetic",
    )
    .unwrap();
    let violations = scan_streaming_source(
        &source(
            "crates/rig-core/src/providers/fake/streaming.rs",
            bad_source,
        ),
        &mut allowlist,
    );
    assert_eq!(
        violations.len(),
        1,
        "only the serde(other) line stays flagged"
    );
    assert!(allowlist.iter().all(|entry| entry.used));

    // The classify layer's own file is out of scope by construction, even
    // though its content mentions the machinery.
    assert!(!target(
        "crates/rig-core/src/providers/internal/wire.rs",
        "fn classify(frame: WireFrame) -> WireEvent { todo!() }",
    ));
    assert!(target(
        "crates/rig-core/src/providers/openai/responses_api/websocket.rs",
        "",
    ));
}

/// A helper whose basename the streaming pattern misses is scanned once its
/// shipped content touches the wire machinery, and not before.
#[test]
fn serde_wall_scopes_by_machinery_content() {
    let compat = "crates/rig-core/src/providers/openai/wire/chat/finish.rs";
    assert!(
        target(compat, "use crate::wire::WireFrame;"),
        "a compat helper referencing the machinery must be scanned"
    );
    let future_helper = "crates/rig-core/src/providers/somegateway/sse.rs";
    assert!(
        target(
            future_helper,
            "fn classify(&self, frame: WireFrame) -> WireEvent<Chunk> {}"
        ),
        "any future compat/sse helper opts in the moment it names the machinery"
    );
    assert!(
        !target(future_helper, "fn plain_request_builder() {}"),
        "machinery-free helpers stay out of scope"
    );
}

/// The named-policy-home exemption is by full path suffix: a foreign
/// `adapter.rs` is scanned by both guards.
#[test]
fn foreign_adapter_files_are_not_exempt() {
    let foreign = "crates/rig-bedrock/src/streaming/adapter.rs";
    assert!(
        !is_policy_home(foreign),
        "guard 1 must scan a foreign adapter.rs for restated policy tables"
    );
    assert!(
        target(foreign, "match event { WireEvent::Unknown(_) => {} }"),
        "guard 2 must scan a foreign adapter.rs that touches the machinery"
    );
    assert!(is_policy_home(
        "crates/rig-core/src/providers/internal/wire.rs"
    ));
}

/// A provider's own `wire.rs` (and the modules under `wire/`) is the triage
/// guard's policy home and still a serde wall target, so one predicate
/// cannot serve both guards.
#[test]
fn the_two_guards_have_different_scopes() {
    let classify_layer = "fn classify(frame: WireFrame) -> WireEvent<Event> { todo!() }";
    for path in [
        "crates/rig-core/src/providers/x/wire.rs",
        "crates/rig-core/src/providers/x/wire/chat.rs",
    ] {
        assert!(
            is_policy_home(path),
            "{path}: a provider's classify layer names its own triage variants"
        );
        assert!(
            target(path, classify_layer),
            "{path}: the classify layer still owes the serde wall a \
             justified allowlist entry per raw parse"
        );
    }

    // The five named homes are the exemption the two guards do share.
    for suffix in ALLOWED_POLICY_HOMES {
        let path = format!("crates/{suffix}");
        assert!(is_policy_home(&path), "{suffix} states the policy table");
        assert!(
            !target(&path, classify_layer),
            "{suffix} is exempt from both guards"
        );
    }
}

/// Only an attribute in attribute position removes an item; a comment
/// mentioning `#[cfg(test)]` does not exempt the code after it.
#[test]
fn shipped_portion_ignores_cfg_test_mentions_in_comments() {
    let text = "\
/// This helper is exercised under #[cfg(test)] elsewhere.
fn shipped_code() { let _ = WireEvent::Unknown; }
#[cfg(test)]
mod tests {
    fn test_only() { let _ = WireEvent::Corrupt; }
}
";
    let scan = source("x.rs", text).scan;
    assert_eq!(scan.triage, BTreeSet::from([2]));

    let indented =
        "fn a() { WireEvent::Unknown; }\n    #[cfg(test)]\n    fn b() { WireEvent::Corrupt; }\n";
    assert_eq!(source("x.rs", indented).scan.triage, BTreeSet::from([1]));
    assert_eq!(
        source("x.rs", "fn a() { WireEvent::Unknown; }").scan.triage,
        BTreeSet::from([1])
    );

    // A block comment quoting the attribute at column 0 is inert.
    let block_commented = "\
/*
#[cfg(test)]
*/
fn shipped_code() { let _ = WireEvent::Unknown; }
";
    assert!(
        source("x.rs", block_commented).scan.triage.contains(&4),
        "an attribute inside a block comment must not gate the code below it"
    );
}

/// A sibling-file module is test-only exactly when every path rustc would
/// take to its parent declares it under `#[cfg(test)]`.
#[test]
fn is_test_only_module_follows_the_parent_declaration() {
    let root = std::env::temp_dir().join(format!("xtask-driver-adoption-{}", std::process::id()));
    let src = root.join("crates/src");
    std::fs::create_dir_all(src.join("gated")).unwrap();
    std::fs::create_dir_all(src.join("open")).unwrap();

    // `src/gated.rs` declares its sibling under a gate; `src/open.rs` does not.
    std::fs::write(
        src.join("gated.rs"),
        "pub fn shipped() {}\n\n#[cfg(test)]\nmod tests;\n",
    )
    .unwrap();
    std::fs::write(src.join("gated").join("tests.rs"), "use super::*;\n").unwrap();
    std::fs::write(
        src.join("open.rs"),
        "mod helpers;\n#[cfg(test)]\nmod tests;\n",
    )
    .unwrap();
    std::fs::write(src.join("open").join("helpers.rs"), "").unwrap();
    std::fs::write(src.join("open").join("tests.rs"), "").unwrap();
    // Crate root: `src/lib.rs` gating `src/tests.rs`, and a comment mention
    // that must not count as a declaration.
    std::fs::write(
        src.join("lib.rs"),
        "#[cfg(test)] // mod imaginary;\nfn f() {}\nmod open;\nmod gated;\n#[cfg(test)]\nmod tests;\n",
    ).unwrap();
    std::fs::write(src.join("tests.rs"), "").unwrap();
    std::fs::write(src.join("orphan.rs"), "").unwrap();

    for (name, declaration) in [
        ("restricted", "pub(crate) mod restricted;"),
        ("public", "pub mod public ;"),
        ("inline", "mod inline {}"),
        ("other", "mod other_extra;"),
        ("comment", "// mod comment;\nfn f() {}"),
    ] {
        std::fs::write(src.join(format!("{name}.rs")), "").unwrap();
        let mut lib = std::fs::read_to_string(src.join("lib.rs")).unwrap();
        lib.push_str(&format!("#[cfg(test)]\n{declaration}\n"));
        std::fs::write(src.join("lib.rs"), lib).unwrap();
    }
    let sources = shipped_sources(&root).unwrap();
    let gated = |name: &str| {
        !sources
            .iter()
            .any(|s| s.path == format!("crates/src/{name}.rs"))
    };
    let results = [
        "gated/tests",
        "open/tests",
        "open/helpers",
        "tests",
        "open",
        "gated",
        "orphan",
    ]
    .map(gated);
    assert_eq!(
        ["restricted", "public", "inline", "other", "comment"].map(gated),
        [true, true, false, false, false]
    );
    std::fs::remove_dir_all(&root).unwrap();
    assert_eq!(results, [true, true, false, true, false, false, false]);
}

/// Gating is item-scoped: a `#[cfg(test)]` helper mid-file removes only
/// that helper, and everything after it is scanned again.
#[test]
fn shipped_portion_is_item_scoped() {
    let text = "\
fn before() { let _ = WireEvent::Unknown; }

#[cfg(test)]
pub(super) fn gated_helper() -> u8 {
    let braces_in_a_string = \"unbalanced { brace\";
    let raw = r#\"also unbalanced } here\"#;
    let _ = (braces_in_a_string, raw);
    WireEvent::Corrupt; 7
}

fn after() { let _ = drive_frames(WireEvent::Unknown); }

#[cfg(test)]
mod tests {
    fn test_only() { let _ = WireEvent::Corrupt; }
}

fn last() { let _ = triage_frame(WireEvent::Unknown); }
";
    let path = "crates/rig-core/src/providers/somegateway/compat.rs";
    let shipped = source(path, text);
    let expected = text
        .lines()
        .enumerate()
        .filter_map(|(i, line)| line.contains("WireEvent::Unknown").then_some(i + 1))
        .collect::<BTreeSet<_>>();
    assert_eq!(shipped.scan.triage, expected);
    assert!(target(
        path,
        "#[cfg(test)] fn helper() {} fn after() { let _ = WireEvent::Unknown; }"
    ));
    let brace_less = "#[cfg(test)]\nuse std::fmt;\nfn after() { let _ = WireEvent::Unknown; }\n";
    assert_eq!(source(path, brace_less).scan.triage, BTreeSet::from([3]));
}

#[test]
fn gated_members_do_not_hide_their_neighbors() {
    assert!(!target(
        "helper.rs",
        "#[cfg(test)] fn f<T>() where T: Copy, T: Clone { let _: WireFrame; }"
    ));
    assert!(!target(
        "helper.rs",
        "struct Fields { #[cfg(test)] x: Result<(), WireFrame>, y: () }"
    ));
    assert!(target(
        "helper.rs",
        "struct Fields { #[cfg(test)] x: (), y: WireFrame }"
    ));
    assert!(target(
        "helper.rs",
        "enum Variants { #[cfg(test)] X, Y(WireFrame) }"
    ));
    let arms = "match x { #[cfg(test)] A => WireEvent::Corrupt,\n B => WireEvent::Unknown }";
    assert_eq!(source("x.rs", arms).scan.triage, BTreeSet::from([2]));
}

#[test]
fn spacing_and_literals_do_not_hide_code_or_create_markers() {
    assert!(!target("helper.rs", "type Frame = crate::wire::WireFrame;"));
    let text = r##"let _ = "// WireEvent::Corrupt";
let _ = r#"serde_json::from_str )"#;
#[cfg(test)] fn gated() { serde_json::from_value(x); }
# [serde ( other )]
outer!(serde_json :: from_slice(data), WireEvent :: Unknown);"##;
    let scanned = source("streaming.rs", text);
    assert_eq!(scanned.scan.triage, BTreeSet::from([5]));
    assert_eq!(
        scan_streaming_source(&scanned, &mut []),
        [
            "streaming.rs:4: # [serde ( other )]",
            "streaming.rs:5: outer!(serde_json :: from_slice(data), WireEvent :: Unknown);"
        ]
    );
}

#[test]
fn turns_and_item_reads_are_checked_inside_macros_but_not_literals_or_tests() {
    let runtime = "crates/rig-agent/src/run/streamed.rs";
    let encoder = "crates/rig-core/src/providers/x.rs";
    let clean = r##"let _ = "// AssistantMessage::new("; let _ = r#"item.native"#;
#[cfg(test)] fn helper() { AssistantMessage::new(item.native_item()); }
item.native = None; item.native_other();"##;
    assert!(runtime_turns_come_from_folds(&[source(runtime, clean)]).is_ok());
    assert!(encoders_read_provider_items_only_through_replay(&[source(encoder, clean)]).is_ok());
    assert!(
        runtime_turns_come_from_folds(&[source(
            runtime,
            "outer!(')', AssistantMessage :: new ());"
        )])
        .is_err()
    );
    for read in ["item . native", "item.native_item()", "item.stale_item()"] {
        assert!(
            encoders_read_provider_items_only_through_replay(&[source(
                encoder,
                &format!("outer!({read});")
            )])
            .is_err()
        );
    }
}
