use super::*;

fn parse(source: &str) -> syn::File {
    syn::parse_file(source).expect("test source parses")
}

#[test]
fn a_plugin_with_stage_systems_checks_their_order_only_in_a_test() {
    let shipped = parse(
        "fn build(app: &mut App) {
            app.add_systems(Update, tick)
                .add_systems(rig_ecs::AgentPass, gate.in_set(Stage::Gate));
        }",
    );
    let elsewhere = parse("fn build(app: &mut App) { app.add_systems(Update, tick); }");
    let checked = parse(
        "#[test]
        fn stages_are_ordered_with_the_defaults() {
            rig_defaults_test_support::assert_stages_ordered(Plan);
        }",
    );
    let replacing = parse(
        "#[test]
        fn it_replaces_the_default() {
            rig_defaults_test_support::assert_stages_ordered_replacing::<Default, _>(Plan);
        }",
    );
    let generated = parse("rig_defaults_test_support::stages_ordered_test!(Plan);");
    // Named only in a comment, a string or an unrelated position.
    let mentioned = parse(
        "// assert_stages_ordered(Plan)
        fn f() { let _ = \"assert_stages_ordered(Plan)\"; g(assert_stages_ordered); }",
    );

    assert_eq!(tests_its_stages([(&shipped, false)]), Some(false));
    // Only named, or called in shipped code alone, it is no test.
    for other in [(&mentioned, true), (&checked, false)] {
        assert_eq!(tests_its_stages([(&shipped, false), other]), Some(false));
    }
    for test in [&checked, &replacing, &generated] {
        let tested = tests_its_stages([(&shipped, false), (test, true)]);
        assert_eq!(tested, Some(true));
    }
    // Stage systems added only in tests, or none at all.
    let in_tests = tests_its_stages([(&elsewhere, false), (&shipped, true)]);
    assert_eq!(in_tests, None);
}

#[test]
fn a_listed_plugin_is_checked_with_every_other_listed_one() {
    assert!(listed("rig_basics::compaction::"));
    assert!(listed("rig_linear::devlog::"));
    assert!(!listed("plugins::confirm_shell::"));
    assert!(!listed(LEFT_OUT));
}

/// A module is one plugin whether its file is `<plugin>.rs` or
/// `<plugin>/mod.rs`, with the files in its folder.
#[test]
fn a_crates_modules_are_found_with_their_files() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let files = |krate: &str, module: &str| {
        let modules = modules_of(&workspace, krate).expect("the crate is read");
        let name = format!("{krate}/src/{module}");
        let mut found = modules.into_iter().filter(|it| it.name == name);
        let files = found.next().map(|it| it.files.len());
        assert!(found.next().is_none(), "{name} is one module");
        files
    };
    assert_eq!(files(EXAMPLES, "confirm_shell"), Some(2));
    assert!(files("plugins/rig-linear", "devlog").is_some_and(|files| files > 1));
    assert_eq!(files("plugins/rig-basics", "lib"), None);
}
