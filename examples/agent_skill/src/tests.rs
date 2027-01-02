use std::path::Path;

fn read(path: &str) -> std::io::Result<String> {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
}

/// Fails on a rig version bump until someone has reviewed the skill for the new version.
#[test]
fn the_skill_names_the_rig_version_it_was_written_for() {
    let release = concat!(
        env!("CARGO_PKG_VERSION_MAJOR"),
        ".",
        env!("CARGO_PKG_VERSION_MINOR")
    );
    let skill = read("skills/building-with-rig/SKILL.md").unwrap_or_default();
    assert!(
        skill.contains(&format!("Written for rig {release}.")),
        "review the skill for rig {release}, see README.md"
    );
    for manifest in [".claude-plugin/plugin.json", ".codex-plugin/plugin.json"] {
        let manifest_text = read(manifest).unwrap_or_default();
        assert!(
            manifest_text.contains(&format!("\"version\": \"{release}.")),
            "{manifest} must have a version {release}.N"
        );
    }
}
