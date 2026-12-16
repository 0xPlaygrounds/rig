use super::*;
use serde_json::{Value, json};

const MANIFEST: &str = "/slot/Cargo.toml";

fn artifact(manifest: &str, kind: &str, path: &str) -> Value {
    json!({
        "reason": "compiler-artifact", "manifest_path": manifest,
        "target": {"name": "program-0", "kind": [kind]}, "executable": path
    })
}

#[test]
fn a_split_artifact_survives_interleaved_diagnostics_and_eof() {
    let mut artifacts = Artifacts::new(Path::new(MANIFEST), "program-0");
    let mut event = artifact(MANIFEST, "bin", "/target/platform/debug/program-0");
    if let Some(fields) = event.as_object_mut() {
        fields.insert("features".into(), json!(["long".repeat(20_000)]));
    }
    let record = event.to_string();
    let mut visible = Vec::new();
    let mut emit = |line| visible.push(line);
    for chunk in record.as_bytes().chunks(64 * 1024) {
        artifacts.push(OutputLine::Out(chunk.to_vec()), &mut emit);
        artifacts.push(OutputLine::Err(b"warning\n".to_vec()), &mut emit);
    }
    assert_eq!(
        artifacts.finish(&mut emit),
        Ok(PathBuf::from("/target/platform/debug/program-0"))
    );
    assert_eq!(visible.len(), 2);
    assert!(
        visible
            .iter()
            .all(|line| matches!(line, OutputLine::Err(_)))
    );
}

fn select(events: impl IntoIterator<Item = Value>) -> Result<PathBuf, &'static str> {
    let mut artifacts = Artifacts::new(Path::new(MANIFEST), "program-0");
    for event in events {
        artifacts.push(
            OutputLine::Out(format!("{event}\n").into_bytes()),
            &mut |_| {},
        );
    }
    artifacts.finish(&mut |_| {})
}

#[test]
fn selection_ignores_other_packages_and_rejects_ambiguity_in_either_order() {
    let other = artifact("/dependency/Cargo.toml", "bin", "unrelated");
    let library = artifact(MANIFEST, "lib", "library");
    assert!(select([other.clone(), library.clone()]).is_err());
    let ours = artifact(MANIFEST, "bin", "one");
    assert_eq!(
        select([other, ours.clone(), library, ours]),
        Ok(PathBuf::from("one"))
    );
    for order in [["one", "two", "one"], ["two", "one", "two"]] {
        let result = select(order.map(|path| artifact(MANIFEST, "bin", path)));
        assert!(result.is_err_and(|e| e.contains("multiple")));
    }
}

#[test]
fn non_artifacts_cannot_choose_a_program_or_swallow_plain_diagnostics() {
    let mut artifacts = Artifacts::new(Path::new(MANIFEST), "program-0");
    let mut visible = Vec::new();
    let mut emit = |line| visible.push(line);
    for line in [
        r#"{"reason":"build-finished","success":true}"#,
        r#"{"reason":"compiler-artifact","executable":"no-target"}"#,
        "wrapper diagnostic",
    ] {
        artifacts.push(OutputLine::Out(format!("{line}\n").into_bytes()), &mut emit);
    }
    assert!(artifacts.finish(&mut emit).is_err());
    assert_eq!(visible.len(), 2);
    assert!(visible.iter().any(|line| line.text().contains("no-target")));
    assert!(
        visible
            .iter()
            .any(|line| line.text().contains("wrapper diagnostic"))
    );
}
