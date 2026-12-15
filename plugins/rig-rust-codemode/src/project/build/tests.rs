use super::*;
use serde_json::json;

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
    artifacts.flush(&mut emit);
    assert_eq!(
        artifacts.executable(),
        Ok(Path::new("/target/platform/debug/program-0"))
    );
    assert_eq!(visible.len(), 2);
    assert!(
        visible
            .iter()
            .all(|line| matches!(line, OutputLine::Err(_)))
    );
}

#[test]
fn selection_ignores_other_packages_and_rejects_ambiguity_in_either_order() {
    for (first, second) in [("one", "two"), ("two", "one")] {
        let mut artifacts = Artifacts::new(Path::new(MANIFEST), "program-0");
        let mut send = |event: Value| {
            let line = OutputLine::Out(format!("{event}\n").into_bytes());
            artifacts.push(line, &mut |_| {});
            artifacts.executable().map(Path::to_path_buf)
        };
        assert!(send(artifact("/dependency/Cargo.toml", "bin", "unrelated")).is_err());
        assert!(send(artifact(MANIFEST, "lib", "library")).is_err());
        for _ in 0..2 {
            assert_eq!(
                send(artifact(MANIFEST, "bin", first)),
                Ok(PathBuf::from(first))
            );
        }
        assert!(send(artifact(MANIFEST, "bin", second)).is_err_and(|e| e.contains("multiple")));
    }
}
