use rig_basics::coding_tools::WriteTool;
use rig_core::Model;
use rig_harness_test_support::{MemoryStore, calls, reply, scratch_dir};
use serde_json::json;

use super::*;
use crate::test_run::Run;

/// The check fails on a file with a `TODO` in it.
const SETTINGS: &str = "[check_writes]\ncommand = \"! grep -n TODO\"";

#[test]
fn the_model_reads_what_a_failed_check_said_with_the_writes_result() {
    let dir = scratch_dir("example-check-writes");
    let write = |id: &str, path: &str, content: &str| {
        calls(id, "write", json!({ "path": path, "content": content }))
    };
    let model = Model::from_stream_turns([
        write("c1", "a.txt", "one\nTODO: two\n"),
        write("c2", "b.txt", "one\ntwo\n"),
        reply("Done."),
    ]);
    let mut run = Run::new(&MemoryStore::default(), SETTINGS, &model, |app| {
        app.insert_resource(ProjectRoot(dir.clone()))
            .add_plugins((WriteTool, CheckWritesPlugin));
    });
    run.say("Write them.");

    let failed = run.output("c1");
    assert!(failed.contains("check failed:\n2:TODO: two"), "{failed}");
    let second = format!("{:?}", model.requests().get(1));
    assert!(second.contains("2:TODO: two"), "{second}");
    let fine = run.output("c2");
    assert!(!fine.is_empty() && !fine.contains("check failed"), "{fine}");
}

rig_defaults_test_support::stages_ordered_test!(CheckWritesPlugin);
