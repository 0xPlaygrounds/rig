use super::*;

#[test]
fn guard_detects_fastrand_calls_imports_and_function_references() {
    let root = std::env::temp_dir().join(format!("xtask-fastrand-guard-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(
        root.join("probe.rs"),
        "use fastrand::u64;\nlet a = fastrand::u64(..);\nlet b = value.unwrap_or_else(fastrand::bool);\n",
    )
    .unwrap();
    let found = offenders(&root, &root);
    std::fs::remove_dir_all(&root).unwrap();
    assert_eq!(found.unwrap().len(), 3);
}
