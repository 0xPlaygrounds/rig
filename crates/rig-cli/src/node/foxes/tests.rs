#![allow(clippy::disallowed_methods, reason = "test fixtures")]

use std::fs as files;

use super::*;

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rig-foxes-{}", uuid::Uuid::new_v4()));
    assert!(files::create_dir_all(&dir).is_ok());
    dir
}

#[test]
fn a_session_has_its_fox_again_after_a_restart() {
    let dir = scratch();
    let foxes = Foxes::open(dir.join("foxes"));
    let (one, other) = (foxes.of("one"), foxes.of("other"));
    assert!(one.is_some() && one != other && foxes.of("one") == one);
    foxes.like("one", 3);
    foxes.like("nobody", 3);

    let foxes = Foxes::open(dir.join("foxes"));
    assert_eq!((foxes.of("one"), foxes.of("other")), (one, other));
    let all = foxes.answer(&json!({"foxes":true})).and_then(Result::ok);
    let all = all.unwrap_or_default();
    assert_eq!(all.as_array().map(Vec::len), Some(3));
    assert_eq!(all.pointer("/0/name"), Some(&json!("Ink")));
    assert_eq!(all.pointer("/1/fond"), Some(&json!(3)));

    assert!(files::write(dir.join("foxes"), "{half").is_ok());
    assert!(Foxes::open(dir.join("foxes")).of("one").is_some());
    assert!(dir.join("foxes.unread").exists());
    files::remove_dir_all(dir).ok();
}

#[test]
fn who_steers_gets_kits_and_gives_one_to_a_session() {
    let dir = scratch();
    let foxes = Foxes::open(dir.join("foxes"));
    let ask = |asked: Value| foxes.answer(&asked).and_then(Result::ok);
    foxes.of("one");
    let kits = ask(json!({"breed":{"from":["Ink"]}})).unwrap_or_default();
    assert_eq!(kits.as_array().map(Vec::len), Some(KITS));
    let mut kit = kits.get(0).cloned().unwrap_or_default();
    if let Some(kit) = kit.as_object_mut() {
        kit.insert("session".to_owned(), json!("one"));
    }
    assert_eq!(ask(json!({"set_fox":kit})), Some(json!(true)));
    let given = foxes.of("one").map(|fox| json!(fox.genes));
    assert_eq!(given.as_ref(), kit.get("genes"));
    for bad in [
        json!({"set_fox":{"session":"one","name":"","genes":"51"}}),
        json!({"set_fox":{"session":"one","name":"a\nb","genes":"51"}}),
        json!({"set_fox":{"session":"one","name":"Kon","genes":"5"}}),
        json!({"set_fox":{"name":"Kon","genes":"51"}}),
        json!({"fond":{"session":"nobody","by":1}}),
        json!({"fond":{"session":"one"}}),
    ] {
        assert!(
            foxes.answer(&bad).is_some_and(|said| said.is_err()),
            "{bad}"
        );
    }
    assert!(foxes.answer(&json!({"status":true})).is_none());
    files::remove_dir_all(dir).ok();
}
