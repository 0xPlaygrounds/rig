use super::*;

#[test]
fn a_name_comes_before_a_folder_and_what_is_near_before_what_is_deep() {
    let all = [
        "src/",
        "src/app.rs",
        "app/",
        "app/main.rs",
        "a/b/app.rs",
        "Mapp.toml",
    ];
    let all = all.map(str::to_owned);
    assert_eq!(
        best(&all, "app", 9),
        [
            "app/",
            "src/app.rs",
            "a/b/app.rs",
            "Mapp.toml",
            "app/main.rs"
        ]
    );
    assert_eq!(best(&all, "app", 2), ["app/", "src/app.rs"]);
    assert_eq!(best(&all, "", 9).len(), all.len());
    assert!(best(&all, "nothing", 9).is_empty());
}
