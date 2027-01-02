use super::{opening, sentences};

const ANSWER: &str = "\
## The *build* is __green__

It took 2 * 3 minutes, e.g. on `main`. See [the log. All of it](https://ci.example/1). Next?
| file | state |
|------|-------|
| a.rs | Fine. |

1. Open https://ci.example/2. Then **wait.** Done
```rust
let x = 1. Never;
```
---
- \"Really?\" Yes!
";

const SAID: [&str; 9] = [
    "The build is green",
    "It took 2 * 3 minutes, e.g. on main.",
    "See the log.",
    "All of it.",
    "Next?",
    "Open .",
    "Then wait.",
    "Done",
    "\"Really?\"",
];

#[test]
fn code_tables_and_marks_are_not_said() {
    let said = sentences(ANSWER, true);
    let (last, first) = said.split_last().expect("sentences");
    assert_eq!(first, SAID);
    assert_eq!(last, "Yes!");
}

#[test]
fn an_answer_that_grows_only_adds_sentences() {
    let all = sentences(ANSWER, true);
    let mut most = 0;
    for (at, _) in ANSWER.char_indices() {
        let so_far = sentences(&ANSWER[..at], false);
        assert!(all.starts_with(&so_far), "{:?}: {so_far:?}", &ANSWER[..at]);
        most = most.max(so_far.len());
    }
    assert!(most >= all.len() - 1, "{most}");
}

#[test]
fn a_sentence_is_said_once_the_next_begins_or_the_answer_is_done() {
    assert!(sentences("One is done. ", false).is_empty());
    assert_eq!(sentences("One is done. T", false), ["One is done."]);
    assert_eq!(sentences("One is done. Two", true), ["One is done.", "Two"]);
    assert_eq!(sentences("完了。次", false), ["完了。"]);
    assert!(sentences("```\nlet it = go. Never", true).is_empty());
}

#[test]
fn a_long_sentence_can_begin_at_its_comma() {
    let text = "The build is **done**, and all of its tests passed. So go on, please.";
    assert_eq!(opening(text).as_deref(), Some("The build is done,"));
    // As it streams: nothing, and then the same.
    assert_eq!(opening("The build is **done**,"), None);
    assert_eq!(
        opening("The build is **done**, a").as_deref(),
        Some("The build is done,")
    );
    let whole = sentences(text, true);
    let first = whole.first().map(String::as_str).unwrap_or_default();
    assert!(first.starts_with("The build is done,"));
    let text = "The build is done and all of its tests passed this time.";
    assert_eq!(opening(text).as_deref(), Some("The build is done"));
    assert_eq!(opening("The build is done and all of its"), None);
    for none in [
        "Yes, it is done.",
        "I like the cats and the dogs.",
        "It is done. Well, nearly.",
        "```\na long line, of code",
        "",
    ] {
        assert_eq!(opening(none), None, "{none}");
    }
}
