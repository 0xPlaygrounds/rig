use super::*;

#[test]
fn listings_keep_preamble_gaps_and_status() {
    let text = "report\n     1  fn main() {\n    19  }\n[exit code 0]";
    let rows = render(text, Some("not-on-disk.rs")).unwrap_or_default();
    assert_eq!(rows.len(), 4);
    assert!(rows.get(1).is_some_and(|line| line.code.is_some()));
    for (row, raw) in rows.iter().zip(text.lines()) {
        assert_eq!(row.to_string(), format!("{OUTPUT_INDENT}{raw}"));
    }
    assert!(render(text, None).is_none());
}

#[test]
fn mixed_output_is_not_a_single_document() {
    let record = format!(r#"{{"value":"{}"}}"#, "a".repeat(90));
    assert!(render(&record, None).is_some_and(|rows| rows.len() > 1));
    assert!(render(&format!("banner\n{{}}\n{record}\n[exit code 0]"), None).is_none());
    let blocks = "```rust\nfn main() {}\n```\nthen\n```python\nprint(1)\n```";
    assert!(render(blocks, None).is_none());
}

#[test]
fn structured_output_needs_no_command_name() {
    for text in ["```rust\nfn main() {}\n```", r#"{"k":1,"k":2}"#] {
        let rows = render(text, None).unwrap_or_default();
        assert!(rows.iter().any(|line| line.code.is_some()));
        assert_eq!(rows.len(), text.lines().count());
        for (row, raw) in rows.iter().zip(text.lines()) {
            assert_eq!(row.to_string(), format!("{OUTPUT_INDENT}{raw}"));
        }
    }
    for text in ["[info]", "{broken", "1  x\nnot numbered", "```rs\nx"] {
        assert!(render(text, Some("file.rs")).is_none());
    }
}
