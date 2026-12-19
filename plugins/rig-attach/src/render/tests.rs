#![allow(clippy::unwrap_used, clippy::indexing_slicing)]
use super::*;
use rig_session_protocol::Live;
use unicode_width::UnicodeWidthStr;

fn text(rows: &[Line<'_>]) -> Vec<String> {
    rows.iter()
        .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
        .collect()
}

#[test]
fn transcript_rows_fit_and_show_live_tail() {
    let block = |t: &str| Block::Text { text: t.into() };
    let agent = Agent {
        id: "a".into(),
        name: "main".into(),
        parent: None,
        main: true,
        working: true,
        turn: Some("t".into()),
        model: None,
        queued: vec![],
        items: vec![Item {
            id: "i".into(),
            role: Role::User,
            author: None,
            made: 0,
            blocks: vec![block(&"漢字 wide words ".repeat(20))],
            stopped: false,
            truncated: false,
        }],
        earlier: 3,
        live: Some(Live {
            blocks: vec![block("partial reply")],
            calls: vec![],
            truncated: false,
        }),
    };
    let rows = text(&transcript(&agent, 30));
    assert!(rows.iter().all(|r| r.width() <= 30), "{rows:?}");
    assert!(rows[0].contains("3 earlier"));
    assert!(rows.iter().any(|r| r.contains("live")));
    assert!(rows.last().unwrap().contains("partial reply"));
}
