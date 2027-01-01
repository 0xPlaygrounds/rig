use super::*;

fn target(agent: &str) -> Target {
    Target {
        node: "n".into(),
        session: "s".into(),
        agent: agent.into(),
    }
}

fn cursor(at: u64) -> Cursor {
    Cursor {
        run: "run".into(),
        at,
    }
}

fn rows(texts: &[&str]) -> Vec<Row> {
    let row = |text: &&str| Row {
        id: (*text).to_owned(),
        kind: RowKind::User,
        text: (*text).to_owned(),
        by: None,
        call: None,
        cut: false,
    };
    texts.iter().map(row).collect()
}

fn snapshot(at: u64, first: usize, texts: &[&str]) -> Reply {
    Reply::Snapshot {
        through: cursor(at),
        turn: None,
        first,
        rows: rows(texts),
    }
}

fn delta(through: u64, at: usize, texts: &[&str]) -> Reply {
    Reply::Delta {
        through: cursor(through),
        turn: Some(4),
        at,
        rows: rows(texts),
    }
}

fn listed(agents: &[&str]) -> Reply {
    let rows = agents.iter().map(|agent| AgentRow {
        agent: (*agent).to_owned(),
        title: format!("title {agent}"),
        state: AgentState::Idle,
        tool: None,
    });
    Reply::Agents(rows.collect())
}

/// The one request that is to be sent now.
fn asked(page: &mut Page) -> Request {
    let asks = page.asks();
    assert_eq!(asks.len(), 1, "{asks:?}");
    asks.into_iter().next().unwrap_or_else(|| Request {
        target: target("none"),
        op: Op::List,
    })
}

fn answer(page: &mut Page, reply: Reply) -> Request {
    let asked = asked(page);
    page.take(&asked, Ok(reply));
    asked
}

fn show(page: &mut Page, key: &str) {
    let target = key.to_owned();
    assert!(page.act(Action::Show { target }, String::new()));
}

fn prompt(page: &mut Page, id: &str, text: &str) {
    let (target, text) = ("k1".to_owned(), text.to_owned());
    assert!(page.act(Action::Prompt { target, text }, id.to_owned()));
}

/// Shows `a`, with the rows 2 and 3 of its conversation. `b` is there too.
fn page() -> Page {
    let mut page = Page::default();
    page.join("n", "s", "laptop");
    page.round();
    answer(&mut page, listed(&["a", "b"]));
    show(&mut page, "k1");
    answer(&mut page, snapshot(10, 2, &["c", "d"]));
    page.tells();
    page
}

/// Reads on, with this reply. What the page is told of the rows.
fn next(page: &mut Page, reply: Reply) -> Vec<Tell> {
    page.round();
    answer(page, reply);
    answer(page, listed(&["a", "b"]));
    let mut told = page.tells();
    told.retain(|tell| !matches!(tell, Tell::World { .. }));
    told
}

fn shown(page: &mut Page) -> (usize, Vec<String>) {
    let chat = page.all().into_iter().next_back();
    let Some(Tell::Chat { first, items, .. }) = chat else {
        return (usize::MAX, Vec::new());
    };
    (first, items.into_iter().map(|item| item.id).collect())
}

fn sent(page: &mut Page) -> Vec<(Sending, Option<String>)> {
    let pending = page.shown().map(|view| view.pending()).unwrap_or_default();
    pending.into_iter().map(|it| (it.state, it.why)).collect()
}

#[test]
fn a_change_is_counted_from_the_first_row_the_page_has() {
    let change = |reply| {
        let mut page = page();
        let told = next(&mut page, reply);
        (told, shown(&mut page))
    };
    let items_at = |at, texts: &[&str]| {
        vec![Tell::Items {
            at,
            items: items(&rows(texts)),
        }]
    };
    // At the end, in the last row, and in the very first that is here.
    let (told, now) = change(delta(11, 4, &["e"]));
    assert_eq!(told, items_at(2, &["e"]));
    assert_eq!(now.1, ["c", "d", "e"]);
    assert_eq!(change(delta(11, 3, &["x"])).0, items_at(1, &["x"]));
    let (told, now) = change(delta(11, 2, &["x"]));
    assert_eq!(told, items_at(0, &["x"]));
    assert_eq!(now, (2, vec!["x".to_owned()]));
    // One above it: the chat is told again.
    let (told, now) = change(delta(11, 1, &["y", "x"]));
    assert!(matches!(
        told.as_slice(),
        [Tell::Chat { first: 1, items, .. }] if items.len() == 2
    ));
    assert_eq!(now, (1, vec!["y".to_owned(), "x".to_owned()]));
    // Rows that are gone, and nothing at all.
    assert_eq!(change(delta(11, 3, &[])).0, items_at(1, &[]));
    assert_eq!(change(delta(11, 4, &[])).0, []);
}

#[test]
fn older_rows_come_once_and_again_if_they_were_out_of_date() {
    let mut page = page();
    let older = || Action::Older {
        target: "k1".into(),
    };
    assert!(page.act(older(), String::new()));
    let asked = answer(&mut page, Reply::Rejected(Reject::Stale));
    assert!(matches!(asked.op, Op::Older { before: 2, .. }));
    assert_eq!(page.asks(), [], "before the next round");
    next(&mut page, delta(11, 4, &["e"]));
    let first = 0;
    let above = Reply::Older {
        first,
        rows: rows(&["a", "b"]),
    };
    let asked = answer(&mut page, above);
    assert!(matches!(&asked.op, Op::Older { at, before: 2 } if *at == cursor(11)));
    let told = Tell::Older {
        target: "k1".into(),
        first,
        items: items(&rows(&["a", "b"])),
    };
    assert_eq!(page.tells(), [told]);
    assert_eq!(shown(&mut page).1, ["a", "b", "c", "d", "e"]);
    assert!(page.act(older(), String::new()));
    assert_eq!(page.asks(), [], "there are no more");
}

#[test]
fn a_whole_row_comes_in_parts_or_not_at_all() {
    let row = rows(&["c"]).pop();
    let text = serde_json::to_string(&row).unwrap_or_default();
    let (start, end) = text.split_at(7);
    let part = |text: &str, more| Reply::Part {
        text: text.to_owned(),
        more,
    };
    let ask = |page: &mut Page| {
        let (target, id) = ("k1".to_owned(), "c".to_owned());
        assert!(page.act(Action::Whole { target, id }, String::new()));
    };
    let told = |page: &mut Page| match page.tells().pop() {
        Some(Tell::Whole { item, why, .. }) => (item.map(|item| item.id), why),
        other => (None, Some(format!("{other:?}"))),
    };
    let mut page = page();
    ask(&mut page);
    answer(&mut page, part(start, true));
    assert_eq!(page.tells(), []);
    let asked = answer(&mut page, part(end, false));
    assert!(matches!(asked.op, Op::Whole { from: 7, .. }));
    assert_eq!(told(&mut page), (Some("c".to_owned()), None));
    for reply in [
        Reply::Rejected(Reject::Stale),
        part("", true),
        part("no row", false),
        part(&"x".repeat(LONGEST + 1), true),
    ] {
        ask(&mut page);
        answer(&mut page, reply);
        let (item, why) = told(&mut page);
        assert!(item.is_none() && why.is_some());
        page.round();
        answer(&mut page, delta(10, 4, &[]));
        answer(&mut page, listed(&["a", "b"]));
        page.tells();
        assert_eq!(page.asks(), [], "it asks for ever");
    }
}

#[test]
fn a_lost_message_is_told_again_as_the_same() {
    let mut page = page();
    prompt(&mut page, "1", "hello");
    let first = asked(&mut page);
    assert_eq!(sent(&mut page), [(Sending::Sending, None)]);
    page.take(&first, Err(Lost::Unknown));
    let lost = (Sending::Unknown, Some("the link was lost".to_owned()));
    assert_eq!(sent(&mut page), [lost.clone()]);

    page.round();
    answer(&mut page, delta(10, 4, &[]));
    answer(&mut page, listed(&["a", "b"]));
    let again = asked(&mut page);
    assert_eq!(again, first);
    // What did not leave this time may have arrived the first time.
    page.take(&again, Err(Lost::Unsent));
    assert_eq!(sent(&mut page), [lost]);
    page.round();
    answer(&mut page, delta(10, 4, &[]));
    answer(&mut page, listed(&["a", "b"]));
    let through = cursor(12);
    assert_eq!(answer(&mut page, Reply::Accepted { through }), first);
    assert_eq!(sent(&mut page), [(Sending::Sending, None)]);
    // It goes as the rows have it, and is never told again.
    answer(&mut page, delta(11, 4, &[]));
    assert_eq!(sent(&mut page).len(), 1);
    next(&mut page, delta(12, 4, &["hello"]));
    assert_eq!(sent(&mut page), []);
    assert_eq!(page.asks(), []);
}

#[test]
fn a_refusal_is_told_from_what_is_uncertain() {
    let mut page = page();
    let mut comes = |reply: Result<Reply, Lost>| {
        prompt(&mut page, "1", "hello");
        let asked = asked(&mut page);
        page.take(&asked, reply);
        let state = sent(&mut page).pop().map(|(state, _)| state);
        if let Some(view) = page.shown() {
            view.sent.clear();
        }
        state
    };
    for reject in [Reject::Denied, Reject::Busy, Reject::Unsaved] {
        let refused = comes(Ok(Reply::Rejected(reject)));
        assert_eq!(refused, Some(Sending::Refused));
    }
    assert_eq!(comes(Err(Lost::Unsent)), Some(Sending::Refused));
    let uncertain = comes(Ok(Reply::Rejected(Reject::Uncertain)));
    assert_eq!(uncertain, Some(Sending::Unknown));

    // It is too long as JSON, though not as text.
    prompt(&mut page, "1", &"\u{1}".repeat(MAX_REQUEST / 6));
    assert_eq!(page.asks(), []);
    let refused = sent(&mut page).pop().map(|(state, _)| state);
    assert_eq!(refused, Some(Sending::Refused));
}

#[test]
fn a_session_gets_one_question_at_a_time_and_rest_when_it_is_busy() {
    let mut page = page();
    page.round();
    let first = asked(&mut page);
    page.round();
    show(&mut page, "k2");
    assert_eq!(page.asks(), []);
    // The answer for the one shown before is kept for it, and not shown.
    page.take(&first, Ok(delta(11, 4, &["e"])));
    assert!(
        page.tells()
            .iter()
            .all(|it| !matches!(it, Tell::Items { .. }))
    );
    let second = answer(&mut page, Reply::Rejected(Reject::Busy));
    assert_eq!(second.target, target("b"));
    assert_eq!(page.asks(), []);
    page.round();
    answer(&mut page, snapshot(3, 0, &["z"]));
    assert_eq!(shown(&mut page), (0, vec!["z".to_owned()]));
    show(&mut page, "k1");
    assert_eq!(shown(&mut page).1, ["c", "d", "e"]);
}

#[test]
fn what_one_may_not_read_any_more_is_gone_and_ones_own_words_are_not() {
    let mut page = page();
    let (target, text) = ("k1".to_owned(), "half".to_owned());
    page.act(Action::Draft { target, text }, String::new());
    show(&mut page, "k2");
    page.round();
    answer(&mut page, snapshot(3, 0, &["secret"]));
    answer(&mut page, Reply::Rejected(Reject::Denied));
    let (first, rows) = shown(&mut page);
    assert_eq!((first, rows.len()), (0, 0));
    assert!(!format!("{:?}", page.all()).contains("secret"));
    show(&mut page, "k1");
    let chat = page.all().pop();
    assert!(matches!(chat, Some(Tell::Chat { draft, .. }) if draft == "half"));
    prompt(&mut page, "1", "half");
    assert_eq!(
        sent(&mut page).first().map(|sent| sent.0),
        Some(Sending::Refused)
    );
    // It is back, and read from the start.
    page.round();
    let asked = answer(&mut page, listed(&["a"]));
    assert_eq!(asked.op, Op::List);
    let asked = answer(&mut page, snapshot(1, 0, &["afresh"]));
    assert_eq!(asked.op, Op::Read { after: None });
    assert_eq!(shown(&mut page).1, ["afresh"]);
}

#[test]
fn a_stop_names_the_turn_the_person_saw() {
    let mut page = page();
    let stop = || Action::Stop {
        target: "k1".into(),
    };
    assert!(page.act(stop(), "1".into()));
    assert_eq!(page.asks(), [], "nothing runs");
    next(&mut page, delta(11, 4, &[]));
    assert!(page.act(stop(), "1".into()));
    let asked = answer(&mut page, Reply::Rejected(Reject::Uncertain));
    let id = "1".to_owned();
    assert_eq!(asked.op, Op::Cancel { id, turn: 4 });
    let told = page.tells();
    assert!(told.iter().any(|tell| matches!(
        tell,
        Tell::Notice { text, .. } if text.contains("uncertain")
    )));
}

#[test]
fn it_speaks_as_the_page_does() {
    let said = r#"{"t":"whole","target":"k1","id":"7.0"}"#;
    let action: Option<Action> = serde_json::from_str(said).ok();
    let (target, id) = ("k1".to_owned(), "7.0".to_owned());
    assert_eq!(action, Some(Action::Whole { target, id }));
    let unknown: Option<Action> = serde_json::from_str(r#"{"t":"approve","target":"k1"}"#).ok();
    assert_eq!(unknown, None);
    let mut row = rows(&["c"]);
    for row in &mut row {
        row.cut = true;
    }
    let told = serde_json::to_string(&Tell::Items {
        at: 1,
        items: items(&row),
    });
    let wanted = r#"{"t":"items","at":1,"items":[{"id":"c","cut":true,"k":"user","text":"c"}]}"#;
    assert_eq!(told.ok().as_deref(), Some(wanted));
}
