use super::*;
use crate::RowKind;

fn target(agent: &str) -> Target {
    Target {
        node: "n".into(),
        session: "s".into(),
        agent: agent.into(),
    }
}

fn machine(node: &str) -> Vec<(String, String)> {
    vec![(node.to_owned(), "laptop".to_owned())]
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
        sent: None,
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
        kept: false,
        tool: None,
    });
    Reply::Agents {
        session: "s".into(),
        agents: rows.collect(),
    }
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

fn show(page: &mut Page, agent: &str) {
    let target = key(&target(agent));
    assert!(page.act(Action::Show { target }, String::new()));
}

fn prompt(page: &mut Page, id: &str, text: &str) {
    let (target, text) = (key(&target("a")), text.to_owned());
    assert!(page.act(
        Action::Prompt {
            target,
            text,
            queue: false,
            again: false
        },
        id.to_owned()
    ));
}

/// Shows `a`, with the rows 2 and 3 of its conversation. `b` is there too.
fn page() -> Page {
    let mut page = Page::default();
    page.machines(machine("n"));
    page.round();
    answer(&mut page, listed(&["a", "b"]));
    show(&mut page, "a");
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
    let Some(Tell::Chat { first, rows, .. }) = chat else {
        return (usize::MAX, Vec::new());
    };
    (first, rows.into_iter().map(|row| row.id).collect())
}

fn sent(page: &mut Page) -> Vec<(Sending, Option<String>)> {
    let pending = page.shown().map(|view| view.pending()).unwrap_or_default();
    pending.into_iter().map(|it| (it.state, it.why)).collect()
}

#[test]
fn the_person_picks_whom_they_talk_to_and_the_page_shows_it() {
    let mut page = page();
    assert_eq!(page.picked(), None);
    let b = key(&target("b"));
    assert!(page.act(Action::Companion { target: b.clone() }, String::new()));
    let picked = page.picked();
    assert_eq!(picked, Some((target("b"), "title b on laptop".to_owned())));
    assert_eq!(page.picked(), None);
    page.companion(Some(target("b")));
    let told = page.tells();
    let [Tell::World { companion, .. }] = told.as_slice() else {
        return assert!(told.is_empty(), "{told:?}");
    };
    assert_eq!(companion.as_ref(), Some(&b));
}

#[test]
fn a_change_is_counted_from_the_first_row_the_page_has() {
    let change = |reply| {
        let mut page = page();
        let told = next(&mut page, reply);
        (told, shown(&mut page))
    };
    let rows_at = |at, texts: &[&str]| {
        vec![Tell::Rows {
            target: key(&target("a")),
            at,
            rows: rows(texts),
        }]
    };
    // At the end, in the last row, and in the very first that is here.
    let (told, now) = change(delta(11, 4, &["e"]));
    assert_eq!(told, rows_at(2, &["e"]));
    assert_eq!(now.1, ["c", "d", "e"]);
    assert_eq!(change(delta(11, 3, &["x"])).0, rows_at(1, &["x"]));
    let (told, now) = change(delta(11, 2, &["x"]));
    assert_eq!(told, rows_at(0, &["x"]));
    assert_eq!(now, (2, vec!["x".to_owned()]));
    // One above it: the chat is told again.
    let (told, now) = change(delta(11, 1, &["y", "x"]));
    assert!(matches!(
        told.as_slice(),
        [Tell::Chat { first: 1, rows, .. }] if rows.len() == 2
    ));
    assert_eq!(now, (1, vec!["y".to_owned(), "x".to_owned()]));
    // Rows that are gone, and nothing at all.
    assert_eq!(change(delta(11, 3, &[])).0, rows_at(1, &[]));
    assert_eq!(change(delta(11, 4, &[])).0, []);
}

#[test]
fn older_rows_come_once_and_again_if_they_were_out_of_date() {
    let mut page = page();
    let older = || Action::Older {
        target: key(&target("a")),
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
        target: key(&target("a")),
        first,
        rows: rows(&["a", "b"]),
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
        let (target, id) = (key(&target("a")), "c".to_owned());
        assert!(page.act(Action::Whole { target, id }, String::new()));
    };
    let told = |page: &mut Page| match page.tells().pop() {
        Some(Tell::Whole { row, why, .. }) => (row.map(|row| row.id), why),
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
        let (row, why) = told(&mut page);
        assert!(row.is_none() && why.is_some());
        page.round();
        answer(&mut page, delta(10, 4, &[]));
        answer(&mut page, listed(&["a", "b"]));
        page.tells();
        assert_eq!(page.asks(), [], "it asks for ever");
    }
}

/// Each button that says so waits for its own answer, also when the person
/// looks at another agent meanwhile.
#[test]
fn every_row_that_is_wanted_whole_is_answered() {
    let want = |page: &mut Page, id: &str| {
        let (target, id) = (key(&target("a")), id.to_owned());
        assert!(page.act(Action::Whole { target, id }, String::new()));
    };
    let part = |id: &str| Reply::Part {
        text: serde_json::to_string(&rows(&[id]).pop()).unwrap_or_default(),
        more: false,
    };
    let told = |page: &mut Page| {
        let tells = page.tells().into_iter();
        let whole = tells.filter_map(|tell| match tell {
            Tell::Whole { id, row, .. } => Some((id, row.is_some())),
            _ => None,
        });
        whole.collect::<Vec<_>>()
    };
    let mut page = page();
    for id in ["c", "d", "c"] {
        want(&mut page, id);
    }
    answer(&mut page, part("c"));
    answer(&mut page, part("d"));
    assert_eq!(
        told(&mut page),
        [("c".to_owned(), true), ("d".to_owned(), true)]
    );

    want(&mut page, "c");
    let asked = asked(&mut page);
    show(&mut page, "b");
    page.take(&asked, Ok(part("c")));
    assert_eq!(told(&mut page), [("c".to_owned(), true)]);

    show(&mut page, "a");
    want(&mut page, "c");
    want(&mut page, "d");
    page.round();
    answer(&mut page, delta(10, 4, &[]));
    answer(&mut page, listed(&["b"]));
    assert_eq!(
        told(&mut page),
        [("c".to_owned(), false), ("d".to_owned(), false)]
    );
}

#[test]
fn a_lost_read_shows_reconnection_until_the_machine_answers() {
    let mut page = page();
    let notice = |page: &Page| match page.world() {
        Tell::World { nodes, .. } => nodes.into_iter().find_map(|node| node.why),
        _ => None,
    };
    page.round();
    let read = asked(&mut page);
    page.take(&read, Err(Lost::Unknown));
    assert_eq!(
        notice(&page).as_deref(),
        Some("not reachable, reconnecting")
    );
    assert_eq!(shown(&mut page).1, ["c", "d"]);
    show(&mut page, "b");
    next(&mut page, snapshot(1, 0, &["back"]));
    assert_eq!(notice(&page), None);
}

#[test]
fn a_lost_message_is_told_again_as_the_same() {
    let mut page = page();
    prompt(&mut page, "1", "hello");
    let first = asked(&mut page);
    assert_eq!(sent(&mut page), [(Sending::Sending, None)]);
    page.take(&first, Err(Lost::Unknown));
    let lost = (Sending::Unknown, Some("the link was lost".to_owned()));
    assert_eq!(sent(&mut page), std::slice::from_ref(&lost));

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
    show(&mut page, "b");
    assert_eq!(page.asks(), []);
    // The answer for the one shown before is kept for it, and not shown.
    page.take(&first, Ok(delta(11, 4, &["e"])));
    assert!(
        page.tells()
            .iter()
            .all(|it| !matches!(it, Tell::Rows { .. }))
    );
    let second = answer(&mut page, Reply::Rejected(Reject::Busy));
    assert_eq!(second.target, target("b"));
    assert_eq!(page.asks(), []);
    page.round();
    answer(&mut page, snapshot(3, 0, &["z"]));
    assert_eq!(shown(&mut page), (0, vec!["z".to_owned()]));
    show(&mut page, "a");
    assert_eq!(shown(&mut page).1, ["c", "d", "e"]);
}

#[test]
fn what_one_may_not_read_any_more_is_gone_and_ones_own_words_are_not() {
    let mut page = page();
    let (target, text) = (key(&target("a")), "half".to_owned());
    page.act(Action::Draft { target, text }, String::new());
    show(&mut page, "b");
    page.round();
    answer(&mut page, snapshot(3, 0, &["secret"]));
    answer(&mut page, Reply::Rejected(Reject::Denied));
    let (first, rows) = shown(&mut page);
    assert_eq!((first, rows.len()), (0, 0));
    assert!(!format!("{:?}", page.all()).contains("secret"));
    show(&mut page, "a");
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
        target: key(&target("a")),
        turn: "run 4".to_owned(),
    };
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
    let told = serde_json::to_string(&Tell::Rows {
        target: "k1".to_owned(),
        at: 1,
        rows: row,
    });
    let wanted = r#"{"t":"rows","target":"k1","at":1,"rows":[{"id":"c","kind":"user","text":"c","cut":true}]}"#;
    assert_eq!(told.ok().as_deref(), Some(wanted));
}

#[test]
fn a_message_of_the_tab_keeps_its_id_and_is_settled_once() {
    let mut page = page();
    prompt(&mut page, "from the tab", "hello");
    let first = asked(&mut page);
    // The tab did not hear of it, and says it again.
    prompt(&mut page, "from the tab", "hello");
    assert_eq!(page.asks(), []);
    page.take(&first, Err(Lost::Unknown));
    let settled = |page: &mut Page| {
        let told = page.tells().into_iter();
        let ids = told.filter_map(|tell| match tell {
            Tell::Settled { id } => Some(id),
            _ => None,
        });
        ids.collect::<Vec<_>>()
    };
    assert_eq!(settled(&mut page), Vec::<String>::new());

    // Rig began anew, and the tab has it still.
    let mut page = self::page();
    prompt(&mut page, "from the tab", "hello");
    let through = cursor(12);
    assert_eq!(answer(&mut page, Reply::Accepted { through }), first);
    assert_eq!(settled(&mut page), ["from the tab"]);
}

#[test]
fn a_draft_is_found_again_after_a_restart() {
    let mut before = page();
    let (target, text) = (key(&target("a")), "half".to_owned());
    before.act(Action::Draft { target, text }, String::new());
    let mut page = Page::default();
    page.remember(before.words());
    page.machines(machine("n"));
    assert_eq!(page.words(), before.words());
    answer(&mut page, listed(&["a", "b"]));
    assert_eq!(page.words(), before.words());
    show(&mut page, "a");
    let chat = page.all().pop();
    assert!(matches!(chat, Some(Tell::Chat { draft, .. }) if draft == "half"));
}

#[test]
fn a_new_session_and_a_machine_that_was_taken_out_leave_nothing() {
    let mut page = page();
    page.round();
    answer(&mut page, delta(10, 4, &[]));
    let Reply::Agents { agents, .. } = listed(&["a"]) else {
        return;
    };
    let session = "another".to_owned();
    answer(&mut page, Reply::Agents { session, agents });
    assert_eq!(shown(&mut page).1, Vec::<String>::new());
    let mut a = target("a");
    assert!(
        page.key(&a).is_some(),
        "the one that was shown stays, and is gone"
    );
    a.session = "another".to_owned();
    assert!(page.key(&a).is_some());
    page.machines(Vec::new());
    assert_eq!(page.key(&a), None);
    assert_eq!(shown(&mut page).1, Vec::<String>::new());
}

#[test]
fn a_message_can_wait_for_the_end_of_the_turn() {
    let mut page = page();
    let target = key(&target("a"));
    let said = format!(r#"{{"t":"prompt","target":"{target}","text":"later","queue":true}}"#);
    let action: Option<Action> = serde_json::from_str(&said).ok();
    assert!(action.is_some_and(|action| page.act(action, "1".to_owned())));
    assert!(matches!(
        asked(&mut page).op,
        Op::Submit { queue: true, .. }
    ));
}

/// What the page is told of the messages in sight.
fn pending(page: &mut Page) -> Vec<(String, Sending)> {
    let pending = page.shown().map(|view| view.pending()).unwrap_or_default();
    pending.into_iter().map(|it| (it.text, it.state)).collect()
}

fn settled(told: &[Tell], id: &str) -> bool {
    told.contains(&Tell::Settled { id: id.to_owned() })
}

/// The machine is taken out while its conversation is in sight, and paired
/// again, as `n2`. What was read is gone, what the person wrote is there until it
/// is dismissed, and nothing of it goes out, whoever asks for it.
#[test]
fn a_machine_that_was_taken_out_gets_nothing_once_it_is_back() {
    let mut page = page();
    let a = key(&target("a"));
    prompt(&mut page, "arrived", "first");
    let first = page.asks();
    assert_eq!(first.len(), 1);
    prompt(&mut page, "waits", "second");
    let draft = Action::Draft {
        target: a.clone(),
        text: "half".to_owned(),
    };
    assert!(page.act(draft, String::new()));
    page.companion(Some(target("a")));
    page.tells();

    page.machines(machine("n2"));
    let told = page.tells();
    assert!(settled(&told, "arrived") && settled(&told, "waits"));
    let kept = [
        ("first".to_owned(), Sending::Unknown),
        ("second".to_owned(), Sending::Refused),
    ];
    assert_eq!(pending(&mut page), kept);
    let chat = told.iter().find_map(|tell| match tell {
        Tell::Chat { rows, draft, .. } => Some((rows.len(), draft.as_str())),
        _ => None,
    });
    assert_eq!(chat, Some((0, "half")), "{told:?}");
    // Whom the person talks to is there still, and is nobody else.
    let Tell::World {
        agents, companion, ..
    } = page.world()
    else {
        return;
    };
    assert_eq!(companion.as_ref(), Some(&a));
    let agents: Vec<_> = agents.iter().map(|it| (&it.target, it.state)).collect();
    assert_eq!(agents, [(&a, "Unknown")]);

    answer(&mut page, listed(&["a"]));
    let mut new = target("a");
    new.node = "n2".to_owned();
    assert_eq!(page.key(&new), Some(key(&new).as_str()));
    assert_ne!(key(&new), a);
    // What is late, what a tab still has, and who types there.
    for asked in &first {
        page.take(asked, Err(Lost::Unknown));
    }
    for id in ["waits", "from the tab"] {
        prompt(&mut page, id, "third");
        assert!(settled(&page.tells(), id), "{id}");
    }
    page.round();
    assert!(page.asks().iter().all(|it| it.op.reads()));

    // They stay while another is looked at, and over a restart.
    let show = Action::Show { target: key(&new) };
    assert!(page.act(show, String::new()));
    let mut again = Page::default();
    again.remember(page.words());
    again.machines(machine("n2"));
    self::show(&mut again, "a");
    let third = ("third".to_owned(), Sending::Refused);
    let all: Vec<_> = kept.into_iter().chain([third]).collect();
    assert_eq!(pending(&mut again), all);
    assert!(again.asks().iter().all(|it| it.op.reads()));
    for id in ["arrived", "waits", "from the tab"] {
        let (target, id) = (a.clone(), id.to_owned());
        assert!(again.act(Action::Dismiss { target, id }, String::new()));
    }
    assert_eq!(pending(&mut again), []);
    // None of them was the draft, so that one is there still.
    let words = again.words().remove(&a).unwrap_or_default();
    assert_eq!((words.draft.as_str(), words.kept), ("half", Vec::new()));
}

/// A message goes to an agent that ended while Rig was down. The tab has sent it
/// before, so it is not said to be refused. A key that nobody made is nobody's.
#[test]
fn what_is_sent_again_to_who_is_gone_is_uncertain() {
    let mut page = page();
    let gone = key(&target("ended"));
    let again = Action::Prompt {
        target: gone.clone(),
        text: "hello".to_owned(),
        queue: false,
        again: true,
    };
    assert!(page.act(again.clone(), "1".to_owned()));
    let show = |target: &str| Action::Show {
        target: target.to_owned(),
    };
    assert!(page.act(show(&gone), String::new()));
    let kept = [("hello".to_owned(), Sending::Unknown)];
    assert_eq!(pending(&mut page), kept);
    assert!(settled(&page.tells(), "1"));
    // Said once more, it is there once.
    assert!(page.act(again, "1".to_owned()));
    assert_eq!(pending(&mut page), kept);
    assert!(settled(&page.tells(), "1"));
    assert_eq!(page.asks(), []);
    assert!(!page.act(show("none"), String::new()));

    // It is there again, in the same session: it has its words, and is read.
    page.round();
    for asked in page.asks() {
        page.take(&asked, Ok(listed(&["a", "ended"])));
    }
    assert_eq!(pending(&mut page), kept);
    let read = asked(&mut page);
    assert_eq!(
        (read.target, read.op),
        (target("ended"), Op::Read { after: None })
    );
}

/// Its machine is out of reach since Rig began anew. What the person wrote is in
/// sight, what may have arrived waits for that machine, and the rest is refused.
#[test]
fn words_for_a_machine_that_is_out_of_reach_are_in_sight() {
    let mut before = page();
    prompt(&mut before, "1", "first");
    let first = asked(&mut before);
    before.take(&first, Err(Lost::Unsent));
    let mut page = Page::default();
    page.remember(before.words());
    page.machines(machine("n"));
    let a = key(&target("a"));
    let show = || Action::Show { target: a.clone() };
    assert!(page.act(show(), String::new()));
    let list = asked(&mut page);
    page.take(&list, Err(Lost::Unknown));
    page.machines(machine("n"));
    assert!(page.act(show(), String::new()));
    let kept = ("first".to_owned(), Sending::Refused);
    assert_eq!(pending(&mut page), std::slice::from_ref(&kept));
    let again = Action::Prompt {
        target: a.clone(),
        text: "lost".to_owned(),
        queue: false,
        again: true,
    };
    assert!(page.act(again.clone(), "2".to_owned()));
    let waits = ("lost".to_owned(), Sending::Unknown);
    assert_eq!(pending(&mut page), [kept.clone(), waits]);

    page.round();
    answer(&mut page, listed(&["a"]));
    assert!(page.act(again, "2".to_owned()));
    assert_eq!(
        pending(&mut page),
        [kept, ("lost".to_owned(), Sending::Sending)]
    );
    assert!(
        page.asks()
            .iter()
            .any(|it| matches!(it.op, Op::Submit { .. }))
    );
}

/// One that is refused stays when the next one is sent.
#[test]
fn a_refused_message_stays_until_it_is_dismissed() {
    let mut page = page();
    prompt(&mut page, "1", "first");
    let first = asked(&mut page);
    page.take(&first, Err(Lost::Unsent));
    prompt(&mut page, "2", "second");
    let both = [
        ("first".to_owned(), Sending::Refused),
        ("second".to_owned(), Sending::Sending),
    ];
    assert_eq!(pending(&mut page), both);
    let (target, id) = (key(&target("a")), "1".to_owned());
    assert!(page.act(Action::Dismiss { target, id }, String::new()));
    assert_eq!(pending(&mut page), both.get(1..).unwrap_or_default());
}

/// The agent the person talks to ends. It stays, and says so.
#[test]
fn whom_the_person_talks_to_stays_in_the_list_when_it_ends() {
    let mut page = page();
    page.companion(Some(target("b")));
    page.round();
    answer(&mut page, delta(10, 4, &[]));
    answer(&mut page, listed(&["a"]));
    let b = key(&target("b"));
    let world = page.all().into_iter().next();
    let Some(Tell::World {
        agents, companion, ..
    }) = world
    else {
        return assert!(page.views.is_empty(), "nothing is told");
    };
    assert_eq!(companion.as_ref(), Some(&b));
    let row = agents.iter().find(|it| it.target == b);
    assert_eq!(row.map(|it| it.status.as_str()), Some("no longer there"));
}

/// What the page sends, as JSON.
fn says(page: &mut Page, said: &serde_json::Value, id: &str) -> bool {
    let action: Option<Action> = serde_json::from_value(said.clone()).ok();
    action.is_some_and(|action| page.act(action, id.to_owned()))
}

/// What `tell` has under `name`, once it is JSON.
fn field(tell: &Tell, name: &str) -> serde_json::Value {
    let tell = serde_json::to_value(tell).unwrap_or_default();
    tell.get(name).cloned().unwrap_or_default()
}

/// The turn that the page shows for `a`.
fn seen_turn(page: &Page) -> serde_json::Value {
    let world = page.world();
    let agents = field(&world, "agents");
    agents.pointer("/0/turn").cloned().unwrap_or_default()
}

/// The person presses Stop, and by the time it is here the next turn runs.
#[test]
fn a_late_stop_stops_no_later_turn() {
    let mut page = page();
    next(&mut page, delta(11, 4, &[]));
    let turn = seen_turn(&page);
    assert!(turn.is_string(), "the page does not know the turn: {turn}");
    let mut later = delta(12, 4, &["e"]);
    if let Reply::Delta { turn, .. } = &mut later {
        *turn = Some(5);
    }
    next(&mut page, later);
    let target = key(&target("a"));
    let stop = serde_json::json!({"t": "stop", "target": target, "turn": turn});
    assert!(says(&mut page, &stop, "1"));
    let asked = page.asks().into_iter().next().map(|it| it.op);
    let id = "1".to_owned();
    assert_eq!(asked, Some(Op::Cancel { id, turn: 4 }));

    // After a restart of its session the same number is another turn.
    page.round();
    let mut anew = snapshot(1, 0, &["f"]);
    if let Reply::Snapshot { through, turn, .. } = &mut anew {
        (through.run, *turn) = ("another".to_owned(), Some(4));
    }
    answer(&mut page, anew);
    page.tells();
    assert!(says(&mut page, &stop, "2"));
    let stops = |it: &Request| matches!(it.op, Op::Cancel { .. });
    assert!(!page.asks().iter().any(stops));
    let told = page.tells();
    assert!(
        told.iter()
            .any(|it| matches!(it, Tell::Notice { text, .. } if text.contains("Not stopped"))),
        "{told:?}"
    );
}

/// What is told of one conversation names it, as the page can show another by then.
#[test]
fn what_is_told_of_rows_and_messages_names_the_agent() {
    let mut page = page();
    let a = serde_json::json!(key(&target("a")));
    let told = next(&mut page, delta(11, 4, &["e"]));
    let rows = told.iter().find(|it| matches!(it, Tell::Rows { .. }));
    assert_eq!(rows.map(|it| field(it, "target")), Some(a.clone()));
    prompt(&mut page, "1", "hello");
    let told = page.tells();
    let pending = told.iter().find(|it| matches!(it, Tell::Pending { .. }));
    assert_eq!(pending.map(|it| field(it, "target")), Some(a));
}

/// Rig began anew while the other machine is off. A message that may have arrived is
/// in sight at once, and goes again only while the person leaves it there.
#[test]
fn a_message_that_may_have_arrived_is_in_sight_while_its_machine_is_off() {
    for dismissed in [false, true] {
        let mut page = Page::default();
        page.machines(machine("n"));
        let a = key(&target("a"));
        let show = serde_json::json!({"t": "show", "target": a});
        let again = serde_json::json!({
            "t": "prompt", "target": a, "text": "deploy it", "again": true,
        });
        assert!(says(&mut page, &show, "0"));
        assert!(says(&mut page, &again, "1"), "it is shown nowhere");
        let waits = [("deploy it".to_owned(), Sending::Unknown)];
        assert_eq!(pending(&mut page), waits);
        let list = asked(&mut page);
        page.take(&list, Err(Lost::Unknown));
        page.machines(machine("n"));
        assert_eq!(pending(&mut page), waits);
        let world = page.world();
        let status = field(&world, "agents");
        assert!(status.pointer("/0/target").is_some_and(|it| *it == a));
        if dismissed {
            let dismiss = serde_json::json!({"t": "dismiss", "target": a, "id": "1"});
            assert!(says(&mut page, &dismiss, "2"));
            assert!(settled(&page.tells(), "1"));
        }

        page.round();
        answer(&mut page, listed(&["a"]));
        let asks = page.asks();
        let mut ids = asks.iter().filter_map(|it| match &it.op {
            Op::Submit { id, .. } => Some((id.as_str(), &it.target)),
            _ => None,
        });
        let agent = target("a");
        let wanted = (!dismissed).then_some(("1", &agent));
        assert_eq!(ids.next(), wanted);
    }
    // The machine is back without that agent.
    let mut page = Page::default();
    page.machines(machine("n"));
    let a = key(&target("a"));
    for (id, again) in [("1", true), ("2", false)] {
        let said = serde_json::json!({
            "t": "prompt", "target": a, "text": id, "again": again,
        });
        assert!(says(&mut page, &said, id));
    }
    answer(&mut page, listed(&["b"]));
    show(&mut page, "a");
    let kept = [
        ("1".to_owned(), Sending::Unknown),
        ("2".to_owned(), Sending::Refused),
    ];
    assert_eq!(pending(&mut page), kept);
    let told = page.tells();
    assert!(settled(&told, "1") && settled(&told, "2"), "{told:?}");
}

/// What is typed before the agents are listed is not put back by an older draft.
#[test]
fn the_newest_draft_stays_while_rig_begins_anew() {
    let mut page = Page::default();
    page.machines(machine("n"));
    let target = key(&target("a"));
    for text in ["half", "half a sentence"] {
        let said = serde_json::json!({"t": "draft", "target": target, "text": text});
        assert!(says(&mut page, &said, ""), "it waits, and comes late");
    }
    let draft = |page: &Page| page.words().get(&target).map(|it| it.draft.clone());
    assert_eq!(draft(&page).as_deref(), Some("half a sentence"));
    answer(&mut page, listed(&["a"]));
    assert_eq!(draft(&page).as_deref(), Some("half a sentence"));
}

/// A message ends the draft that it was, and no other.
#[test]
fn a_message_leaves_a_draft_that_is_something_else() {
    let mut page = page();
    let target = key(&target("a"));
    let draft = |text: &str| Action::Draft {
        target: target.clone(),
        text: text.to_owned(),
    };
    page.act(draft("for later"), String::new());
    prompt(&mut page, "1", "now");
    let kept = page.words().get(&target).map(|it| it.draft.clone());
    assert_eq!(kept.as_deref(), Some("for later"));
    prompt(&mut page, "2", "for later");
    assert_eq!(page.words().get(&target), None);
}

/// Two messages to one agent, one right after the other, go in this order.
#[test]
fn messages_to_one_agent_go_one_after_the_other() {
    let mut page = page();
    prompt(&mut page, "1", "first");
    prompt(&mut page, "2", "second");
    let id = |asked: &Request| match &asked.op {
        Op::Submit { id, .. } => id.clone(),
        _ => String::new(),
    };
    let first = asked(&mut page);
    assert_eq!(id(&first), "1");
    assert_eq!(page.asks(), [], "the second could overtake it");
    page.take(
        &first,
        Ok(Reply::Accepted {
            through: cursor(12),
        }),
    );
    let asks = page.asks();
    assert!(asks.iter().any(|asked| id(asked) == "2"), "{asks:?}");
}

/// What goes over a link names the machine by its id, which is longer than what the
/// page knows it by. A message that would be too long then is refused at once.
#[test]
fn a_message_is_as_long_as_its_link_sends_it() {
    let mut page = page();
    let size = |asked: &Request| {
        let mut asked = asked.clone();
        asked.target.node = "f".repeat(64);
        serde_json::to_vec(&asked).map_or(0, |it| it.len())
    };
    prompt(&mut page, "1", "");
    let empty = size(&answer(&mut page, Reply::Rejected(Reject::Denied)));
    for (id, more, goes) in [("2", 0, true), ("3", 1, false)] {
        let text = "x".repeat(MAX_REQUEST - empty + more);
        prompt(&mut page, id, &text);
        let asks = page.asks();
        assert_eq!(asks.len(), usize::from(goes), "{more} too long");
        for asked in &asks {
            assert_eq!(size(asked), MAX_REQUEST);
            page.take(asked, Ok(Reply::Rejected(Reject::Denied)));
        }
        let kept = sent(&mut page).pop();
        let why = kept.as_ref().and_then(|(_, why)| why.as_deref());
        assert_eq!(why.is_some_and(|why| why.contains("too long")), !goes);
        assert!(pending(&mut page).iter().any(|(kept, _)| *kept == text));
    }
}
