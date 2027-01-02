use super::*;
use crate::RowKind;

/// When the tests begin.
const NOW: u64 = 1_000_000_000;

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

fn agent_row(agent: &str) -> AgentRow {
    AgentRow {
        agent: agent.to_owned(),
        title: format!("title {agent}"),
        state: AgentState::Idle,
        kept: false,
        tool: None,
        about: None,
    }
}

fn listed(agents: &[&str]) -> Reply {
    Reply::Agents {
        session: "s".into(),
        agents: agents.iter().map(|agent| agent_row(agent)).collect(),
    }
}

/// The one request that is to be sent now.
fn asked(page: &mut Page) -> Request {
    let asks = page.asks();
    assert_eq!(asks.len(), 1, "{asks:?}");
    asks.into_iter().next().unwrap_or_else(|| Request {
        target: target("none"),
        op: Op::ListAbout,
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
            attached: Vec::new(),
            target,
            text,
            queue: false,
            age: 0,
        },
        id.to_owned()
    ));
}

/// Shows `a`, with the rows 2 and 3 of its conversation. `b` is there too.
fn page() -> Page {
    let mut page = Page::default();
    page.at(NOW);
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
fn the_offer_after_a_session_ends_is_not_a_change_of_partner() {
    let mut page = page();
    let shown = page.in_sight();
    assert!(shown.is_some());
    let chosen = Target {
        session: "gone".into(),
        ..target("b")
    };
    page.companion(Some(chosen.clone()));
    page.ended(Some("Cedar".into()), shown.clone());
    let told = page.tells();
    let suggestion = shown.map(|(target, _)| key(&target));
    assert!(told.iter().any(|line|matches!(line,Tell::World{companion:Some(it),ended:Some(ended),next:Some(next),..}
        if *it==key(&chosen) && ended.get("name").and_then(serde_json::Value::as_str)==Some("Cedar") && next.get("target").and_then(serde_json::Value::as_str)==suggestion.as_deref())));
    assert!(page.picked().is_none());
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
    page.act(
        Action::Draft {
            target,
            text,
            at: None,
        },
        String::new(),
    );
    show(&mut page, "b");
    page.round();
    answer(&mut page, snapshot(3, 0, &["secret"]));
    answer(&mut page, Reply::Rejected(Reject::Denied));
    let (first, rows) = shown(&mut page);
    assert_eq!((first, rows.len()), (0, 0));
    assert!(!format!("{:?}", page.all()).contains("secret"));
    show(&mut page, "a");
    assert_eq!(drafts(&mut page), ["half"]);
    // It is back, and read from the start.
    page.round();
    let asked = answer(&mut page, listed(&["a"]));
    assert_eq!(asked.op, Op::ListAbout);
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
    assert_eq!(page.key(&a), None);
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

/// What is in the boxes of a page that is new.
fn drafts(page: &mut Page) -> Vec<String> {
    let all = page.all().into_iter().find_map(|tell| match tell {
        Tell::Drafts { drafts, .. } => Some(drafts),
        _ => None,
    });
    all.unwrap_or_default().into_values().collect()
}

/// The messages in sight: the text, the state, and whether there is a button to send.
fn letters(page: &Page) -> Vec<(String, Sending, bool)> {
    let all = page.pending().into_iter();
    all.map(|it| (it.text, it.state, it.sends)).collect()
}

fn letter(text: &str, state: Sending, sends: bool) -> (String, Sending, bool) {
    (text.to_owned(), state, sends)
}

/// The messages that go out now.
fn goes(page: &mut Page) -> Vec<Request> {
    let asks = page.asks().into_iter();
    asks.filter(|asked| !asked.op.reads()).collect()
}

/// A round in which the machine answers, and the messages that go out then.
fn round(page: &mut Page, agents: &[&str]) -> Vec<Request> {
    page.round();
    let mut goes = Vec::new();
    loop {
        let asks = page.asks();
        if asks.is_empty() {
            return goes;
        }
        for asked in asks {
            match &asked.op {
                Op::ListAbout => page.take(&asked, Ok(listed(agents))),
                Op::Read { .. } => page.take(&asked, Ok(snapshot(10, 2, &["c", "d"]))),
                _ => goes.push(asked),
            }
        }
    }
}

fn press(page: &mut Page, t: &str, id: &str) {
    let said = serde_json::json!({"t": t, "target": key(&target("a")), "id": id});
    assert!(says(page, &said, ""));
}

#[test]
fn a_lost_message_is_tried_again_as_the_same_for_a_minute() {
    let mut page = page();
    prompt(&mut page, "1", "hello");
    let first = goes(&mut page);
    assert_eq!(letters(&page), [letter("hello", Sending::Sending, false)]);
    let lost = |page: &mut Page, why: Lost| {
        for asked in &first {
            page.take(asked, Err(why));
        }
    };
    lost(&mut page, Lost::Unknown);
    let unknown = [letter("hello", Sending::Unknown, true)];
    assert_eq!(letters(&page), unknown);
    assert_eq!(goes(&mut page), [], "before the next round");
    page.at(NOW + 59_000);
    assert_eq!(round(&mut page, &["a", "b"]), first);
    // What did not leave this time may have arrived the first time.
    lost(&mut page, Lost::Unsent);
    assert_eq!(letters(&page), unknown);

    // The minute is over, and it goes only if the person wants it.
    page.at(NOW + 61_000);
    assert_eq!(round(&mut page, &["a", "b"]), []);
    assert_eq!(letters(&page), unknown);
    press(&mut page, "again", "1");
    assert_eq!(goes(&mut page), first);
    for asked in &first {
        let through = cursor(12);
        page.take(asked, Ok(Reply::Accepted { through }));
    }
    assert_eq!(letters(&page), [letter("hello", Sending::Arrived, false)]);
    next(&mut page, delta(11, 4, &[]));
    assert_eq!(letters(&page).len(), 1);
    next(&mut page, delta(12, 4, &["hello"]));
    assert_eq!(letters(&page), []);
}

/// The order is that of Enter, through everything that is not known.
#[test]
fn a_later_message_waits_for_the_one_before() {
    let mut page = page();
    prompt(&mut page, "1", "first");
    prompt(&mut page, "2", "second");
    let first = goes(&mut page);
    assert_eq!(first.len(), 1, "the second could overtake it");
    for asked in &first {
        page.take(asked, Err(Lost::Unknown));
    }
    let both = [
        letter("first", Sending::Unknown, true),
        letter("second", Sending::Waits, false),
    ];
    assert_eq!(letters(&page), both);
    // Also after Rig began anew, which knows both from its disk.
    let mut page = Page::with(page.desk().clone());
    page.at(NOW + 1000);
    page.machines(machine("n"));
    assert_eq!(letters(&page), both);
    assert_eq!(round(&mut page, &["a", "b"]), first);
    for asked in &first {
        page.take(asked, Err(Lost::Unknown));
    }
    page.at(NOW + 61_000);
    assert_eq!(round(&mut page, &["a"]), []);
    press(&mut page, "dismiss", "1");
    // Nobody may want the second any more.
    assert_eq!(goes(&mut page), []);
    assert_eq!(letters(&page), [letter("second", Sending::Asks, true)]);
    press(&mut page, "again", "2");
    assert_eq!(goes(&mut page).len(), 1);
}

#[test]
fn a_refusal_is_told_from_what_is_uncertain() {
    let comes = |replies: &[Result<Reply, Lost>]| {
        let mut page = page();
        prompt(&mut page, "1", "hello");
        for reply in replies {
            for asked in round(&mut page, &["a", "b"]) {
                page.take(&asked, reply.clone());
            }
        }
        letters(&page).pop().map(|(_, state, _)| state)
    };
    let no = |reject| Ok(Reply::Rejected(reject));
    for reject in [Reject::Denied, Reject::Unsaved] {
        assert_eq!(comes(&[no(reject)]), Some(Sending::Refused));
    }
    // It is tried again, and did not happen so far.
    for reply in [no(Reject::Busy), Err(Lost::Unsent)] {
        assert_eq!(comes(&[reply]), Some(Sending::Waits));
    }
    assert_eq!(comes(&[no(Reject::Uncertain)]), Some(Sending::Unknown));
    let after = [Err(Lost::Unknown), no(Reject::Denied)];
    assert_eq!(comes(&after), Some(Sending::Unknown));

    // It is too long as JSON, though not as text.
    let mut page = page();
    prompt(&mut page, "1", &"\u{1}".repeat(MAX_REQUEST / 6));
    assert_eq!(goes(&mut page), []);
    let refused = letters(&page).pop().map(|(_, state, _)| state);
    assert_eq!(refused, Some(Sending::Refused));
}

/// A tab says again what it has no answer to. It is done once, by its number.
#[test]
fn what_was_done_is_done_once_also_after_a_restart() {
    let mut page = page();
    let a = key(&target("a"));
    let prompt = |text: &str| Action::Prompt {
        attached: Vec::new(),
        target: a.clone(),
        text: text.to_owned(),
        queue: false,
        age: 0,
    };
    for _ in 0..2 {
        assert!(page.did("tab", 1, Some(prompt("one"))));
    }
    let mut page = Page::with(page.desk().clone());
    page.at(NOW);
    page.did("tab", 1, Some(prompt("one")));
    // Nobody understands the second, and the third comes all the same.
    assert!(!page.did("tab", 2, None));
    page.did("tab", 3, Some(prompt("three")));
    let texts = letters(&page).into_iter().map(|(text, ..)| text);
    assert_eq!(texts.collect::<Vec<_>>(), ["one", "three"]);
    // A page that was loaded anew counts from one.
    page.did("another", 1, Some(prompt("other")));
    assert_eq!(letters(&page).len(), 3);
}

/// There is somebody to write to as soon as there are agents, and it is the one who
/// was in sight before.
#[test]
fn an_agent_is_in_sight_without_a_choice_and_stays_so() {
    let mut page = Page::default();
    page.machines(machine("n"));
    answer(&mut page, listed(&["a", "b"]));
    let shown = |page: &mut Page| match page.all().pop() {
        Some(Tell::Chat { target, .. }) => target,
        _ => None,
    };
    assert_eq!(shown(&mut page), Some(key(&target("a"))));
    show(&mut page, "b");
    let (b, text) = (key(&target("b")), "half".to_owned());
    page.act(
        Action::Draft {
            target: b.clone(),
            text,
            at: None,
        },
        String::new(),
    );
    let mut page = Page::with(page.desk().clone());
    page.machines(machine("n"));
    assert_eq!(shown(&mut page), Some(b.clone()));
    answer(&mut page, listed(&["a", "b"]));
    assert_eq!(shown(&mut page), Some(b));
    assert_eq!(drafts(&mut page), ["half"]);
}

/// What arrived ends with its row. An agent that closes first leaves it in sight,
/// with a word of why.
#[test]
fn what_arrived_and_was_not_read_back_says_so() {
    for closes in [false, true] {
        let mut page = page();
        prompt(&mut page, "1", "hello");
        for asked in goes(&mut page) {
            let through = cursor(99);
            page.take(&asked, Ok(Reply::Accepted { through }));
        }
        if closes {
            round(&mut page, &["b"]);
        } else {
            page.round();
            let mut anew = snapshot(1, 0, &["f"]);
            if let Reply::Snapshot { through, .. } = &mut anew {
                through.run = "another".to_owned();
            }
            answer(&mut page, anew);
        }
        assert_eq!(letters(&page), [letter("hello", Sending::Arrived, false)]);
        let why = page.pending().pop().and_then(|it| it.why);
        assert!(why.is_some(), "it only waits");
        press(&mut page, "dismiss", "1");
        assert_eq!(letters(&page), []);
    }
}

/// The machine is taken out while its conversation is in sight, and paired again, as
/// `n2`. What was read is gone, and what the person wrote is there until it is
/// dismissed. Nothing of it goes out, whoever asks for it.
#[test]
fn a_machine_that_was_taken_out_gets_nothing_once_it_is_back() {
    let mut page = page();
    let a = key(&target("a"));
    for (id, text) in [("1", "first"), ("2", "second")] {
        prompt(&mut page, id, text);
    }
    let first = goes(&mut page);
    let draft = Action::Draft {
        target: a.clone(),
        text: "half".to_owned(),
        at: None,
    };
    assert!(page.act(draft, String::new()));
    page.companion(Some(target("a")));
    page.tells();

    page.machines(machine("n2"));
    let kept = [
        letter("first", Sending::Unknown, false),
        letter("second", Sending::Refused, false),
    ];
    assert_eq!(letters(&page), kept);
    assert_eq!(shown(&mut page).1, Vec::<String>::new());
    assert_eq!(drafts(&mut page), ["half"]);
    let Tell::World { agents, .. } = page.world() else {
        return;
    };
    let agents: Vec<_> = agents.iter().map(|it| (&it.target, it.state)).collect();
    assert_eq!(
        agents,
        [(&a, "Unknown")],
        "whom the person talks to is there still"
    );

    round(&mut page, &["a"]);
    for asked in &first {
        page.take(asked, Err(Lost::Unknown));
    }
    prompt(&mut page, "3", "third");
    press(&mut page, "again", "1");
    assert_eq!(round(&mut page, &["a"]), []);
    // They stay over a restart.
    let mut page = Page::with(page.desk().clone());
    page.at(NOW);
    page.machines(machine("n2"));
    assert_eq!(round(&mut page, &["a"]), []);
    let third = letter("third", Sending::Refused, false);
    let all: Vec<_> = kept.into_iter().chain([third]).collect();
    assert_eq!(letters(&page), all);
    for id in ["1", "2", "3"] {
        press(&mut page, "dismiss", id);
    }
    assert_eq!(letters(&page), []);
}

/// Its machine is off. What is for it says so, goes within its minute, and after that
/// waits for the person.
#[test]
fn words_for_a_machine_that_is_off_are_in_sight_and_wait_a_minute() {
    for (later, state) in [(30_000, Sending::Sending), (90_000, Sending::Asks)] {
        let mut page = page();
        page.round();
        let read = asked(&mut page);
        page.take(&read, Err(Lost::Unknown));
        prompt(&mut page, "1", "hello");
        assert_eq!(goes(&mut page), []);
        assert_eq!(letters(&page), [letter("hello", Sending::Waits, false)]);
        let why = page.pending().pop().and_then(|it| it.why);
        assert!(why.is_some_and(|why| why.contains("machine")));
        page.at(NOW + later);
        let goes = round(&mut page, &["a", "b"]);
        assert_eq!(goes.len(), usize::from(state == Sending::Sending));
        let now = letters(&page).pop().map(|(_, state, _)| state);
        assert_eq!(now, Some(state));
    }
}

#[test]
fn a_refused_message_stays_and_holds_up_nobody() {
    let mut page = page();
    prompt(&mut page, "1", "first");
    for asked in goes(&mut page) {
        page.take(&asked, Ok(Reply::Rejected(Reject::Denied)));
    }
    prompt(&mut page, "2", "second");
    assert_eq!(goes(&mut page).len(), 1);
    let both = [
        letter("first", Sending::Refused, false),
        letter("second", Sending::Sending, false),
    ];
    assert_eq!(letters(&page), both);
    press(&mut page, "dismiss", "1");
    // Of one that is under way it is soon known.
    press(&mut page, "dismiss", "2");
    assert_eq!(letters(&page), both.get(1..).unwrap_or_default());
}

/// Words that no model got are the draft of their agent, whoever is in sight.
#[test]
fn what_is_taken_back_stands_before_the_draft_and_once() {
    let mut page = Page::default();
    let key = Page::key_of(&list("").target);
    page.takes_back(&key, &[]);
    assert_eq!(drafts(&mut page), Vec::<String>::new());
    page.takes_back(&key, &["one", "two"]);
    page.takes_back(&key, &["one", "two"]);
    assert_eq!(drafts(&mut page), ["one\n\ntwo"]);
    page.takes_back(&key, &["zero"]);
    assert_eq!(drafts(&mut page), ["zero\n\none\n\ntwo"]);
}

/// A message ends the draft that it was, and no other.
#[test]
fn a_message_leaves_a_draft_that_is_something_else() {
    let mut page = page();
    let (target, text) = (key(&target("a")), "for later".to_owned());
    page.act(
        Action::Draft {
            target,
            text,
            at: None,
        },
        String::new(),
    );
    prompt(&mut page, "1", "now");
    assert_eq!(drafts(&mut page), ["for later"]);
    prompt(&mut page, "2", "for later");
    assert_eq!(drafts(&mut page), Vec::<String>::new());
}

/// What goes over a link names the machine by its id, which is longer than what the
/// page knows it by. A message that would be too long then is refused at once.
#[test]
fn a_message_is_as_long_as_its_link_sends_it() {
    let size = |asked: &Request| {
        let mut asked = asked.clone();
        asked.target.node = "f".repeat(64);
        serde_json::to_vec(&asked).map_or(0, |it| it.len())
    };
    let sends = |text: &str| {
        let mut page = page();
        prompt(&mut page, "1", text);
        goes(&mut page).first().map(size)
    };
    let empty = sends("").unwrap_or_default();
    let most = "x".repeat(MAX_REQUEST - empty);
    assert_eq!(sends(&most), Some(MAX_REQUEST));
    assert_eq!(sends(&format!("{most}x")), None);
}

/// The try that got no answer may have arrived. Neither a removal nor a refusal after
/// it says otherwise, also if Rig began anew in between.
#[test]
fn nothing_later_rules_out_that_the_first_try_arrived() {
    for restarts in [false, true] {
        for removed in [false, true] {
            let mut page = page();
            prompt(&mut page, "1", "hello");
            let first = goes(&mut page);
            if restarts {
                page = Page::with(page.desk().clone());
                page.at(NOW);
                page.machines(machine("n"));
            } else {
                for asked in &first {
                    page.take(asked, Err(Lost::Unknown));
                }
            }
            if removed {
                page.machines(machine("n2"));
            } else {
                let again = round(&mut page, &["a", "b"]);
                assert_eq!(again, first);
                for asked in &again {
                    page.take(asked, Ok(Reply::Rejected(Reject::Denied)));
                }
            }
            let state = letters(&page).pop().map(|(_, state, _)| state);
            assert_eq!(state, Some(Sending::Unknown), "{restarts} {removed}");
        }
    }
}

#[test]
fn a_second_session_with_the_same_agent_id_does_not_replace_the_first() {
    let mut page = Page::default();
    page.machines(machine("n"));
    let session = |name: &str| crate::SessionRow {
        commands: None,
        first: None,
        folder: None,
        fox: None,
        why: None,
        tree: Default::default(),
        name: None,
        id: name.into(),
        start: name.into(),
        incarnation: name.into(),
        pid: 1,
        agents: vec![agent_row("same")],
    };
    let first = target("same");
    let second = Target {
        session: "other".into(),
        ..first.clone()
    };
    answer(
        &mut page,
        Reply::Sessions(vec![session("s"), session("other")]),
    );
    assert!(page.key(&first).is_some() && page.key(&second).is_some());
    assert_ne!(page.key(&first), page.key(&second));
    page.listed("n", Ok(Reply::Sessions(vec![session("other")])));
    assert!(page.key(&first).is_none() && page.key(&second).is_some());
}

#[test]
fn a_sessions_fox_follows_every_agent_even_when_it_changes() {
    let mut page = Page::default();
    page.machines(machine("n"));
    let ink = FoxRow {
        name: "Ink".into(),
        genes: "5150".into(),
    };
    for fox in [None, Some(ink), None] {
        let session = SessionRow {
            commands: None,
            id: "s".into(),
            start: "s".into(),
            incarnation: "s".into(),
            pid: 1,
            agents: vec![agent_row("one"), agent_row("two")],
            name: None,
            first: None,
            folder: None,
            fox: fox.clone(),
            why: None,
            tree: Default::default(),
        };
        page.listed("n", Ok(Reply::Sessions(vec![session])));
        assert!(matches!(page.world(), Tell::World { agents, .. }
            if agents.len() == 2 && agents.iter().all(|it| it.fox == fox)));
    }
}

#[test]
fn a_helper_says_whose_it_is_and_takes_no_number() {
    let mut page = Page::default();
    page.machines(machine("n"));
    let session = |name: &str, agents: &[&str], tree: &[(&str, &str)]| crate::SessionRow {
        commands: None,
        first: None,
        folder: None,
        fox: None,
        why: None,
        tree: (tree.iter())
            .map(|(agent, of)| ((*agent).to_owned(), (*of).to_owned()))
            .collect(),
        name: Some(name.into()),
        id: name.into(),
        start: name.into(),
        incarnation: name.into(),
        pid: 1,
        agents: (agents.iter())
            .map(|agent| AgentRow {
                title: (*agent).to_owned(),
                ..agent_row(agent)
            })
            .collect(),
    };
    let tree = [("below", "main"), ("deep", "below"), ("lost", "gone")];
    let mut first = session("roof", &["main", "below", "deep"], &tree);
    first.why = Some("not answering since 09:00 UTC".into());
    page.listed(
        "n",
        Ok(Reply::Sessions(vec![
            first,
            session("door", &["lost"], &tree),
        ])),
    );
    let Tell::World { agents, .. } = page.world() else {
        return assert!(matches!(page.world(), Tell::World { .. }));
    };
    let of = |name: &str| agents.iter().find(|agent| agent.name == name);
    let whose = |name: &str| {
        let above = of(name)?.of.as_ref()?;
        let above = agents.iter().find(|agent| agent.target == *above)?;
        Some(above.name.as_str())
    };
    // The session is as if it had one agent, whose helpers go by their own names.
    assert_eq!(
        (whose("below"), whose("deep")),
        (Some("roof"), Some("below"))
    );
    assert_eq!((whose("roof"), whose("door")), (None, None), "{agents:#?}");
    assert!(of("roof").is_some_and(|a| a.old
        && a.busy
        && a.state == "Unknown"
        && page.stale(&a.target) == Some(a.status.as_str())));
    assert!(of("door").is_some_and(|a| !a.old && page.stale(&a.target).is_none()));
    let number = |name: &str| of(name).map(|agent| agent.number);
    assert_eq!(
        ["roof", "below", "deep", "door"].map(number),
        [Some(1), Some(0), Some(0), Some(2)]
    );
}

#[test]
fn a_session_goes_by_its_name_or_its_folder_and_first_words() {
    let row = |id: &str, name: Option<&str>, folder: Option<&str>, first: Option<&str>| {
        crate::SessionRow {
            commands: None,
            id: id.into(),
            start: id.into(),
            incarnation: format!("run {id}"),
            pid: 1,
            agents: vec![crate::AgentRow {
                title: "main".into(),
                ..agent_row("main")
            }],
            name: name.map(str::to_owned),
            first: first.map(str::to_owned),
            folder: folder.map(str::to_owned),
            fox: None,
            why: None,
            tree: Default::default(),
        }
    };
    let rows = vec![
        row("1", Some("roof"), Some("/w/house"), Some("mend it")),
        row("2", Some(" "), Some("/w/house/"), Some("paint\u{1b} it")),
        row("3", None, Some("/w/yard"), None),
        row("4", None, Some("/v/yard"), None),
        row("5", None, None, None),
    ];
    let names = [
        "roof",
        "house · paint it",
        "yard · new (3)",
        "yard · new (4)",
        "5",
    ];
    assert_eq!(crate::SessionRow::names(&rows), names);

    let mut page = Page::default();
    page.machines(machine("n"));
    answer(&mut page, Reply::Sessions(rows.clone()));
    let Tell::World { agents, .. } = page.world() else {
        return;
    };
    let shown: Vec<_> = agents.iter().map(|it| it.name.as_str()).collect();
    assert_eq!(shown, names);
    let first = agents.first().map(|it| it.target.clone());
    let run = first.and_then(|key| page.listing(&key)).map(|it| it.1);
    assert_eq!(run.as_deref(), Some("run 1"));

    // Once it has two agents their names tell them apart.
    let mut two = row("1", Some("roof"), None, None);
    two.agents.push(agent_row("b"));
    page.listed("n", Ok(Reply::Sessions(vec![two])));
    let Tell::World { agents, .. } = page.world() else {
        return;
    };
    let shown: Vec<_> = agents.iter().map(|it| it.name.as_str()).collect();
    assert_eq!(shown, ["roof / main", "roof / title b"]);

    // What each is called or works on comes before what the session began with, as a row has
    // room for few words. One that has neither is told by the session.
    let begins = Some("Hello from the packed window");
    let mut two = row("1", None, Some("/work/beta"), begins);
    two.agents = vec![agent_row("a"), agent_row("b")];
    if let Some(first) = two.agents.first_mut() {
        first.title = "agent".to_owned();
    }
    let mut page = Page::default();
    page.machines(machine("n"));
    answer(&mut page, Reply::Sessions(vec![two]));
    let Tell::World { agents, .. } = page.world() else {
        return;
    };
    let shown: Vec<_> = agents.iter().map(|it| it.name.as_str()).collect();
    assert_eq!(
        shown,
        [
            "beta · Hello from the packed window / agent",
            "beta / title b"
        ]
    );
}

/// A window opens on an agent that is there, unless words wait at the one that is gone.
#[test]
fn a_window_does_not_open_on_an_agent_that_is_gone() {
    let shown = |tells: &[Tell]| {
        tells.iter().rev().find_map(|tell| match tell {
            Tell::Chat { target, .. } => target.clone(),
            _ => None,
        })
    };
    let mut page = Page::default();
    page.machines(machine("n"));
    answer(&mut page, listed(&["a", "b"]));
    let [a, b] = ["a", "b"].map(|it| key(&target(it)));
    assert!(page.act(Action::Show { target: a.clone() }, "1".into()));
    page.listed("n", Ok(listed(&["b"])));
    // Who watches as it ends still sees what it said.
    assert_eq!(page.desk.shown.as_ref(), Some(&a));
    let mut words = Page::with(page.desk().clone());
    assert_eq!(shown(&page.all()).as_ref(), Some(&b));

    // The list can also come after the window, as when the machine has just begun.
    words.machines(machine("n"));
    words.all();
    words.listed("n", Ok(listed(&["b"])));
    let turns = |page: &mut Page| {
        let tells = page.tells().into_iter();
        tells
            .filter_map(|tell| match tell {
                Tell::Turn { target } => Some(target),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(turns(&mut words), std::slice::from_ref(&b));
    words.listed("n", Ok(listed(&["b"])));
    assert!(turns(&mut words).is_empty());

    let mut page = Page::default();
    page.machines(machine("n"));
    answer(&mut page, listed(&["a", "b"]));
    assert!(page.act(Action::Show { target: a.clone() }, "1".into()));
    let draft = Action::Draft {
        target: a.clone(),
        text: "not sent".into(),
        at: None,
    };
    assert!(page.act(draft, "2".into()));
    page.listed("n", Ok(listed(&["b"])));
    assert_eq!(shown(&page.all()).as_ref(), Some(&a));
}

/// As the marks of the terminal: a number for good, and a sign for what ended unseen.
#[test]
fn an_agent_keeps_its_number_and_says_that_it_ended_out_of_sight() {
    let mut page = Page::default();
    page.machines(machine("n"));
    let agents = |rows: &[(&str, AgentState)]| Reply::Agents {
        session: "s".into(),
        agents: (rows.iter())
            .map(|(agent, state)| AgentRow {
                state: *state,
                ..agent_row(agent)
            })
            .collect(),
    };
    let told = |page: &mut Page| match page.world() {
        // One that is gone and still in sight has no number.
        Tell::World { agents, .. } => (agents.iter())
            .filter(|it| it.number > 0)
            .map(|it| (it.number, it.unseen))
            .collect::<Vec<_>>(),
        _ => Vec::new(),
    };
    use AgentState::{Done, Idle, Working};
    answer(
        &mut page,
        agents(&[("a", Idle), ("b", Working), ("c", Idle)]),
    );
    assert_eq!(told(&mut page), [(1, false), (2, false), (3, false)]);
    page.listed("n", Ok(agents(&[("b", Done), ("c", Idle)])));
    assert_eq!(told(&mut page), [(2, true), (3, false)]);
    page.listed("n", Ok(agents(&[("b", Done), ("c", Idle), ("d", Idle)])));
    assert_eq!(told(&mut page), [(2, true), (3, false), (4, false)]);
    let target = page.key(&target("b")).map(str::to_owned);
    assert!(target.is_some_and(|target| page.act(Action::Show { target }, "1".into())));
    assert_eq!(told(&mut page), [(2, false), (3, false), (4, false)]);
}

#[test]
fn an_answer_belongs_to_its_question_and_guards_the_whole_session() {
    let mut page = page();
    let a = key(&target("a"));
    let b = key(&target("b"));
    let reply = AnswerDraft {
        question: "run:1".into(),
        text: "half".into(),
        choices: vec!["pear".into()],
    };
    let edit = |answer| Action::AnswerDraft {
        target: a.clone(),
        answer,
    };
    assert!(page.act(edit(Some(reply.clone())), String::new()));
    show(&mut page, "b");
    assert!(!page.unsent(&a, false).is_empty());
    assert!(page.unsent(&b, false).is_empty());
    assert!(!page.unsent(&b, true).is_empty());
    let answers = page.all().into_iter().find_map(|tell| match tell {
        Tell::Drafts { answers, .. } => Some(answers),
        _ => None,
    });
    assert_eq!(answers.as_ref().and_then(|all| all.get(&a)), Some(&reply));
    assert!(page.act(edit(None), String::new()));
    assert!(page.unsent(&b, true).is_empty());
}

#[test]
fn a_new_page_has_no_file_trays_and_gone_agents_do_not_block_an_end() {
    let mut page = page();
    let a = key(&target("a"));
    let b = key(&target("b"));
    let files = Action::Files {
        target: b.clone(),
        count: 2,
    };
    assert!(page.did("one", 1, Some(files)));
    assert_eq!(page.unsent(&a, true).first().map(|it| it.files), Some(2));
    assert!(page.did("two", 1, Some(Action::Show { target: a.clone() })));
    assert!(page.unsent(&a, true).is_empty());
    let draft = |text: &str| Action::Draft {
        target: b.clone(),
        text: text.into(),
        at: None,
    };
    assert!(page.act(draft("first"), String::new()));
    let before = page.unsent(&a, true);
    assert!(page.act(draft("later"), String::new()));
    page.forget(&before);
    assert_eq!(drafts(&mut page), ["later"]);
    page.listed("n", Ok(listed(&["a"])));
    assert_eq!(drafts(&mut page), ["later"]);
    assert!(page.unsent(&a, true).is_empty());
}

#[test]
fn the_owners_command_bits_follow_every_agent_across_reconnects() {
    let mut page = Page::default();
    page.machines(machine("n"));
    let row = serde_json::json!({
        "id":"s", "start":"test", "incarnation":"run", "pid":1,
        "agents":[agent_row("main"),agent_row("child")], "tree":{"child":"main"}
    });
    for commands in [None, Some(0), Some(32769), Some(2), None] {
        let Ok(mut session) = serde_json::from_value::<SessionRow>(row.clone()) else {
            return assert!(serde_json::from_value::<SessionRow>(row).is_ok());
        };
        assert_eq!(session.commands, None);
        session.commands = commands;
        page.listed("n", Ok(Reply::Sessions(vec![session])));
        let world = serde_json::to_value(page.world()).unwrap_or_default();
        let agents = world.get("agents").and_then(serde_json::Value::as_array);
        assert!(agents.is_some_and(|rows| {
            rows.len() == 2
                && rows
                    .iter()
                    .all(|agent| agent.get("commands").map(|v| v.as_u64()) == commands.map(Some))
        }));
    }
}
