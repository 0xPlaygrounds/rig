use super::*;
use rig_node_companion::Voice;

fn agent(number: usize) -> Target {
    Target::new(format!("node-{number}"), "session", "root")
}

/// The owner of both agents, which keeps the rules of the session trial: one
/// turn at a time, a resent id has its first receipt, and a receipt is the
/// number of the prompt.
#[derive(Default)]
struct Owner {
    logs: [Vec<Event>; 2],
    taken: Vec<(Request, u64)>,
}

impl Owner {
    fn log(&mut self, target: &str) -> Option<&mut Vec<Event>> {
        let number: usize = target.strip_prefix("node-")?.parse().ok()?;
        self.logs.get_mut(number.checked_sub(1)?)
    }

    fn add(&mut self, node: &str, kind: &str, text: &str) -> u64 {
        let Some(log) = self.log(node) else { return 0 };
        let seq = log.len() as u64 + 1;
        let (kind, text) = (kind.to_owned(), text.to_owned());
        log.push(Event { seq, kind, text });
        seq
    }

    fn take(&mut self, request: &Request) -> Reply {
        let node = request.target.node.clone();
        if let Some((_, seq)) = self.taken.iter().find(|(taken, _)| taken == request) {
            return Reply::Accepted { through: *seq };
        }
        let Some(log) = self.log(&node) else {
            return Reply::Rejected(Reject::Missing);
        };
        match &request.op {
            Op::Read { after } => Reply::Delta {
                through: log.len() as u64,
                events: log
                    .iter()
                    .filter(|event| event.seq > after.unwrap_or(0))
                    .cloned()
                    .collect(),
            },
            Op::Submit { text, .. } => {
                if log.last().is_some_and(|event| event.kind == "prompt") {
                    return Reply::Rejected(Reject::Busy);
                }
                let through = self.add(&node, "prompt", text);
                self.taken.push((request.clone(), through));
                Reply::Accepted { through }
            }
            _ => Reply::Rejected(Reject::Invalid),
        }
    }
}

/// Turns to an agent with the microphone open and the old devices closed.
fn turn_to(crossing: &mut Crossing, number: usize) -> Option<Epoch> {
    let old = crossing.companion().epoch();
    crossing.step(Input::Pin(agent(number)));
    crossing.step(Input::Talk(true));
    if let Some(old) = old {
        crossing.step(Input::Released(old));
    }
    crossing.companion().epoch()
}

fn say(crossing: &mut Crossing, epoch: Option<Epoch>, text: &str) -> Vec<Act> {
    let event = Voice::Heard(text.to_owned());
    epoch.map_or_else(Vec::new, |epoch| {
        crossing.step(Input::Voice { epoch, event })
    })
}

fn sent(acts: Vec<Act>) -> Vec<(Ticket, Request)> {
    let sent = acts.into_iter().filter_map(|act| match act {
        Act::Send(ticket, request) => Some((ticket, request)),
        Act::Local(_) => None,
    });
    sent.collect()
}

/// Has `owner` take every request among `acts` and returns what came of it.
fn deliver(crossing: &mut Crossing, owner: &mut Owner, acts: Vec<Act>) -> Vec<Act> {
    let mut out = Vec::new();
    for (ticket, request) in sent(acts) {
        out.extend(crossing.reply(ticket, Some(owner.take(&request))));
    }
    out
}

fn told(acts: &[Act]) -> Vec<(Epoch, &str)> {
    let told = acts.iter().filter_map(|act| match act {
        Act::Local(Effect::Tell { epoch, text }) => Some((*epoch, text.as_str())),
        _ => None,
    });
    told.collect()
}

fn shows(acts: &[Act]) -> bool {
    matches!(acts, [Act::Local(Effect::Show(_))])
}

#[test]
fn each_agent_answers_in_the_context_that_asked_it() {
    let (mut crossing, mut owner) = (Crossing::new("run"), Owner::default());
    let first = turn_to(&mut crossing, 1);
    let asks = say(&mut crossing, first, "for one");
    deliver(&mut crossing, &mut owner, asks);
    let late = crossing.reads();
    assert_eq!(late.len(), 1);

    let second = turn_to(&mut crossing, 2);
    assert_eq!(crossing.reads(), []);
    let asks = say(&mut crossing, second, "for two");
    deliver(&mut crossing, &mut owner, asks);
    owner.add("node-1", "answer", "from one");
    owner.add("node-2", "answer", "from two");
    assert_eq!(deliver(&mut crossing, &mut owner, late), []);
    let reads = crossing.reads();
    let acts = deliver(&mut crossing, &mut owner, reads);
    assert_eq!(told(&acts), second.map(|it| (it, "from two")).as_slice());
    assert_eq!(crossing.reads(), []);
    // The work of the first went on, in its own conversation.
    let texts = owner.logs.each_ref().map(|log| {
        let texts: Vec<_> = log.iter().map(|event| event.text.as_str()).collect();
        texts
    });
    assert_eq!(texts, [["for one", "from one"], ["for two", "from two"]]);
}

/// Everything the first context sent comes back only in the third.
#[test]
fn back_at_an_agent_old_replies_are_not_the_answer() {
    let (mut crossing, mut owner) = (Crossing::new("run"), Owner::default());
    let first = turn_to(&mut crossing, 1);
    let asks = say(&mut crossing, first, "same words");
    let old_asks = sent(asks.clone());
    deliver(&mut crossing, &mut owner, asks);
    let old_reads = sent(crossing.reads());
    owner.add("node-1", "answer", "old answer");
    turn_to(&mut crossing, 2);
    let third = turn_to(&mut crossing, 1);

    let asks = say(&mut crossing, third, "same words");
    for (ticket, request) in old_asks.iter().chain(&old_reads) {
        let reply = owner.take(request);
        assert_eq!(crossing.reply(ticket.clone(), Some(reply)), []);
    }
    deliver(&mut crossing, &mut owner, asks);
    owner.add("node-1", "answer", "new answer");
    let reads = crossing.reads();
    let acts = deliver(&mut crossing, &mut owner, reads);
    assert_eq!(told(&acts), third.map(|it| (it, "new answer")).as_slice());

    // Nor does an old failure close the third.
    for (ticket, _) in old_reads {
        assert_eq!(crossing.reply(ticket, None), []);
    }
    for (ticket, _) in old_asks {
        assert!(shows(&crossing.reply(ticket, None)));
    }
    assert_eq!(crossing.companion().epoch(), third);
}

#[test]
fn a_lost_connection_ends_the_context_and_sends_nothing_again() {
    let (mut crossing, mut owner) = (Crossing::new("run"), Owner::default());
    let first = turn_to(&mut crossing, 1);
    let asks = sent(say(&mut crossing, first, "do it"));
    for (ticket, request) in asks {
        // It was taken, and the receipt was lost.
        owner.take(&request);
        let acts = crossing.reply(ticket, None);
        assert!(sent(acts).is_empty());
    }
    assert_eq!(crossing.companion().epoch(), None);
    assert_eq!(crossing.companion().target(), Some(&agent(1)));
    if let Some(first) = first {
        assert_eq!(crossing.step(Input::Released(first)), []);
    }
    assert_eq!(crossing.step(Input::Back(agent(1))), []);
    assert_eq!(crossing.reads(), []);
    assert_eq!(owner.logs.each_ref().map(Vec::len), [1, 0]);
    // The person opens it again, and it knows nothing of before.
    let opened = crossing.step(Input::Talk(true));
    assert!(matches!(
        opened.as_slice(),
        [Act::Local(Effect::Open { epoch, .. })] if Some(*epoch) > first
    ));
}

/// Words are pending until a reply, and uncertain without one, whoever the
/// person turned to since.
#[test]
fn words_without_a_reply_stay_in_sight() {
    let (mut crossing, mut owner) = (Crossing::new("run"), Owner::default());
    let states = |crossing: &Crossing| -> Vec<(String, bool)> {
        let all = crossing.unsettled();
        all.map(|(_, it)| (it.text.clone(), it.uncertain)).collect()
    };
    let state = |text: &str, uncertain| (text.to_owned(), uncertain);
    let epoch = turn_to(&mut crossing, 1);
    let mut asks = sent(say(&mut crossing, epoch, "lost"));
    asks.extend(sent(say(&mut crossing, epoch, "taken")));
    asks.extend(sent(say(&mut crossing, epoch, "refused")));
    turn_to(&mut crossing, 2);
    let all = ["lost", "taken", "refused"].map(|text| state(text, false));
    assert_eq!(states(&crossing), all);

    for (at, (ticket, request)) in asks.into_iter().enumerate() {
        let reply = (at > 0).then(|| owner.take(&request));
        let acts = crossing.reply(ticket, reply);
        assert_eq!(shows(&acts), at != 1, "{acts:?}");
        assert!(sent(acts).is_empty());
    }
    assert_eq!(states(&crossing), [state("lost", true)]);
    let lost: Vec<_> = crossing.unsettled().map(|(command, _)| command).collect();
    for command in lost {
        crossing.dismiss(command);
    }
    assert_eq!(states(&crossing), []);
}

#[test]
fn what_waits_for_a_reply_is_bounded_and_keeps_its_agent() {
    let mut crossing = Crossing::new("run");
    let epoch = turn_to(&mut crossing, 1);
    let long = "x".repeat(TEXT_LIMIT + 1);
    assert!(shows(&say(&mut crossing, epoch, &long)));
    let mut first = None;
    for _ in 0..UNSETTLED_LIMIT {
        let asks = sent(say(&mut crossing, epoch, "words"));
        assert_eq!(asks.len(), 1);
        first = first.or(asks.into_iter().next());
    }
    assert!(shows(&say(&mut crossing, epoch, "one more")));
    // Turning to another agent makes no room, and moves nothing to it.
    let second = turn_to(&mut crossing, 2);
    assert!(shows(&say(&mut crossing, second, "for two")));
    assert_eq!(crossing.unsettled().count(), UNSETTLED_LIMIT);
    assert!(crossing.unsettled().all(|(_, it)| it.target == agent(1)));
    if let Some((ticket, _)) = first {
        crossing.reply(ticket, Some(Reply::Accepted { through: 1 }));
    }
    assert_eq!(sent(say(&mut crossing, second, "for two")).len(), 1);
}

#[test]
fn what_the_protocol_cannot_say_is_never_sent_as_something_else() {
    let mut crossing = Crossing::new("run");
    let first = turn_to(&mut crossing, 1);
    // Switched, and the devices are still closing.
    crossing.step(Input::Pin(agent(2)));
    let acts = say(&mut crossing, first, "last words");
    assert!(matches!(
        acts.as_slice(),
        [Act::Local(Effect::Record { target, .. })] if *target == agent(1)
    ));
    crossing.step(Input::Allow(agent(1)));
    let acts = crossing.step(Input::Touched);
    assert!(matches!(
        acts.as_slice(),
        [
            Act::Local(Effect::Disarm(_)),
            Act::Local(Effect::Revoked { .. })
        ]
    ));
    let second = turn_to(&mut crossing, 2);
    let second = first
        .and_then(|first| {
            crossing.step(Input::Released(first));
            crossing.companion().epoch()
        })
        .or(second);
    let Some(epoch) = second else {
        return assert!(second.is_some());
    };
    let event = Voice::Call {
        call: 1,
        name: "look".to_owned(),
        arguments: "{}".to_owned(),
    };
    let acts = crossing.step(Input::Voice { epoch, event });
    assert!(matches!(
        acts.as_slice(),
        [Act::Local(Effect::Output { call: 1, output, .. })] if output == NO_TOOLS
    ));
}

#[test]
fn a_turn_is_followed_over_repeated_reads_and_lost_on_a_gap() {
    let asked = || {
        let mut crossing = Crossing::new("run");
        let epoch = turn_to(&mut crossing, 1);
        let asks = say(&mut crossing, epoch, "go");
        let mut owner = Owner::default();
        deliver(&mut crossing, &mut owner, asks);
        let reads = sent(crossing.reads());
        (crossing, epoch, reads.into_iter().next())
    };
    let event = |seq, kind: &str| Event {
        seq,
        kind: kind.to_owned(),
        text: "text".to_owned(),
    };
    let delta = |through, events| Some(Reply::Delta { through, events });

    let (mut crossing, epoch, read) = asked();
    assert!(read.is_some());
    let Some((ticket, _)) = read else { return };
    let approval = || delta(2, vec![event(2, "approval")]);
    assert!(shows(&crossing.reply(ticket.clone(), approval())));
    // The same again, and one that was overtaken.
    assert_eq!(crossing.reply(ticket.clone(), approval()), []);
    assert_eq!(crossing.reply(ticket.clone(), delta(1, Vec::new())), []);
    let rest = || delta(4, vec![event(3, "approved"), event(4, "answer")]);
    let acts = crossing.reply(ticket.clone(), rest());
    assert_eq!(told(&acts), epoch.map(|it| (it, "text")).as_slice());
    assert_eq!(crossing.reply(ticket, rest()), []);

    for (through, events) in [
        // The turn failed, and the next one, not ours, has an answer.
        (
            4,
            vec![event(2, "failed"), event(3, "prompt"), event(4, "answer")],
        ),
        (2, vec![event(2, "cancelled")]),
        (3, vec![event(3, "answer")]),
        (2, vec![event(2, "prompt")]),
        (2, Vec::new()),
    ] {
        let (mut crossing, _, read) = asked();
        if let Some((ticket, _)) = read {
            assert!(shows(&crossing.reply(ticket, delta(through, events))));
        }
        assert_eq!(crossing.reads(), []);
    }
}

#[test]
fn a_busy_agent_is_shown_and_a_closed_one_ends_the_context() {
    let (mut crossing, mut owner) = (Crossing::new("run"), Owner::default());
    let epoch = turn_to(&mut crossing, 1);
    for (text, busy) in [("one", false), ("two", true)] {
        let asks = say(&mut crossing, epoch, text);
        let acts = deliver(&mut crossing, &mut owner, asks);
        assert_eq!(shows(&acts), busy, "{acts:?}");
    }
    assert_eq!(crossing.companion().epoch(), epoch);
    for (ticket, _) in sent(crossing.reads()) {
        let busy = Some(Reply::Rejected(Reject::Busy));
        assert_eq!(crossing.reply(ticket.clone(), busy), []);
        assert_eq!(crossing.reads().len(), 1);
        let missing = Some(Reply::Rejected(Reject::Missing));
        assert!(sent(crossing.reply(ticket, missing)).is_empty());
    }
    assert_eq!(crossing.companion().epoch(), None);
}
