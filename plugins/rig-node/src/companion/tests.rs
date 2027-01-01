use std::sync::atomic::AtomicUsize;

use rig_harness::rig_core::Model;
use rig_harness::rig_core::completion::Message;
use rig_harness_test_support::{MemoryStore, app_on, first_agent, reply};
use rig_nodes::{Grant, Grants, Node as Endpoint, Pending};

use super::*;
use crate::tests::{Running, Runs, need};

/// What becomes of the requests on their way.
#[derive(Clone, Default)]
struct Way {
    submits: Arc<AtomicUsize>,
    /// The reply to a submit is lost.
    deaf: Arc<AtomicBool>,
    /// Reads wait.
    held: Arc<AtomicBool>,
}

/// A session whose agent the person can pick.
struct Seat {
    running: Running,
    way: Way,
    agent: Entity,
    partner: Partner,
}

fn seat(answers: &[&str]) -> Seat {
    let model = Model::from_stream_turns(answers.iter().map(|text| reply(text)));
    let mut running = Running::start(&MemoryStore::default(), &model, &Runs::default());
    let (way, client) = (Way::default(), running.client());
    let on = way.clone();
    let ask = move |request: Request| -> Asking {
        let (way, client) = (on.clone(), client.clone());
        Box::pin(async move {
            let reads = request.op.reads();
            while reads && way.held.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            way.submits.fetch_add(usize::from(!reads), Ordering::SeqCst);
            let reply = client.request("laptop".to_owned(), request).await;
            match !reads && way.deaf.load(Ordering::SeqCst) {
                true => Err(Lost::Unknown),
                false => Ok(reply),
            }
        })
    };
    let reach = Reach {
        ask: Arc::new(ask),
        runtime: running.runtime.handle().clone(),
    };
    add(&mut running.app);
    let world = running.app.world_mut();
    world.insert_resource(reach);
    let agent = need(first_agent(world), "no agent");
    let id = need(world.get::<AgentId>(agent), "no id").0.clone();
    let partner = Partner {
        node: "node".to_owned(),
        session: "session".to_owned(),
        agent: id,
        name: "main on laptop".to_owned(),
    };
    world.insert_resource(Companion(Some(partner.clone())));
    running.app.update();
    Seat {
        running,
        way,
        agent,
        partner,
    }
}

impl Seat {
    fn say(&mut self, text: &str) -> Entity {
        let (to, text) = (self.partner.clone(), text.to_owned());
        let world = self.running.app.world_mut();
        world.spawn(Words { to, text }).id()
    }

    fn pick(&mut self, partner: Option<Partner>) {
        self.running
            .app
            .world_mut()
            .insert_resource(Companion(partner));
        self.running.app.update();
    }

    fn until(&mut self, what: &str, holds: impl Fn(&World) -> bool) {
        let began = Instant::now();
        while !holds(self.running.app.world()) {
            assert!(began.elapsed() < Duration::from_secs(20), "no {what}");
            self.running.app.update();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// What came of `words` once nothing more does.
    fn came_of(&mut self, words: Entity) -> Option<Answer> {
        let over = |world: &World| world.get::<Answer>(words).is_none_or(Answer::is_over);
        self.until("end", over);
        self.running.app.world().get::<Answer>(words).cloned()
    }

    /// How often the agent was told `text`.
    fn heard(&self, text: &str) -> usize {
        let conversation = self.running.app.world().get::<Conversation>(self.agent);
        let said = format!("{:?}", conversation.map(|it| it.messages()));
        said.matches(text).count()
    }
}

fn said(text: &str) -> Option<Answer> {
    Some(Answer::Said(text.to_owned()))
}

#[test]
fn words_reach_the_agent_once_and_have_its_answer() {
    let mut seat = seat(&["first answer", "second answer"]);
    for (text, answer) in [("one", "first answer"), ("two", "second answer")] {
        let words = seat.say(&format!("say {text}"));
        assert_eq!(seat.came_of(words), said(answer));
        assert_eq!(seat.heard(&format!("say {text}")), 1);
    }
    assert_eq!(seat.way.submits.load(Ordering::SeqCst), 2);
}

#[test]
fn words_without_a_receipt_are_uncertain_and_not_sent_again() {
    let mut seat = seat(&["an answer"]);
    seat.way.deaf.store(true, Ordering::SeqCst);
    let words = seat.say("do it");
    let why = seat.came_of(words);
    assert!(
        matches!(&why, Some(Answer::Failed(why)) if why.contains("not known")),
        "{why:?}"
    );
    for _ in 0..50 {
        seat.running.app.update();
    }
    assert_eq!(seat.way.submits.load(Ordering::SeqCst), 1);
    assert_eq!(seat.heard("do it"), 1);
}

/// Also if the person turns back before the answer is there.
#[test]
fn an_answer_is_not_told_once_the_person_turned_away() {
    let mut seat = seat(&["late answer"]);
    seat.way.held.store(true, Ordering::SeqCst);
    let words = seat.say("slow one");
    let agent = seat.agent;
    seat.until("answer", |world| {
        let conversation = world.get::<Conversation>(agent);
        conversation.is_some_and(|it| format!("{:?}", it.messages()).contains("late answer"))
    });
    let partner = seat.partner.clone();
    seat.pick(None);
    seat.pick(Some(partner));
    seat.way.held.store(false, Ordering::SeqCst);
    assert_eq!(seat.came_of(words), None);
    assert_eq!(seat.heard("slow one"), 1);
}

/// They were said to the agent that was picked as the person began to speak.
#[test]
fn late_words_still_go_to_their_agent_and_say_only_that_they_failed() {
    let mut seat = seat(&["an answer"]);
    let other = Partner {
        agent: "another".to_owned(),
        ..seat.partner.clone()
    };
    seat.pick(Some(other));
    let words = seat.say("last words");
    assert_eq!(seat.came_of(words), None);
    assert_eq!(seat.heard("last words"), 1);

    seat.partner.agent = "closed".to_owned();
    let words = seat.say("to nobody");
    let why = seat.came_of(words);
    assert!(matches!(why, Some(Answer::Failed(_))), "{why:?}");
    assert_eq!(seat.heard("to nobody"), 0);
}

/// A session of its own, with its machine's end of the links.
struct Machine {
    running: Running,
    endpoint: Endpoint,
    agent: Entity,
    target: Target,
}

fn machine(answers: &[&str]) -> Machine {
    let model = Model::from_stream_turns(answers.iter().map(|text| reply(text)));
    let mut running = Running::start(&MemoryStore::default(), &model, &Runs::default());
    let endpoint = running.runtime.block_on(Endpoint::loopback());
    let endpoint = need(endpoint.ok(), "no endpoint");
    running.called(&endpoint.id());
    let world = running.app.world_mut();
    let agent = need(first_agent(world), "no agent");
    let target = Target {
        node: endpoint.id(),
        session: "session".to_owned(),
        agent: need(world.get::<AgentId>(agent), "no id").0.clone(),
    };
    Machine {
        running,
        endpoint,
        agent,
        target,
    }
}

impl Machine {
    fn heard(&self) -> String {
        let conversation = self.running.app.world().get::<Conversation>(self.agent);
        format!("{:?}", conversation.map(|it| it.messages()))
    }
}

/// Two sessions and a real link between their machines, on this one.
#[test]
fn words_cross_a_link_once_and_each_agent_hears_only_its_own() {
    let mut laptop = machine(&["laptop says", "laptop says more"]);
    let mut server = machine(&["server says", "server says more"]);
    // The server lets the laptop in.
    let (grants, client) = (Grants::default(), server.running.client());
    grants.set(Grant {
        peer: laptop.endpoint.id(),
        target: server.target.clone(),
        write: true,
    });
    let serving = server.endpoint.clone();
    server.running.runtime.spawn(async move {
        let handler = move |pending: Pending| {
            let client = client.clone();
            let reads = pending.request().op.reads();
            async move { client.ask(reads, Box::new(|| pending.accept())).await }
        };
        serving.serve(grants, handler).await;
    });
    let linked = laptop.endpoint.connect(server.endpoint.address());
    let link = need(laptop.running.runtime.block_on(linked).ok(), "no link");
    let linked = Arc::new(Mutex::new(Some(link)));
    let (links, id) = (linked.clone(), server.endpoint.id());
    let link_to = move |node: &str| links.lock().ok()?.clone().filter(|_| node == id);
    let client = laptop.running.client();
    let runtime = laptop.running.runtime.handle().clone();
    let reach = Reach::over(laptop.endpoint.id(), client, runtime, link_to);
    add(&mut laptop.running.app);
    laptop.running.app.insert_resource(reach);

    let mut say = |to: &Target, text: &str, turn: Option<&Target>| {
        let partner = |it: &Target| Partner {
            node: it.node.clone(),
            session: it.session.clone(),
            agent: it.agent.clone(),
            name: "its name".to_owned(),
        };
        let app = &mut laptop.running.app;
        app.insert_resource(Companion(Some(partner(to))));
        app.update();
        let (to, text) = (partner(to), text.to_owned());
        let words = app.world_mut().spawn(Words { to, text }).id();
        app.update();
        if let Some(turn) = turn {
            app.insert_resource(Companion(Some(partner(turn))));
        }
        let began = Instant::now();
        loop {
            laptop.running.app.update();
            server.running.app.update();
            let answer = laptop.running.app.world().get::<Answer>(words);
            if answer.is_none_or(Answer::is_over) {
                return answer.cloned();
            }
            assert!(began.elapsed() < Duration::from_secs(20), "no end");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let (here, there) = (laptop.target.clone(), server.target.clone());
    assert_eq!(say(&there, "first for server", None), said("server says"));
    assert_eq!(say(&here, "first for laptop", None), said("laptop says"));
    // The person turns away while it is on its way.
    assert_eq!(say(&there, "last for server", Some(&here)), None);
    // Without the link nothing is sent, and it is not sent later.
    let link = linked.lock().ok().and_then(|mut link| link.take());
    let why = say(&there, "never", None);
    assert!(
        matches!(&why, Some(Answer::Failed(why)) if why.contains("not reachable")),
        "{why:?}"
    );
    if let Ok(mut linked) = linked.lock() {
        *linked = link;
    }
    assert_eq!(
        say(&here, "last for laptop", None),
        said("laptop says more")
    );

    let (heard, other) = (server.heard(), laptop.heard());
    for (text, here) in [
        ("first for server", &heard),
        ("last for server", &heard),
        ("first for laptop", &other),
        ("last for laptop", &other),
    ] {
        assert_eq!(here.matches(text).count(), 1, "{text}: {here}");
    }
    assert!(!heard.contains("for laptop") && !other.contains("for server"));
    assert!(!heard.contains("never") && !other.contains("never"));
}

#[test]
fn without_links_nothing_is_sent_and_the_person_is_told() {
    let mut seat = seat(&["an answer"]);
    seat.running.app.world_mut().remove_resource::<Reach>();
    let words = seat.say("hello");
    let why = seat.came_of(words);
    assert!(matches!(why, Some(Answer::Failed(_))), "{why:?}");
    assert_eq!(seat.heard("hello"), 0);
}

#[test]
fn a_page_picks_any_agent_and_33_is_none_of_them() {
    let mut seat = seat(&["an answer"]);
    let choice = seat.running.app.world().resource::<Choice>().clone();
    let own = |agent: &str| Target {
        node: "node".to_owned(),
        session: "session".to_owned(),
        agent: agent.to_owned(),
    };
    let server = Target {
        node: "server".to_owned(),
        ..own("orchestrator")
    };
    for (target, picks) in [
        (own("orchestrator"), false),
        (own("a"), true),
        // The 33 of another machine is an agent like any other here.
        (server, true),
        (own("orchestrator"), false),
    ] {
        choice.pick(target.clone(), "its name".to_owned());
        seat.running.app.update();
        let companion = seat.running.app.world().resource::<Companion>();
        assert_eq!(companion.0.is_some(), picks, "{target:?}");
        assert_eq!(choice.now(), Some(target));
    }
}

#[test]
fn who_was_picked_is_picked_after_a_restart() {
    let store = MemoryStore::default();
    let start = || {
        let (mut app, wakes) = app_on(&store);
        app.add_plugins((AgentPlugin, SessionLogPlugin));
        add(&mut app);
        app.finish();
        app.update();
        (app, wakes)
    };
    let partner = Partner {
        node: "server".to_owned(),
        ..Partner::default()
    };
    let (mut app, _wakes) = start();
    let agent = need(first_agent(app.world_mut()), "no agent");
    let typed = Message::user("something, so that the session is kept");
    let mut conversation = need(
        app.world_mut().get_mut::<Conversation>(agent),
        "no conversation",
    );
    conversation.push(typed);
    app.insert_resource(Companion(Some(partner.clone())));
    app.update();
    app.update();
    drop(app);
    let (app, _wakes) = start();
    assert_eq!(app.world().resource::<Companion>().0, Some(partner));
}

fn row(kind: RowKind, text: &str) -> Row {
    Row {
        id: text.to_owned(),
        kind,
        text: text.to_owned(),
        by: None,
        call: None,
        cut: false,
        sent: (text == "mine").then(|| "it".to_owned()),
    }
}

#[test]
fn an_answer_ends_with_its_turn_or_where_somebody_else_speaks() {
    use RowKind::{Agent, Kept, Notice, Report, User, Waiting};
    let failed = |why: &str| Some(Answer::Failed(why.to_owned()));
    let saying = |text: &str| Some(Answer::Saying(text.to_owned()));
    let of = |works, rows: &[(RowKind, &str)]| {
        let rows = rows.iter().map(|(kind, text)| row(*kind, text));
        answer(&rows.collect::<Vec<_>>(), "it", works)
    };
    let mine = (User, "mine");
    assert_eq!(of(false, &[(User, "x"), (Agent, "not it")]), None);
    assert_eq!(of(true, &[(Agent, "not it"), (Waiting, "mine")]), None);
    assert_eq!(of(false, &[(Agent, "not it"), mine]), None);
    assert_eq!(of(true, &[mine, (Agent, "a")]), saying("a"));
    assert_eq!(of(false, &[mine, (Agent, "a"), (Agent, "b")]), said("a\nb"));
    for other in [User, Report] {
        let next = (other, "next");
        let rows = [mine, (Agent, "a"), next, (Agent, "not it")];
        assert_eq!(of(true, &rows), said("a"));
        // It has none of its own.
        let none = of(true, &[mine, next, (Agent, "not it")]);
        assert!(matches!(none, Some(Answer::Failed(_))), "{none:?}");
    }
    // The turn failed, and the next one has an answer.
    let rows = [mine, (Notice, "failed"), (User, "b"), (Agent, "not it")];
    assert_eq!(of(false, &rows), failed("failed"));
    assert!(matches!(
        of(false, &[(Kept, "mine")]),
        Some(Answer::Failed(_))
    ));
}
